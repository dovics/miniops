"""RMSNorm in Triton: forward, dx, and dw.

One program per row for the forward and for ``dx``; ``dw`` is a column-strip
kernel because it reduces over *rows*.  That split is the same one
``torch.nn.LayerNorm``'s backward uses, and it is forced by the math: both
``r`` and ``dot(dz, x)`` are per-row scalars, while ``dw`` is a per-column sum
over every row.

Working in fp32
    The reduction is computed in fp32 for every dtype except fp64, because
    that is what the eager reference does (``x.float()``).  A bf16 row of 768
    values squares to ~1e2 and sums to ~1e3; bf16 carries 8 mantissa bits, so
    the tail of the sum would be pure rounding noise before the reciprocal
    square root ever saw it.

Saving ``rstd``
    The forward stores ``rstd = rsqrt(mean(x²) + eps)``, one element per row
    (``M`` values — 22 KB at the MiniMind shape), in the accumulation dtype.
    The backward then needs neither a second pass over ``x`` to recompute it nor
    the ``O(N)`` ``pow``/``mean`` work.  ``dw`` needs it per row too, which is
    what makes the column-strip layout for ``dw`` cheap.

    Storing it in fp64 when the inputs are fp64 is not incidental: fp64 cases
    are checked to 1e-12, and an fp32 ``rstd`` alone would put them at ~1e-7.

Why ``rsqrt`` and not ``1 / sqrt``
    One instruction instead of two, and the intermediate stays in
    ``[0, 1/sqrt(eps)]`` instead of blowing up as the denominator gets small.
    The math is identical; one rounding is easier to reason about than two.

Backward formulas (per row, ``dz = dy * w``, ``dot = Σ dz·x``)::

    dx_i = r·dz_i − (r³/N)·x_i·dot
    dw_i = Σ_rows dy_i·x_i·r

``dr/dx_i = −x_i·r³/N`` is where the second term comes from: ``r`` depends on
every element of the row, so ``dx`` has a correction for each.

``TRITON_INTERPRET=1`` runs this on CPU through Triton's interpreter, which is
how CI checks it without a GPU.
"""

import torch
import triton
import triton.language as tl

from ._config import num_warps

__all__ = [
    "MAX_BLOCK",
    "launch_backward_dw",
    "launch_backward_dx",
    "launch_forward",
    "rmsnorm_bwd_dw_kernel",
    "rmsnorm_bwd_dx_kernel",
    "rmsnorm_fwd_kernel",
]

# Above this, one program per row would need more registers than the SM has and
# Triton would spill the whole row to local memory.  No transformer normalises
# over a row this wide (768 and 96 are the real sizes); the launchers raise a
# clear error rather than running a silently slow kernel.
MAX_BLOCK = 65536


@triton.jit
def _rsqrt(v, ACC_F64: tl.constexpr):
    # Triton's ``tl.rsqrt`` has no fp64 lowering, so fp64 takes the exact path.
    if ACC_F64:
        return 1.0 / tl.sqrt(v)
    return tl.rsqrt(v)


@triton.jit
def rmsnorm_fwd_kernel(
    X,  # *const T, [M, N]
    W,  # *const T, [N]
    Y,  # *T, [M, N]
    RSTD,  # *f, [M], accumulation dtype
    n_cols,
    stride_xm,
    stride_ym,
    eps,
    BLOCK: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    ACC_F64: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols

    x = tl.load(X + row * stride_xm + offs, mask=mask, other=0.0).to(ACC_DTYPE)
    w = tl.load(W + offs, mask=mask, other=0.0).to(ACC_DTYPE)

    mean_sq = tl.sum(x * x, axis=0) / n_cols
    r = _rsqrt(mean_sq + eps, ACC_F64)

    y = w * (x * r)
    tl.store(Y + row * stride_ym + offs, y.to(Y.dtype.element_ty), mask=mask)
    tl.store(RSTD + row, r)


@triton.jit
def rmsnorm_bwd_dx_kernel(
    X,  # *const T, [M, N]
    W,  # *const T, [N]
    DY,  # *const T, [M, N]
    DX,  # *T, [M, N]
    RSTD,  # *const f, [M]
    n_rows,
    n_cols,
    stride_xm,
    stride_dym,
    stride_dxm,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    ACC_F64: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols

    # One 2-D tile per program rather than one row: a single-row program loads
    # 3 KB and pays a full block's worth of launch and scheduling for it.
    # ROWS rows are independent (each row's `dot` is its own reduction), so
    # tiling across rows costs nothing in correctness.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < n_rows

    x = tl.load(X + rows[:, None] * stride_xm + offs[None, :], mask=row_mask[:, None] & mask[None, :], other=0.0).to(ACC_DTYPE)
    dy = tl.load(DY + rows[:, None] * stride_dym + offs[None, :], mask=row_mask[:, None] & mask[None, :], other=0.0).to(ACC_DTYPE)
    w = tl.load(W + offs, mask=mask, other=0.0).to(ACC_DTYPE)
    r = tl.load(RSTD + rows, mask=row_mask, other=0.0).to(ACC_DTYPE)

    dz = dy * w[None, :]
    dot = tl.sum(dz * x, axis=1)
    dx = r[:, None] * dz - ((r * r * r) / n_cols * dot)[:, None] * x
    tl.store(DX + rows[:, None] * stride_dxm + offs[None, :], dx.to(DX.dtype.element_ty), mask=row_mask[:, None] & mask[None, :])


@triton.jit
def rmsnorm_bwd_dw_kernel(
    X,  # *const T, [M, N]
    DY,  # *const T, [M, N]
    RSTD,  # *const f, [M]
    PARTIAL,  # *f, [ROW_CHUNKS, n_cols] — one row per row chunk
    n_rows,
    n_cols,
    stride_xm,
    stride_dym,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    """Stage 1 of dw: grid = (column block, row chunk).

    Program ``(cb, rb)`` writes its column-block sum for row chunk ``rb`` into
    ``PARTIAL[rb, cols of block cb]``.  Each (row chunk, column) pair is owned by
    exactly one program, so no two programs ever write the same slot — summing
    the rows in stage 2 is therefore deterministic and bit-identical run to run.

    The row axis is distributed over the grid because it is the long one: one
    program per column block alone gave 6 programs at the MiniMind shape and
    spent the whole kernel on two SMs.

    The rows of the chunk are walked one at a time instead of loaded as a 2-D
    tile.  A ``[BLOCK_M, BLOCK_N]`` fp32 tile at ``BLOCK_N=1024`` is 256 KB per
    program — far past the register file, so Triton spills it and the kernel
    costs 6x what it should (measured 481 us vs 81 us at 5440x768 fp32).
    """
    col_block = tl.program_id(0)
    row_chunk = tl.program_id(1)

    offs_n = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n_cols

    acc = tl.zeros((BLOCK_N,), ACC_DTYPE)
    row_start = row_chunk * BLOCK_M
    # A fixed BLOCK_M iterations with a per-row mask, rather than
    # `range(row_start, min(row_start + BLOCK_M, n_rows))`: the interpreter
    # evaluates the bounds as tile values and cannot convert a 1-element array
    # to a Python int, so the min() form only works on the real compiler.
    for i in range(BLOCK_M):
        row = row_start + i
        in_range = row < n_rows
        mask = mask_n & in_range
        x = tl.load(X + row * stride_xm + offs_n, mask=mask, other=0.0)
        dy = tl.load(DY + row * stride_dym + offs_n, mask=mask, other=0.0)
        r = tl.load(RSTD + row, mask=in_range, other=0.0).to(ACC_DTYPE)
        acc += dy.to(ACC_DTYPE) * x.to(ACC_DTYPE) * r

    tl.store(PARTIAL + row_chunk * n_cols + offs_n, acc, mask=mask_n)


@triton.jit
def rmsnorm_bwd_dw_reduce_kernel(
    PARTIAL,  # *f, [ROW_CHUNKS, n_cols]
    DW,  # *T, [n_cols]
    n_cols,
    stride_partial_m,
    ROW_CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    """Stage 2: sum the per-row-chunk vectors into ``dw``, in fixed order.

    ``BLOCK_R`` rows of the partial are loaded as a tile and reduced with
    ``tl.sum`` rather than one dependent scalar load at a time: an 85-iteration
    serial loop of 96-element loads measured 14.6 us for 32 KB of traffic, which
    is latency, not bandwidth.

    The sum order is fixed (chunk 0 first), so the result is bit-identical run
    to run — the property the gradient tests rely on.
    """
    offs_n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs_n < n_cols

    total = tl.zeros((BLOCK,), ACC_DTYPE)
    for r0 in range(0, ROW_CHUNKS, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        mask2d = (offs_r < ROW_CHUNKS)[:, None] & mask[None, :]
        tile = tl.load(
            PARTIAL + offs_r[:, None] * stride_partial_m + offs_n[None, :],
            mask=mask2d,
            other=0.0,
        )
        total += tl.sum(tile, axis=0)

    tl.store(DW + offs_n, total.to(DW.dtype.element_ty), mask=mask)


def _acc_dtype(x: torch.Tensor) -> tl.dtype:
    """Accumulation dtype as a Triton type: fp64 stays fp64, everything else fp32."""
    return tl.float64 if x.dtype == torch.float64 else tl.float32


def launch_forward(x, w, y, rstd, eps: float) -> None:
    m, n = x.shape
    if n == 0 or m == 0:
        return
    block = triton.next_power_of_2(n)
    if block > MAX_BLOCK:
        raise NotImplementedError(
            f"rmsnorm row length {n} exceeds the {MAX_BLOCK}-element block limit"
        )
    rmsnorm_fwd_kernel[(m,)](
        x, w, y, rstd,
        n, x.stride(0), y.stride(0), eps,
        BLOCK=block,
        ACC_DTYPE=_acc_dtype(x),
        ACC_F64=x.dtype == torch.float64,
        num_warps=num_warps(block),
    )


def launch_backward_dx(x, w, dy, dx, rstd) -> None:
    m, n = x.shape
    if n == 0 or m == 0:
        return
    block = triton.next_power_of_2(n)
    rows = 4
    rmsnorm_bwd_dx_kernel[(triton.cdiv(m, rows),)](
        x, w, dy, dx, rstd,
        m, n, x.stride(0), dy.stride(0), dx.stride(0),
        BLOCK=block,
        ROWS=rows,
        ACC_DTYPE=_acc_dtype(x),
        ACC_F64=x.dtype == torch.float64,
        num_warps=num_warps(block),
    )


def launch_backward_dw(x, dy, rstd, dw, block_m: int = 64) -> None:
    """``dw`` for a [M, N] input: tiled partial sums, then one reduce kernel."""
    m, n = x.shape
    if n == 0 or m == 0:
        return

    block_n = triton.next_power_of_2(n)
    if block_n > 1024:
        block_n = 1024
    if block_n < 32:
        block_n = 32
    col_blocks = triton.cdiv(n, block_n)
    row_chunks = triton.cdiv(m, block_m)

    partial = torch.empty(
        (row_chunks, n),
        dtype=torch.float64 if x.dtype == torch.float64 else torch.float32,
        device=x.device,
    )
    rmsnorm_bwd_dw_kernel[(col_blocks, row_chunks)](
        x, dy, rstd, partial,
        m, n, x.stride(0), dy.stride(0),
        BLOCK_N=block_n,
        BLOCK_M=block_m,
        ACC_DTYPE=_acc_dtype(x),
        num_warps=4,
    )

    reduce_block = min(triton.next_power_of_2(n), 128)
    rmsnorm_bwd_dw_reduce_kernel[(triton.cdiv(n, reduce_block),)](
        partial, dw,
        n, n,
        ROW_CHUNKS=row_chunks,
        BLOCK=reduce_block,
        BLOCK_R=32,
        ACC_DTYPE=_acc_dtype(x),
        num_warps=1,
    )
