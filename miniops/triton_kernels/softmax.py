"""Row-wise softmax in Triton.

One program per row.  The row is loaded in a single block, reduced along the
block axis for the max and the sum, then stored.  This is the classic
memory-bound pattern: for a ``[M, N]`` tensor the kernel reads ``2 M N`` bytes
and writes ``M N`` bytes, with no intermediate allocations — the whole point of
doing it by hand.

Backward recomputes ``y`` from the saved input instead of storing it
(``x`` is already saved by autograd), trading a cheap extra exp/sum for half
the activation memory.  The formula is the one derived in
``miniops/refs/softmax.py``.

``TRITON_INTERPRET=1`` runs this on CPU through Triton's interpreter, which is
how CI checks it without a GPU.
"""

from __future__ import annotations

import triton
import triton.language as tl

__all__ = ["softmax_fwd_kernel", "softmax_bwd_kernel"]


@triton.jit
def softmax_fwd_kernel(
    X,  # *const f, [M, N] row-major
    Y,  # *f, [M, N] row-major
    n_cols,
    stride_xm,
    stride_ym,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols

    x = tl.load(X + row * stride_xm + offs, mask=mask, other=-float("inf"))
    # Half precision is accumulated in fp32: that is what the hardware reduction
    # does anyway and it avoids the extra rounding of a half-precision sum.
    if X.dtype.element_ty == tl.float16 or X.dtype.element_ty == tl.bfloat16:
        x = x.to(tl.float32)

    # Stability shift: subtract the row max so exp cannot overflow.
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s

    tl.store(Y + row * stride_ym + offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def softmax_bwd_kernel(
    DY,  # *const f32, [M, N]
    X,  # *const f32, [M, N]  (saved input, used to recompute y)
    DX,  # *f32, [M, N]
    n_cols,
    stride_dym,
    stride_xm,
    stride_dxm,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols

    x = tl.load(X + row * stride_xm + offs, mask=mask, other=-float("inf"))
    dy = tl.load(DY + row * stride_dym + offs, mask=mask, other=0.0)
    if X.dtype.element_ty == tl.float16 or X.dtype.element_ty == tl.bfloat16:
        x = x.to(tl.float32)
        dy = dy.to(tl.float32)

    # Recompute the forward output: y = softmax(x).
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    # Round y to the activation dtype *before* the backward math, so the
    # recomputed activation is bit-identical to what the forward pass stored.
    # Skipping this leaves the backward using precision the saved tensor never
    # had, and in bf16 that alone shows up as a several-ulp gradient difference.
    y = (e / tl.sum(e, axis=0)).to(X.dtype.element_ty)
    if X.dtype.element_ty == tl.float16 or X.dtype.element_ty == tl.bfloat16:
        y = y.to(tl.float32)

    # dx = y * (dy - <dy, y>)  — softmax Jacobian contracted with dy.
    dot = tl.sum(y * dy, axis=0)
    dx = y * (dy - dot)

    tl.store(DX + row * stride_dxm + offs, dx.to(DX.dtype.element_ty), mask=mask)


def _num_warps(block: int) -> int:
    """Warps per row.  Measured on an RTX 3070; re-sweep on other hardware.

    4 warps wins for rows up to 2048; 32768-element rows need 8 to keep the
    reduction off the critical path.  ``benches/softmax.py --sweep`` re-derives
    this table.
    """
    if block >= 4096:
        return 8
    if block >= 256:
        return 4
    return 1


def launch_forward(x, out) -> None:
    """Dispatch the forward kernel over an already-flattened [M, N] view."""
    m, n = x.shape
    if n == 0 or m == 0:
        return
    block = triton.next_power_of_2(n)
    softmax_fwd_kernel[(m,)](
        x,
        out,
        n,
        x.stride(0),
        out.stride(0),
        BLOCK=block,
        num_warps=_num_warps(block),
    )


def launch_backward(dy, x, dx) -> None:
    m, n = x.shape
    if n == 0 or m == 0:
        return
    block = triton.next_power_of_2(n)
    softmax_bwd_kernel[(m,)](
        dy,
        x,
        dx,
        n,
        dy.stride(0),
        x.stride(0),
        dx.stride(0),
        BLOCK=block,
        num_warps=_num_warps(block),
    )
