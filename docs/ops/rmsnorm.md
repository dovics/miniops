# RMSNorm

[中文版](rmsnorm_zh.md)

The second operator in the library, and the first one written against a real
training loop: MiniMind calls `RMSNorm` 33 times per step (8 layers ×
input/post-attention norm, q_norm, k_norm, plus the final `model.norm`). In
eager PyTorch each call decomposes into 6–7 kernels, one of which is the
fp32→bf16 `Memcpy DtoD` that `.type_as(x)` costs. Replacing all 33 with one
fused kernel each is the measured **−14.2%** step-time upper bound
(146.67 → 125.80 ms/step on an RTX 3070, batch 16 × seq 340).

This document is the operator itself: what it computes, how the gradients are
derived, how the two kernels are built, and what they measure against
`F.rms_norm`.

## The operator

RMSNorm normalises each row by its root-mean-square, then scales by a learned
weight. Unlike LayerNorm it does **not** subtract the mean and has **no bias**:

$$y_i = w_i \cdot \frac{x_i}{\sqrt{\tfrac{1}{N}\sum_j x_j^2 + \epsilon}}
     = w_i \, x_i \, r, \qquad r = \left(\tfrac{1}{N}\sum_j x_j^2 + \epsilon\right)^{-1/2}$$

MiniMind's eager version is exactly

```python
def forward(self, x):
    return (self.weight * self.norm(x.float())).type_as(x)

def norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

Three properties of that snippet are load-bearing, and the kernels reproduce all
three:

1. **The reduction runs in fp32.** A 768-element bf16 row squares to ~1e2 and
   sums to ~1e3; bf16 has 8 mantissa bits, so the tail of that sum is rounding
   noise. `.float()` is not decoration — a kernel that accumulates in bf16 gives
   a visibly different answer.
2. **The weight multiply is fp32.** In MiniMind `weight` is an fp32 `Parameter`
   and `x` is bf16 under autocast, so `weight * (...) ` is fp32 and only the
   product is rounded. Loading the weight as bf16 first would round the scale
   before multiplying it, which is one bf16 ulp off the eager result.
3. **`.type_as(x)` is a separate kernel in eager.** Measured at 22 KB per call
   × 33 calls ≈ 2.5 ms per step of pure device-to-device copy. A fused kernel
   writes the target dtype directly and that cost disappears.

### Why rsqrt and not 1/sqrt

One instruction instead of two, and the intermediate is bounded: `rsqrt` is
`1/sqrt` but computed without materialising the square root, so it never
produces a value near overflow on the way. The rounding differs from
`1/sqrt(v)` by at most one ulp. The kernels use `rsqrtf` (CUDA) and
`tl.rsqrt` (Triton) for fp32; Triton has no fp64 `rsqrt` lowering, so fp64 takes
the exact `1/sqrt` path there. Both are checked against the same eager reference
at fp64, which is what would catch a wrong choice.

## The backward

Let `dy = ∂L/∂y`, `dz_i = dy_i w_i`, and `N` the row length. Because `r`
depends on **every** element of the row,

$$\frac{\partial r}{\partial x_i} = -\frac{x_i\, r^3}{N}$$

the chain rule gives two terms for `dx`:

$$dx_i = r\, dz_i - \frac{r^3}{N}\, x_i \sum_j dz_j x_j$$

The sum `⟨dz, x⟩` is **one scalar per row**, so the backward is one row
reduction plus one pass to apply it — the same shape as softmax's backward.

The weight gradient reduces over rows, not columns:

$$dw_i = \sum_{\text{rows}} dy_i \, x_i \, r$$

That asymmetry is why the kernel has three pieces (forward, `dx`, `dw`) rather
than one backward kernel: `dx` is row-local, `dw` is column-local.

## Implementation

### Triton (`miniops/triton_kernels/rmsnorm.py`)

Forward and `dx`: one program per row tile, the row loaded once, `tl.sum` for
the reduction. `dw`: a two-stage deterministic reduction — a grid over
(column block, row chunk) writes one partial row per chunk, then a second kernel
sums those rows. Every (row chunk, column) pair is owned by exactly one program,
so no atomics are needed and repeated runs are bit-identical.

Two performance traps here, both found by profiling rather than by reasoning:

* **One program per column strip serialises `dw`.** With 768 columns and 128
  columns per block that is 6 programs on 48 SMs. Distributing the *row* axis
  over the grid instead is what made the kernel parallel.
* **A `[64, 1024]` fp32 tile is 256 KB per program.** Triton spills it to local
  memory and the kernel costs 6× what it should (481 µs vs 81 µs at 5440×768).
  Walking the rows one at a time, accumulating into one `BLOCK_N` vector, keeps
  the whole working set in registers.

Saving `rstd` (one value per row, fp32 — fp64 for fp64 input) is what lets the
backward skip recomputing the sum of squares. At 5440 rows that is 22 KB, against
re-reading the whole `[5440, 768]` input.

### CUDA (`csrc/rmsnorm.cu`)

Two layouts, chosen by row width:

* **Rows ≤ 256 columns (the q/k norm, `head_dim = 96`): one warp per row,
  8 rows per block.** The row lives inside one warp, so the reduction is a bare
  `__shfl_down_sync` — no shared memory and no `__syncthreads`. The block-per-row
  version left 160 of 256 threads idle at 96 columns.
* **Wider rows: one block per row, the row cached in registers** between the
  sum-of-squares pass and the normalisation pass. `ITEMS` elements per thread
  at `blockDim` stride, so loads coalesce. Rows past the register budget
  (> 16k elements) fall back to a streaming kernel.

`dw` is two deterministic stages: a partial kernel (grid over column blocks ×
row tiles, each thread holding `ITEMS` columns at `blockDim` stride) and a
reduce kernel that sums the tiles in fixed order. Three layout decisions, each
measured:

| what | wrong version | right version |
|---|---:|---:|
| column-major partial (stage 2 reads at stride `row_tiles`) | 40 µs | 5 µs |
| 32-thread blocks (24 warps total, latency-bound kernel) | 1100 µs | 88 µs |
| one column per thread (a third of each transaction used at 96 cols) | 53 µs | 25 µs |

### Dispatch and dtype handling

Both ops accept `rmsnorm(x, weight, eps)` with a 1-D weight of `x.shape[-1]` and
return `x`'s dtype. The output is written in the target dtype by the kernel —
there is no Python-side `.to(x.dtype)`, which is the whole point (see property 3
above). Input dtypes: fp32, fp16, bf16, fp64. Weight dtypes: matching the input,
or fp32 for fp16/bf16 input (the autocast case).

## Correctness

`pytest -q` is green (407 passed) on an RTX 3070 with the card free. The rmsnorm
suite is 150 cases:

* the full `dtype × shape` matrix for both backends, forward and backward,
  against the eager reference;
* gradcheck in fp64 on the **kernel itself** for both backends — fp64 works on
  CUDA and, via `1/sqrt`, in Triton;
* shapes that matter: `(5440, 768)` and `(5440, 96)` (the real ones), `(17, 1000)`
  (non-power-of-two), `(1, 96)` (single row), `(2, 8, 96)` (3-D input, the shape
  q_norm sees), `(3, 20000)` (past the register budget, so the streaming path
  runs).

Max error against the fp64 oracle, at the two real shapes:

| dtype | fwd | dx | dw |
|---|---:|---:|---:|
| fp32 | 1.1e-6 | 1.5e-6 | 7.7e-6 |
| fp16 | 3.9e-3 | 3.8e-3 | 5.4e-2 |
| bf16 | 3.0e-2 | 3.0e-2 | 4.9e-1 |
| fp64 (CUDA) | 3.6e-15 | 1.8e-15 | 1.0e-14 |
| fp64 (Triton) | 1.2e-12 | 1.3e-12 | 2.2e-11 |

**Against MiniMind's eager formula in bf16, both backends are bit-identical on
≥ 99.999% of elements and within exactly one bf16 ulp on the rest**
(`tests/test_rmsnorm_ops.py`). That is the training-correctness bar this operator
was given — "one ulp or identical", not "approximately equal". The residual ulp
is the reduction order: summing 768 squares lane-by-lane in a warp is a
different order from `torch.mean`, and the resulting `r` differs by one fp32 ulp,
which occasionally rounds across a bf16 boundary. It is not a bug and it cannot
be removed without computing `r` in fp64, which would be slower and would no
longer match what the model does today.

## Performance

RTX 3070 (8 GB, SM 8.6). Full tables, including the CPU-dispatch side:
[`rmsnorm_bench.md`](rmsnorm_bench.md). Generated by
`python benches/rmsnorm.py`, not transcribed.

**Kernel time** per iteration, from the CUDA activity stream, at the two shapes
MiniMind actually calls:

| shape | dtype | phase | Triton | CUDA | `F.rms_norm` | best speedup |
|---|---|---:|---:|---:|---:|---:|
| 5440×768 | bf16 | fwd | 0.0431 ms | 0.0426 ms | 0.0442 ms | 1.04× |
| 5440×768 | bf16 | fwd+bwd | 0.1559 ms | 0.1650 ms | 0.1628 ms | 1.04× |
| 5440×768 | fp32 | fwd | 0.0839 ms | 0.0840 ms | 0.0974 ms | 1.18× |
| 5440×768 | fp32 | fwd+bwd | 0.2956 ms | 0.2951 ms | 0.3525 ms | 1.23× |
| 5440×96 | bf16 | fwd | 0.0076 ms | 0.0043 ms | 0.0136 ms | **3.16×** |
| 5440×96 | bf16 | fwd+bwd | 0.0231 ms | 0.0250 ms | 0.0501 ms | **2.18×** |
| 5440×96 | fp32 | fwd | 0.0073 ms | 0.0057 ms | 0.0170 ms | **2.97×** |
| 5440×96 | fp32 | fwd+bwd | 0.0404 ms | 0.0502 ms | 0.0644 ms | **1.60×** |

How to read it:

* **The forward is at the memory roof**, and cannot be more: at 5440×768 bf16 all
  three implementations move ~25 MB in ~44 µs, which is this card's achievable
  bandwidth. A 1.03× ratio there is a win of exactly the amount the DRAM roof
  allows.
* **The big win is the narrow row** (3.16× on CUDA, 1.79× on Triton). `F.rms_norm`
  launches one 256-thread block per row; at 96 columns 160 of those threads do
  nothing. The warp-per-row path has no idle lanes and no barrier.
* **`fwd+bwd` wins everywhere but by less**, because torch's backward is already
  three reasonably-sized kernels and ours is three launches too — the gain is
  in the narrow-row geometry, not in kernel count.
* **Tiny shapes (32 rows) are slower than torch.** Three launches plus a
  `torch.zeros` against torch's three is a wash on kernel time, and the extra
  Python dispatch puts us behind. Those rows are marked ⚠ in the table; nothing
  in MiniMind calls RMSNorm on 32 rows (the smallest real call is 2720 rows).

### The part that is not flattering

At the real shapes the **kernels** win but Python costs more than they do:
pre-dispatch CPU is 0.07–0.09 ms per forward for CUDA, against 0.04–0.08 ms for
`F.rms_norm`, and `fwd+bwd` is ~1.0 ms against ~0.65 ms. That is the
`autograd.Function` wrapper, the same issue softmax's doc records. It is why
33 fused calls cannot be assumed to deliver the full −14.2%: the step saves the
elementwise and DtoD kernels, but each call also pays Python's dispatch. Stage 2
(`integrations/minimind`, the A/B harness) is where that ratio gets measured
instead of assumed.

The `torch.zeros` in Triton's `dw` is one extra launch; it is there so a
mistyped partial buffer cannot silently accumulate into garbage.

## Profiling

```bash
tools/ncu_profile.sh rmsnorm forward
```

Same permission caveat as softmax: `ncu` refuses counters on GeForce drivers
until `NVreg_RestrictProfilingToAdminUsers=0` is set. Nothing here depends on
counter readings — the layout numbers above are kernel-time A/B measurements.

## Reproduce

```bash
pytest tests/test_rmsnorm_cuda.py tests/test_rmsnorm_triton.py -q
python benches/rmsnorm.py
```
