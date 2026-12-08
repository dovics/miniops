# softmax

[中文版](softmax_zh.md)

The first operator in the library. It exercises the entire pipeline —
reference → CUDA → Triton → tests → benchmark → profiler — on a kernel simple
enough that any failure is in the plumbing, not the math.

## The operator

$y_{ij} = \dfrac{e^{x_{ij}}}{\sum_k e^{x_{ik}}}$

Softmax turns a row of logits into a probability distribution and is the last
step of every attention block and most sampling heads. It is **memory-bound**:
each element is touched a constant number of times regardless of how many there
are, so the runtime is set by bytes moved, not arithmetic. That single fact
drives every decision below.

### Forward: why the max shift

Computing $e^{x}$ directly in fp32 overflows to `inf` at $x > 88.72$
(`FLT_MAX ≈ 3.40e38`), and drops below $x \approx -87.34$ into denormals,
reaching zero only near $x \approx -104$. Logits of that magnitude are common
in badly-initialised models, and after the first training step they are common
in normal ones.

Softmax is shift-invariant, for any scalar $c$:

$$
\operatorname{softmax}(x - c)_i
= \frac{\exp(x_i - c)}{\sum_j \exp(x_j - c)}
= \frac{e^{-c}\,\exp(x_i)}{e^{-c}\,\sum_j \exp(x_j)}
= \operatorname{softmax}(x)_i
$$

What cancels is the factor $e^{-c}$, not $c$ itself. The identity holds in exact
arithmetic for **any** $c$ — the value of softmax does not depend on the shift.
The difference is entirely in floating point: a different $c$ sends every element
down a different rounding path, so choosing $c$ is choosing the path. Taking
$c = m$ is the path the next argument selects, at the cost of one extra row
reduction for the maximum:

$$
\begin{aligned}
m &= \max_i x_i \\
e_i &= \exp(x_i - m) \\
y_i &= \frac{e_i}{\sum_j e_j}
\end{aligned}
$$

The no-overflow guarantee does not come from that identity. It comes from the
bounded exponent argument. Let $N$ be the row length and $S = \sum_j e_j$.
Because $m$ is the maximum, the subtraction cannot change the sign (the exact
value is $\le 0$; round-to-nearest keeps it $\le 0$), so

$$
x_i - m \le 0 \quad\Longrightarrow\quad 0 < e_i = \exp(x_i - m) \le e^0 = 1
$$

The upper bound is attained only at an argmax, and there it is exactly
$\exp(0) = 1$. Hence

$$
1 \;\le\; S \;\le\; N
$$

The lower bound is that single $1$; the upper bound is the other $N-1$ terms each
being $\le 1$. The bound does not depend on the row length: even at the
`int64`-addressable limit $N \approx 9.2 \times 10^{18}$, there are 19 orders of
magnitude of headroom below `FLT_MAX ≈ 3.4 \times 10^{38}`, so accumulating $S$
cannot overflow. Numerator, denominator and quotient all lie in $[0, 1]$ or
$[1, N]$; no step leaves the fp32 range, and $S \ge 1$ also rules out division by
zero.

The argument above assumes $x_i$ and $m$ are finite. If the input itself sits
near `±FLT_MAX`, the subtraction $x_i - m$ can overflow on its own (say
$x_i \approx -\text{FLT\_MAX}$ and $m \approx +\text{FLT\_MAX}$) — but softmax of
such logits is already meaningless mathematically and outside this kernel's
contract.

Contrast the unshifted version: a single logit past 88.72 makes the first `exp`
`inf`, and the quotient becomes `NaN`. Even if no single term overflows, summing
$N$ values near `FLT_MAX` overflows during accumulation. The shift closes both
paths at once.

Two limits worth stating. Elements more than 88 below the maximum still underflow
to denormals or zero — but their true value is below $10^{-38}$, so $y_i = 0$ is
the correct answer. And an input containing `+inf` or `NaN` is not saved by the
shift: `inf - inf` is `NaN`, the forward is undefined anyway, and the kernel does
not pretend otherwise.

### Backward: the derivation

Let $y$ be the forward output and $\mathrm{d}y = \partial L / \partial y$. First
the Jacobian. Write $S = \sum_k e^{x_k}$, so $y_i = e^{x_i} / S$. Differentiating
with respect to $x_j$ splits into two cases, because $x_j$ appears both in the
numerator $e^{x_i}$ (when $j = i$) and in the denominator $S$:

For $j = i$, the quotient rule differentiates both numerator and denominator:

$$
\frac{\partial y_i}{\partial x_i}
= \frac{e^{x_i} S - e^{x_i} \cdot e^{x_i}}{S^2}
= \frac{e^{x_i}}{S} - \left(\frac{e^{x_i}}{S}\right)^2
= y_i - y_i^2
$$

For $j \ne i$, the numerator term $\partial e^{x_i}/\partial x_j = 0$ and only the
denominator contributes, through $\partial S/\partial x_j = e^{x_j}$:

$$
\frac{\partial y_i}{\partial x_j}
= -\frac{e^{x_i} \cdot e^{x_j}}{S^2}
= -y_i \, y_j
$$

The Kronecker delta $\delta_{ij}$ is 1 when $i = j$ and 0 otherwise — the
elements of the identity matrix — and it folds both cases into one line:

$$
\frac{\partial y_i}{\partial x_j} = y_i \, (\delta_{ij} - y_j)
$$

Check it: $i = j$ gives $y_i(1 - y_i) = y_i - y_i^2$; $i \ne j$ gives
$-y_i y_j$, matching the two cases above.

The Jacobian is **symmetric** ($\delta_{ij}$ is symmetric, $y_i y_j$ is
symmetric), so $\partial y_i/\partial x_j = \partial y_j/\partial x_i$. That is
why the chain rule below writes $\partial y_j/\partial x_i$ while the formula
above is stated for $\partial y_i/\partial x_j$: the indices swap, and the value
does not.

So by the chain rule

$$
\begin{aligned}
\frac{\partial L}{\partial x_i}
&= \sum_j \frac{\partial L}{\partial y_j} \frac{\partial y_j}{\partial x_i} \\
&= \sum_j \mathrm{d}y_j \, y_j \, (\delta_{ji} - y_i) \\
&= \mathrm{d}y_i \, y_i - y_i \sum_j \mathrm{d}y_j \, y_j \\
&= y_i \left( \mathrm{d}y_i - \sum_j \mathrm{d}y_j \, y_j \right)
\end{aligned}
$$

The inner sum $\langle \mathrm{d}y, y \rangle$ is a **single scalar per row**,
computed once. So:

$$
\mathrm{d}x_i = y_i \left( \mathrm{d}y_i - \langle \mathrm{d}y, y \rangle \right)
$$

with $\langle \mathrm{d}y, y \rangle = \sum_j \mathrm{d}y_j \, y_j$ as a single
row reduction.

One pass to compute the dot, one to apply it. Note what this means for memory
traffic: the backward needs `y` again. There are two choices — save the
`[M, N]` activation from the forward (extra memory, one fewer read) or recompute
it from the saved `x` (one extra read of `x` plus a pass of `exp`). Both
implementations here **recompute**. For a transformer with many attention layers
that saves an activation the size of the logits per layer, which is the usual
trade in this class of kernel.

There is a subtlety the CUDA kernel has to handle: the recomputed `y` must be
rounded through the **output dtype** before the backward math uses it. The
forward stored `y` in bf16; the backward recomputes it in fp32. Without the
rounding, the backward is using precision the saved tensor never had, and the
gradient differs from autograd's by several ulp — which is exactly what the bf16
gradient tests caught.

## Implementation

### Triton (`miniops/triton_kernels/softmax.py`)

One program per row, the whole row in a single `tl.load`, `tl.max`/`tl.sum` for
the reductions, `tl.store` at the end. About 30 lines per direction. This is the
implementation to reach for when learning: the layout is visible in the source
and Triton lowers the reductions to warp shuffles for you.

### CUDA (`csrc/softmax.cu`)

One thread block per row. Each thread owns `ITEMS` elements `blockDim` apart, so
loads coalesce; the whole row lives in **registers** between passes. The
alternative is a streaming kernel that re-reads `x` on each pass — 3 reads and
1 write instead of 1 and 1. Measured on this card:

| shape | streaming (3 reads) | cached in registers (1 read) | ratio |
|---|---:|---:|---:|
| 4096 × 1024 | 0.243 ms | 0.085 ms | 2.9× |
| 4096 × 4096 | 0.351 ms | 0.332 ms | 1.05× |
| 1024 × 16384 | 0.387 ms | 0.336 ms | 1.15× |

The benefit is large exactly where you would expect and small where you might
not: at 1024 columns the row is small enough that the three passes cost real
extra traffic, while at 4096+ columns the re-reads are largely absorbed by the
cache hierarchy and the gain drops to a few percent. An earlier version of this
table claimed 0.61 → 0.33 ms at 4096×4096; that measurement predated a block-size
change, so it compared two things at once. The numbers above were re-measured
with only the memory strategy varied. (NCU is not available here — see
[Profiling](#profiling) — so the cache explanation is a hypothesis, not a
counter reading.)

Reductions use `__shfl_down_sync` within a warp and one value per warp in shared
memory, rather than a shared-memory tree: the tree costs a `__syncthreads` per
level (8 for 256 threads), the shuffle costs none. Successive block reductions
still need a barrier between them — the second reduction overwrites the shared
slot the first is reading.

Rows longer than the register budget fall back to a streaming kernel. Without
that fallback a 32k-element row asks for more registers than an SM has, and the
launch fails with `cudaErrorLaunchOutOfResources` (also caught by the tests).

### Layout handling

Both ops accept the `torch.softmax` signature, and both accept any `dim`.
Non-last dims are handled by viewing the tensor as `[M, N]` with the reduced dim
trailing. The common case — contiguous, last dim — skips the reshape entirely;
on the backward path the Python-side `movedim`/`view` chain cost more than the
kernel launch, which is why that fast path exists.

## Correctness

252 tests passing on an RTX 3070 (`pytest -q`), no skips when the card is free
(stable across repeated runs):

- the full `dtype × shape` matrix for both backends, forward and backward,
  against the eager reference;
- gradcheck in fp64: the eager derivation for Triton, the kernel itself for CUDA;
- properties independent of the reference: rows sum to 1, agreement with
  `torch.softmax`, shift invariance, no overflow at large magnitude,
  non-contiguous inputs, every `dim` on a 3-D tensor;
- CUDA and Triton agreeing to within one ulp of the dtype — two independent
  implementations agreeing is the strongest check available here;
- randomised fuzzing over ndim 1–4, every `dim`, every dtype, contiguous and
  transposed views (`tests/test_softmax_fuzz.py`) — the curated matrix is chosen
  for known failure modes, the fuzzer finds the combinations nobody thought of;
- the claims in this document itself (`tests/test_doc_claims.py`): every
  benchmarked shape is also correctness-checked, the forward hits the memory
  roof, the forward is at parity rather than ahead at mid-size, and the
  backward beats torch by the margin stated above. Documentation that quotes
  numbers goes stale silently; assertions do not.

Max errors in fp32 against an fp64 reference: ~1e-8 forward, ~1e-8 backward. In
bf16 the error is one bf16 ulp, which is the format's limit, not the kernel's.

Two bugs the matrix caught, both silent without dtype coverage:

1. **fp16/bf16 rows were loaded and reduced in half precision.** The Triton
   kernel's reductions then lost most of the mantissa. Fixed by upcasting to
   fp32 for half dtypes and rounding back on store.
2. **bf16 gradients drifted by several ulp**, because the backward recomputed
   `y` at fp32 while the forward had stored bf16. Fixed by rounding through the
   output dtype before the backward consumes it.

## Performance

RTX 3070 (8 GB, SM 8.6). Full tables, including the CPU-dispatch side:
[`softmax_bench.md`](softmax_bench.md). Inputs are standard normal — see
[the input-distribution note](#the-input-distribution-note) for why that matters
more than it sounds.

**Kernel time** per iteration, from the CUDA activity stream:

| shape | dtype | phase | CUDA | Triton | torch | speedup (CUDA) |
|---|---|---:|---:|---:|---:|---:|
| 4096×1024 | fp32 | fwd | 0.084 ms | 0.084 ms | 0.085 ms | 1.00× |
| 4096×4096 | fp32 | fwd | 0.332 ms | 0.333 ms | 0.334 ms | 1.01× |
| 8192×2048 | fp16 | fwd | 0.168 ms | 0.167 ms | 0.176 ms | 1.05× |
| 1024×32768 | fp16 | fwd | 0.347 ms | 0.338 ms | 0.424 ms | 1.22× |
| 4096×1024 | fp32 | fwd+bwd | 0.210 ms | 0.209 ms | 0.335 ms | **1.59×** |
| 4096×4096 | fp32 | fwd+bwd | 0.827 ms | 0.828 ms | 1.329 ms | **1.61×** |
| 1024×32768 | fp16 | fwd+bwd | 1.110 ms | 0.877 ms | 1.573 ms | **1.42×** |

Read that table the way the physics suggests:

- **Forward is a tie, and cannot be anything else.** At 4096×4096 fp32 all
  three implementations move 134 MB in 0.33 ms — 400 GB/s, this card's
  achievable DRAM bandwidth. Once you are at the roof, a 1.0× ratio is a
  *success*: it means the hand-written kernel leaves nothing on the table. The
  only forward win is at 1024×32768 fp16 (1.22×), where torch's row tiling stops
  paying for 32k-element rows.
- **Backward is where the win is** (1.4–1.8×). Torch decomposes softmax's
  backward into several elementwise kernels; here it is one fused kernel that
  recomputes `y` from `x` in registers. Fewer launches, fewer passes over
  memory, less traffic.
- Triton and CUDA track each other to within 2% except at the longest row, where
  Triton's simpler layout is ~20% faster (0.877 vs 1.110 ms). That is a real
  gap, not noise: 32k-element rows are large enough that the CUDA kernel's
  per-thread 16-item cache forces a lower occupancy. Left as-is and recorded
  rather than tuned away.

### The part that is not flattering

At 4096×1024 the **kernels** win but a training step would not. Per iteration
of `fwd+bwd` at that shape:

| | kernel time | Python enqueue |
|---|---:|---:|
| miniops CUDA | 0.210 ms | 0.46 ms |
| miniops Triton | 0.209 ms | 1.03 ms |
| torch | 0.335 ms | 0.49 ms |

Python costs more than twice the kernel. In an end-to-end loop the GPU would be
idle between launches and the hand-written op would look no faster — possibly
slower, since the Triton wrapper's per-call overhead is larger than torch's.
The benchmark table marks these rows ⚠ rather than hiding them.

The cause is the Python `torch.autograd.Function` wrapper: Triton's launch
wrapper alone is ~20–40 µs per call, `Function.apply` adds ~50 µs, and
`engine:evaluate_function` over a Python node adds more. The fix is to register
the op through `torch.library.custom_op` / a C++ autograd node so the hot path
stays in C++. The harness will show whether that helped rather than assuming
it did.

### The input-distribution note

The first version of this benchmark used the *correctness* inputs — every
seventh logit scaled by 20, which is harsh on purpose. Softmax of such a row puts
about 2% of its outputs below the fp32 denormal threshold. Torch's kernel then
runs at 0.388 ms where it takes 0.331 ms on ordinary data; the hand-written
kernels are unaffected. The benchmark therefore reported an 18% forward win at
4096×4096 that had nothing to do with the kernels — it was measuring a denormal
code path in the reference.

The fix is structural: `OpSpec` now has `bench_make_inputs` separate from
`make_inputs`, so correctness can stay adversarial while the benchmark uses the
distribution a trained model actually produces. Both numbers are real; only one
of them says anything about the operator.

### A note on how these numbers were obtained

The first version used `torch.utils.benchmark.Timer.blocked_autorange`, the
obvious tool, and produced garbage: bimodal samples spanning 0.38–1.00 ms for a
kernel that takes 0.21 ms. Three separate problems, all found by checking the
harness against the profiler rather than trusting it:

1. **Clock ramping.** This card idles at 210 MHz and picks 1740 or 1965 MHz per
   burst, a ~13% swing. Sequential A-then-B measurement could land each backend
   in a different clock state, inventing speedups out of thin air. Fixed with
   paired alternating rounds.
2. **Event timing measured the gaps.** A CUDA event pair around a batch includes
   the GPU idle time while Python enqueues the next launch — which is most of
   the wall clock at small shapes. Fixed by summing device durations from the
   profiler's CUDA activity stream.
3. **The profiler polluted later CPU timings.** Attaching it leaves per-launch
   hooks that roughly doubled subsequent enqueue measurements. Fixed by
   measuring CPU cost before profiling.

Plus a fourth, found by asserting the doc's own claims in
`tests/test_doc_claims.py`: the input distribution above.

The lesson recorded in `miniops/harness/benchmarks.py`: a benchmark is a
measurement instrument, and an unvalidated one reads plausible nonsense.

## Profiling

```bash
tools/ncu_profile.sh softmax forward
```

The script asks for the metrics that decide a memory-bound kernel: achieved DRAM
throughput as a fraction of peak, bytes read/written, registers per thread, and
the occupancy limiter.

**Not yet run on this machine.** `ncu` refuses performance counters with
`ERR_NVGPUCTRPERM` unless that is enabled at the driver level, which needs root:

```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' \
    | sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u && sudo reboot
```

This is a one-time configuration, not a blocker for the harness. The "we are at the DRAM roof"
conclusion above is inferred from bytes ÷ time, not read from a counter.

## Notes on a shared 8 GB card

Two problems specific to this hardware, both now handled in the harness:

**Memory.** A single backward check peaks at ~12× the input bytes (two input
clones, two outputs, two gradients, comparison scratch). On an 8 GB card that is
fine alone and fatal when a training run holds 6.6 GB. `case_skip_reason` checks
free memory at run time — not collection time, since it changes during a
session — and skips with a stated reason rather than letting an OOM look like a
kernel bug. `conftest.py` returns cached blocks to the driver between tests.

**Bandwidth.** DRAM bandwidth is shared too. The same forward that measures
400 GB/s alone measured 184 GB/s while another job was training, which is why
the doc's claims are asserted as ratios against torch rather than as absolute
throughput.

## Reproduce

```bash
pytest tests/test_softmax_triton.py tests/test_softmax_cuda.py -q
python benches/softmax.py
```
