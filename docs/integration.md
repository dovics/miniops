# MiniMind integration plan

[中文版](integration_zh.md)

> Goal: get miniops operators running inside MiniMind's actual training loop, and make
> "before vs after" expressible as a single table.
> Every number below was measured on an RTX 3070 (8 GB), not estimated. Where it says
> "to be measured", it has not been measured yet.

## 1. Measure first, then decide what to integrate

The first move is not to write code. It is to find out where a MiniMind training step
actually spends its time. Skip this and "we optimised an operator" turns into
"we optimised an operator worth 0.6%".

Test conditions (matching MiniMind's default training config):

| item | value |
|---|---|
| model | hidden 768, 8 layers, 8 heads / 4 KV heads, head_dim 96 |
| precision | bf16 autocast (`train_pretrain.py` defaults to `--dtype bfloat16`) |
| batch × seq | 16 × 340 |
| hardware | RTX 3070, 8 GB, SM 8.6 |
| time per step | **146 ms** (forward + backward + AdamW) |

### 1.1 Where the time goes

Aggregated by kernel category (`torch.profiler`, CUDA activity stream, mean of 5 steps):

| category | ms/step | share |
|---|---:|---:|
| elementwise | 64.84 | **44.2%** |
| matmul | 53.20 | 36.3% |
| optimizer (AdamW) | 12.61 | 8.6% |
| other | 9.67 | 6.6% |
| attention (fused flash) | 5.40 | 3.7% |
| **softmax** | **0.93** | **0.6%** |
| copy/cat | 0.10 | 0.1% |

### 1.2 This table overturns the original assumption

We built a complete softmax implementation first, and it accounts for **0.6%** of a
MiniMind step. The reason is simple:

```python
self.flash = hasattr(F, 'scaled_dot_product_attention') and config.flash_attn
...
if self.flash and (seq_len > 1) and ...:
    output = F.scaled_dot_product_attention(xq, xk, xv, ...)
```

MiniMind defaults to Flash Attention, so softmax is **fused into the attention kernel**.
Swapping out `F.softmax` on its own changes training speed by approximately nothing.

That does not make the softmax work wasted — it produced the harness, the CUDA/Triton
pair, and the benchmarking methodology that every later operator builds on. But it is
**not** the first thing to wire into MiniMind.

## 2. First target: RMSNorm

### 2.1 Why this one

`elementwise` is 44.2%, the largest single bucket. Break it open and the biggest piece
is RMSNorm. MiniMind writes it as:

```python
def norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

def forward(self, x):
    return (self.weight * self.norm(x.float())).type_as(x)
```

That eager chain expands into **6–7 kernels** per call:

`pow` → `mean` (reduce) → `add` → `rsqrt` → `mul` → `mul` (weight) → `type_as` (DtoD memcpy)

And it is called **33 times** per training step:

| location | calls |
|---|---:|
| `input_layernorm` (one per layer) | 8 |
| `post_attention_layernorm` | 8 |
| `q_norm` (inside attention) | 8 |
| `k_norm` | 8 |
| `model.norm` (final) | 1 |
| **total** | **33** |

33 calls × ~7 kernels ≈ **230 redundant kernel launches**, all elementwise, all
reading and writing device memory.

### 2.2 Measured gain

Replacing RMSNorm with a fused implementation (using `F.rms_norm` to establish the
upper bound), alternating A/B, 4 rounds:

| version | ms/step | kernels/step |
|---|---:|---:|
| original | 146.67 | 1645 |
| fused RMSNorm | 125.80 | **1159** |
| | **−20.86 ms (−14.2%)** | **−486 launches** |

Four alternating rounds, very low variance (145.96–146.85 vs 125.36–126.26). The number
is reproducible.

> **Our own implementation later beat this "upper bound", and the reason is the measured
> path.** The table above uses `F.rms_norm`, but in MiniMind's real call the `weight` is
> fp32 and the input bf16, so `F.rms_norm` trips a dtype-mismatch check and **does not
> fuse** (8 kernels, 0.428 ms/call). It still saved 20.86 ms only because eager is slower
> still — not because it had been reduced to one kernel. With a kernel that handles the
> mixed dtype directly (HYPE-51) the end-to-end gain is **−25.91%** at the same `16 × 1`
> condition and **−28.41%** on the real `32 × 8` training loop (§5.2). The "1.04× vs
> `F.rms_norm`" in the HYPE-51 docs is the same story: that benchmark feeds a same-dtype
> weight.

### 2.3 Where this is easy to misread

RMSNorm's own kernel time is only **7.3 ms**, yet fusing it saves **20.9 ms**. Where do
the other 13.6 ms come from?

From indirect costs eliminated along the way:

| kernel eliminated | time saved | launches |
|---|---:|---:|
| `vectorized_elementwise_kernel<4>` | −10.82 ms | −132 |
| `elementwise_kernel<128, 2>` | −7.66 ms | −100 |
| another elementwise | −2.89 ms | −54 |
| `Memcpy DtoD` (the fp32→bf16 in `.type_as`) | **−2.49 ms** | **−33** |
| `reduce_kernel` | −1.45 ms | −33 |

**The real gain is 486 fewer launches and 33 avoided memory round trips — not faster
arithmetic.** That matters: at this model size, on this card, the largest available win
is in launch overhead and memory traffic, not in computation.

## 3. Integration architecture

### 3.1 Three principles

1. **Do not modify MiniMind.** The integration layer monkey-patches from outside, so the
   MiniMind checkout stays clean and `git pull`-able.
2. **Per-operator switches.** Each operator can be enabled or disabled independently,
   which makes A/B possible and any step revertible.
3. **Numerical verification at every step.** Loss and gradients are compared right after
   the swap. "Faster but different" is not accepted.

### 3.2 Layout

```
miniops/                          # operator library (existing)
  harness/                        # correctness + benchmark harness
  ops/                            # autograd.Function wrappers
  ...

integrations/
  minimind/
    patch.py                      # monkey-patch entry point
    verify.py                     # numerical equivalence checks
    bench_ab.py                   # A/B benchmark, emits the report table
    README.md                     # usage
```

### 3.3 Usage

```python
from integrations.minimind.patch import apply
apply(["rmsnorm", "backend=cuda"])   # swap RMSNorm only (CUDA backend)
apply(["rmsnorm", "backend=triton"]) # swap RMSNorm only (Triton backend)
apply([])                            # restore everything
```

Running it (inside MiniMind's venv):

```bash
/home/dovics/data/minimind/.venv/bin/python integrations/minimind/verify.py
/home/dovics/data/minimind/.venv/bin/python integrations/minimind/bench_ab.py --preset doc --preset official
```

## 4. Roadmap

Ordered by measured gain ÷ implementation cost. Each entry states the expected gain and
how it will be verified.

| order | operator | basis | expected gain | status |
|---|---|---|---:|---|
| 1 | **RMSNorm** (fwd+bwd) | 33 calls/step, ~7 kernels each | **−25.91%** (16×1 measured; −28.41% at 32×8) | **implemented and integrated** |
| 2 | **fused cross-entropy** | logits are 5440 × 6400; CE walks that tensor several times | to be measured | not started |
| 3 | **SwiGLU fusion** (`silu(gate(x)) * up(x)`) | MLP elementwise, same 44.2% bucket | to be measured | not started |
| 4 | softmax | only relevant with `--flash_attn False` | 0.6% ceiling | implemented |
| 5 | matmul | 36.3%, but cannot beat cuBLAS | negative | will not do |

### Why RMSNorm is first

- The gain is measured, not estimated: −25.91% at 16×1, −28.41% at 32×8
- It is called often (33×/step) and each call carries the most redundancy (~7 kernels)
- The acceptance criterion is the easiest to state: loss must be bit-identical, or within
  one ulp, before and after
- It is a standard row reduction, so it reuses the same harness as softmax

### Why matmul is not on the list
matmul is 36.3%, which looks large. But PyTorch dispatches to cuBLAS tensor-core kernels
(`ampere_bf16_s1688gemm`, `cutlass_80_tensorop_bf16_s16816gemm`), and those are
extremely hard to match by hand. The softmax result already showed the pattern: at the
bandwidth/compute roof, 1.0× *is* success. Spending time rewriting matmul at this model
size has negative expected value.

That conclusion is itself part of the deliverable — **knowing what not to optimise is
worth more than what you do optimise.**

## 5. How "optimisation impact" gets measured

This is the part that most needs to be unambiguous. "It got faster" is not a result; a
reproducible table is.

### 5.1 Three levels

| level | metric | why it is needed |
|---|---|---|
| **kernel** | device time of one kernel | shows the operator itself is well written |
| **training step** | ms/step, kernels/step | shows it matters in the real model |
| **convergence** | loss curve at equal step count | shows speed did not break the model |

The first two are performance. The third is **correctness**. Performance alone is
"faster, possibly wrong", which in training is a disaster.

### 5.2 The measured report table

Produced by `integrations/minimind/bench_ab.py` (5 alternating rounds × 12 micro-steps;
per-round CV in the tables). The three generated tables are
`docs/integration_ab_doc.md`, `_doc_acc8.md` and `_official.md`:

```
MiniMind 8L-768H · RTX 3070 · bf16 · seq 340 · miniops RMSNorm (CUDA backend)

condition         batch×accum   ms/step   ±CV     kernels/step   vs base
baseline (eager)  16 × 1        149.10    0.16%      1659        1.00×
+ miniops RMSNorm 16 × 1        110.47    0.18%       970        1.35×   (−25.91%)
baseline (eager)  16 × 8        138.70    0.12%      1719        1.00×
+ miniops RMSNorm 16 × 8        100.07    0.12%      1030        1.39×   (−27.85%)
baseline (eager)  32 × 8        265.65    0.20%      1719        1.00×
+ miniops RMSNorm 32 × 8        190.19    0.18%      1030        1.40×   (−28.41%)
```

`ms/step` is **per micro-step** (one forward + backward), the unit the 146.67 baseline
was quoted in. `16 × 1` is the condition every earlier number in this doc was measured
under; `32 × 8` is `train_pretrain.py`'s real default (it fits at 5.97 GiB peak). The
Triton backend is a further ~1% faster (109.36 / 98.99 / 187.94 across the three).

Correctness (`integrations/minimind/verify.py`, both backends pass):
- Forward: the 32 norms that receive **bf16** are within **1 ulp, ≥99.9958%
  bit-identical**; the first block's norm receives **fp32** (autocast leaves the embedding
  output fp32, so `.type_as` is a no-op) — 1.6e-7 RMS relative error, and against an fp64
  oracle no further off than eager.
- Backward (against fp64 truth, sampled per module): **`dx` is 7–25× closer to the truth
  than eager's** — 3.16e-2 (eager) → 1.66e-3 RMS relative in bf16, 3.90e-6 → 1.67e-6 in
  fp32, because the kernel keeps `rstd` and the row `dot` in fp32 and rounds once while
  eager rounds intermediates. `dw` is a tie at the fp64 noise floor (3.2e-5 vs 1.8e-5
  bf16).
- Gradient vector: L2 relative 9.9e-3, cosine 0.999951. For reference, **the same eager
  arm run twice** differs by 3.7e-3 and cosine 0.999993 — that is the noise floor of the
  gradient reduction even at a fixed seed.
- 100 real training steps (AdamW each step, batch 2): final loss differs by 0.3–0.8%, and
  the per-step relative difference grows from 1.2e-4 to ≤5.6e-3, with both arms identical
  for the first ~10 steps. That is an AdamW trajectory accumulating a 1-ulp `dx`, not an
  operator error.

**The gain is about twice the old "−14.2% upper bound", and the old bound is why.**
`F.rms_norm` under bf16 autocast with MiniMind's fp32 `weight` trips a dtype-mismatch
check and **does not fuse**: it falls back to 8 kernels at 0.428 ms/call — exactly the
33×8 launches, the 2.48 ms of DtoD `.type_as` copies and ~14 ms of elementwise the old
numbers describe. Give it a bf16 weight and it is 1 kernel at 0.0455 ms. The old "upper
bound" was measured against that eager fallback, not against a fused kernel; a kernel
that handles the mixed dtype directly beats it.

Attribution (16×1 condition, device time per step, from `bench_ab.py`'s profiler pass):

| bucket | eager | patched | removed | kernels removed |
|---|---:|---:|---:|---:|
| elementwise | 49.11 | 18.58 | **−30.53** | −528 |
| memcpy/copy | 18.94 | 9.33 | **−9.62** | −161 |
| reduce | 5.14 | 0.56 | **−4.59** | −99 |
| matmul | 58.62 | 58.64 | −0.02 | 0 |
| optimizer | 14.48 | 14.48 | 0 | 0 |
| attention/softmax | 0.93 | 0.93 | 0 | 0 |
| **total** | **148.56** | **110.11** | **−38.46** | **−689** |

Matmul and the optimizer do not move; the whole gain is launches and memory round-trips
around the norm.

### 5.3 Measurement discipline

Carried over from three problems already hit and fixed (documented in
`miniops/harness/benchmarks.py`):

1. **Alternate A/B; never measure sequentially.** This card idles at 210 MHz and boosts
   to 1740 or 1965 MHz, so sequential runs can book clock drift as a speedup.
2. **Take kernel time from the CUDA activity stream**, not from an event pair — an event
   pair includes the gaps where Python is still enqueuing.
3. **Measure CPU enqueue cost before attaching the profiler**, or the profiler's hooks
   inflate every later timing.

The RMSNorm numbers above were taken this way: 5 alternating rounds, 0.10–0.25% CV per round.

## 6. Next steps

1. ✅ Implement RMSNorm in `miniops` (CUDA + Triton, forward + backward), verified by the
   existing harness
2. ✅ Create `integrations/minimind/`: `patch.py` + `verify.py` + `bench_ab.py`
3. ✅ Run the A/B; the measured table is in §5.2 (`docs/integration_ab*.md` is generated
   by the script)
4. Then decide whether the second operator is CE or SwiGLU — from the time distribution
   *after* RMSNorm is fused, not by intuition (S3)

**On batch 32 (old note corrected):** "MiniMind's default batch 32 OOMs on this 8 GB
card" no longer holds. Re-measured on the trainer's real path, `32 × 8` peaks at
**5.97 GiB** and fits. The old OOM reading was probably taken while the card was busy.
One `16 × 1` condition is kept only so the numbers stay comparable with the earlier
tables in this doc.
