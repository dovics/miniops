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
apply(["rmsnorm"])          # swap RMSNorm only
apply(["rmsnorm", "ce"])    # swap RMSNorm + fused cross-entropy
apply([])                   # restore everything
```

## 4. Roadmap

Ordered by measured gain ÷ implementation cost. Each entry states the expected gain and
how it will be verified.

| order | operator | basis | expected gain | status |
|---|---|---|---:|---|
| 1 | **RMSNorm** (fwd+bwd) | 33 calls/step, ~7 kernels each | **−14.2%** (measured upper bound) | to implement |
| 2 | **fused cross-entropy** | logits are 5440 × 6400; CE walks that tensor several times | to be measured | not started |
| 3 | **SwiGLU fusion** (`silu(gate(x)) * up(x)`) | MLP elementwise, same 44.2% bucket | to be measured | not started |
| 4 | softmax | only relevant with `--flash_attn False` | 0.6% ceiling | implemented |
| 5 | matmul | 36.3%, but cannot beat cuBLAS | negative | will not do |

### Why RMSNorm is first

- The gain is measured, not estimated: 14.2%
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

### 5.2 What the report table looks like

Produced by `integrations/minimind/bench_ab.py` (illustrative; numbers to be measured):

```
MiniMind 8L-768H · RTX 3070 · bf16 · batch 16 × seq 340

config                      ms/step   kernels/step   vs base   loss@100step
baseline (eager)             146.67           1645     1.00×         4.9259
+ fused RMSNorm              125.80           1159     1.17×        ~4.9259
+ fused CE                      ...            ...       ...            ...
```

`vs base` and `loss@100step` have to improve together. Either one alone is not evidence.

### 5.3 Measurement discipline

Carried over from three problems already hit and fixed (documented in
`miniops/harness/benchmarks.py`):

1. **Alternate A/B; never measure sequentially.** This card idles at 210 MHz and boosts
   to 1740 or 1965 MHz, so sequential runs can book clock drift as a speedup.
2. **Take kernel time from the CUDA activity stream**, not from an event pair — an event
   pair includes the gaps where Python is still enqueuing.
3. **Measure CPU enqueue cost before attaching the profiler**, or the profiler's hooks
   inflate every later timing.

The RMSNorm numbers above were taken this way: 4 alternating rounds, under 1% variance.

## 6. Next steps

1. Implement RMSNorm in `miniops` (CUDA + Triton, forward + backward), verified by the
   existing harness
2. Create `integrations/minimind/` with `patch.py` + `verify.py` first
3. Run the A/B and fill the measured table into this document
4. Then decide whether the second operator is CE or SwiGLU — by measurement, not by
   intuition

**Constraint:** MiniMind's default batch 32 OOMs on this 8 GB card (measured), so
integration verification runs at batch 16. Reproducing the official training config
needs a card with more memory.
