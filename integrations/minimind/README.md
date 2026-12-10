# MiniMind integration layer

[中文版](README_zh.md)

Monkey-patch miniops operators into MiniMind's training loop, prove they compute
the same thing, and measure the difference with an alternating A/B benchmark.
Nothing here edits MiniMind: the patch replaces the `forward` of the `RMSNorm`
*class object*, which reaches all 33 instances (8 input + 8 post-attention + 8
`q_norm` + 8 `k_norm` + 1 final `model.norm`).

```
integrations/minimind/
  patch.py       apply(["rmsnorm"]) / apply(["rmsnorm", "backend=cuda"]) / apply([]) — reversible
  verify.py      per-module ulp comparison + 100-step loss/gradient equivalence
  bench_ab.py    alternating A/B, kernel counts from the CUDA activity stream
  train.py       run MiniMind's own trainer with the patch applied
  train_ab.py    train twice — eager vs patched — and time the whole loop
  _env.py        paths, interpreter, dataset/batch construction
  README.md      this file
  README_zh.md   本文件的中文版
```

## Interpreter

Both backends are implemented; which one gets patched in is an explicit choice:

```python
apply(["rmsnorm"])                    # Triton — the default
apply(["rmsnorm", "backend=cuda"])    # our hand-written CUDA extension
apply([])                             # back to eager
```

The default is **Triton**, because it needs no CUDA toolchain and therefore works
in any interpreter; the two are within ~1% of each other end to end at MiniMind's
shapes. Every number in this README and in `docs/integration*.md` was measured
with **CUDA** (`bench_ab.py` runs all three arms — eager, CUDA, Triton — so the
generated tables show both).

The model runs in **MiniMind's own venv** (`/home/dovics/data/minimind/.venv`,
Python 3.13.3, torch 2.15.0+cu132, Triton 3.9.0) — it is the only one with
`transformers` and `datasets`. miniops is put on `sys.path`; the CUDA extension
is JIT-rebuilt for that interpreter by torch and cached under
`~/.cache/torch_extensions` (cold build ≈ 3 min, warm ≈ 0.4 s).

The two venvs disagree on Python, torch and Triton (miniops is 3.12 /
torch 2.9.0+cu128), so a kernel benchmarked in one is not automatically the one
running in the other. Both were re-built and re-checked here.

The scripts re-exec themselves under MiniMind's interpreter when started with a
Python that cannot import `transformers` — `python integrations/minimind/verify.py`
works from either venv:

```bash
MINIMIND=/home/dovics/data/minimind

# numerical equivalence, both backends (~4 min)
$MINIMIND/.venv/bin/python integrations/minimind/verify.py

# A/B benchmark, 5 alternating rounds per condition (~2–3 min each)
for p in doc doc_acc8 official; do
  $MINIMIND/.venv/bin/python integrations/minimind/bench_ab.py --preset $p \
      --rounds 5 --write docs/integration_ab_$p.md
done
```

`ninja` is now installed in MiniMind's venv (`uv pip install ninja pytest`).
torch needs the *executable* on `PATH`; `_env.ensure_paths()` adds the running
interpreter's `bin` for you — this is the "Ninja is required" trap both HYPE-51
and the roadmap audit hit with ninja installed but off `PATH`.

## Running an actual training with the patch

`trainer/train_pretrain.py` ends in `if __name__ == "__main__":` and never imports
this package, so there is no hook to patch through. `train.py` is that hook: it
applies the patch, then hands control to the trainer's own `__main__` with
`runpy` — the loop, data pipeline, optimizer, LR schedule and checkpointing are
all the trainer's code, none of it reimplemented here.

```bash
MINIMIND=/home/dovics/data/minimind

# 20 micro-steps, CUDA backend (~40 s on a 3070)
$MINIMIND/.venv/bin/python integrations/minimind/train.py --backend cuda --max-steps 20

# the same 20 steps unpatched, for a loss comparison
$MINIMIND/.venv/bin/python integrations/minimind/train.py --eager --max-steps 20

# see what would run, without running it
$MINIMIND/.venv/bin/python integrations/minimind/train.py --backend cuda --max-steps 20 --dry-run

# anything the wrapper does not know goes to train_pretrain.py
$MINIMIND/.venv/bin/python integrations/minimind/train.py --backend cuda -- --learning_rate 1e-3
```

Verified end to end: 20 steps, loss 8.369 → 7.844, and the patched op is called
**66 times over 2 micro-steps** — exactly 33 norm sites × 2 (forward + backward),
counted by wrapping the op, so the patch is genuinely live inside the trainer and
not merely configured.

Three defaults differ from a bare `python -m trainer.train_pretrain`, all to keep
a smoke run from touching anything real:

| flag | trainer default | here | why |
|---|---|---|---|
| `--save_weight` | `pretrain` | `pretrain_miniops` | never overwrite `checkpoints/pretrain_768.pth` |
| `--num_workers` | 8 | 0 | each worker re-imports `datasets` and pins the 1.2 GB JSONL; dominates a short run |
| `--log_interval` | 100 | 10 | see the loss curve in a 20-step run |

`--max-steps` truncates the dataset rather than rewriting the loop: the trainer
computes `iters = len(loader)` and logs/saves at `step == iters`, so a smaller
file shortens the epoch through the trainer's own logic.

## End-to-end training A/B (the headline number)

`bench_ab.py` measures the model step in isolation. `train_ab.py` runs the
**trainer itself** twice — same seed, same data, same LR schedule, same
checkpointing — and times the whole loop:

```bash
$MINIMIND/.venv/bin/python integrations/minimind/train_ab.py --steps 1000 --rounds 3
```

Result (1000 micro-steps/run, batch 32 × accum 8, 3 interleaved rounds, ~25 min):

| arm | wall clock s | training s | ms/micro-step | speedup | final loss |
|---|---:|---:|---:|---:|---:|
| eager | 281.7 | 262.2 | 262.2 | 1.00× | 5.3743 |
| + miniops RMSNorm (cuda) | 208.2 | 188.7 | 188.7 | **1.39×** | 5.3750 |

**Paired per-round speedup 1.39× ± 0.02** (rounds 1.40×, 1.37×, 1.40×) — 28%
less training time. Losses track within 0.0007 at step 1000 (see the curve in
`docs/train_ab.md`, which also shows that the weight difference between arms is
no larger than between two runs of the same arm).

Two things that matter for reading this correctly:

* **The per-arm CV is 1.9% / 2.5%, above the 1% bar — but that is drift, not
  noise.** Over a 15-minute run the card gets monotonically faster (thermal and
  clock settling: eager measured 266.8 → 262.8 → 257.0 s across rounds). Both
  arms drift the *same way*, so a per-arm mean inherits it while a per-round
  ratio cancels it. The paired ratio is the statistic to quote; the per-arm CVs
  are printed precisely so the drift is visible rather than hidden.
* **Checkpoint saving is inside both arms' wall time.** The trainer always
  saves on its last step (1.4 GiB, ~10 s). It is a constant added to both, so
  the speedup above is slightly *conservative*.

This is ~1.39×, not the ~2× a naive `262/189` reading of a 20-step smoke run
suggests — short runs are dominated by startup and by the card being cold.

## What one "training step" means

`train_pretrain.py` defaults to `batch_size=32`, `accumulation_steps=8`: AdamW
and `clip_grad_norm_` run once per 8 **micro**-steps. `docs/integration*.md` §1.1
profiled the optimizer every step and therefore overstated it 12× (12.61 ms/8.6%
vs 0.69%). `bench_ab.py` names the loop it measured:

| preset | batch | accum | what it is |
|---|---:|---:|---|
| `doc` | 16 | 1 | the condition all published numbers in the doc were measured under |
| `doc_acc8` | 16 | 8 | the trainer's accumulation, at a batch that leaves headroom |
| `official` | 32 | 8 | the trainer's actual default (fits: 5.97 GiB peak) |

`ms/step` in the tables is always **per micro-step** (one forward + backward),
which is the unit the 146.67 baseline was quoted in.

## Results (RTX 3070 8 GB, bf16, seq 340, 5 alternating rounds)

Full tables: `docs/integration_ab*.md` (generated). CUDA backend:

| condition | baseline ms/micro-step | + miniops RMSNorm | gain | kernels |
|---|---:|---:|---:|---|
| `doc` 16×1 | 149.10 | **110.47** | **−25.91%** | 1659 → 970 |
| `doc_acc8` 16×8 | 138.70 | **100.07** | **−27.85%** | 1719 → 1030 |
| `official` 32×8 | 265.65 | **190.19** | **−28.41%** | 1719 → 1030 |

Per-round variance is 0.10–0.25% (CV) — well inside the 1% bar. Triton is a
further ~1% faster than CUDA here (109.36 / 98.99 / 187.94).

**The gain is roughly twice the documented −14.2% upper bound, and the upper
bound is why.** `F.rms_norm(x, shape, weight)` under bf16 autocast with
MiniMind's fp32 `weight` hits a dtype-mismatch check and **does not fuse**: it
falls back to 8 kernels, 0.428 ms/call (that is the 33×8 = 264 launches, the
2.48 ms of DtoD `.type_as` copies and ~14 ms of elementwise the old numbers
describe). With a bf16 weight it is 1 kernel, 0.0455 ms — a ~9× cheaper path
MiniMind never takes. So the "upper bound" was measured against the eager
fallback, not against a fused kernel; a kernel that handles the mixed dtype
directly removes more than that bound assumed.

Attribution at the `doc` condition (profiler buckets, per micro-step):

| bucket | eager ms | patched ms | removed | kernels removed |
|---|---:|---:|---:|---:|
| elementwise | 49.11 | 18.58 | **−30.53** | −528 |
| memcpy/copy | 18.94 | 9.33 | **−9.62** | −161 |
| reduce | 5.14 | 0.56 | **−4.59** | −99 |
| matmul | 58.62 | 58.64 | −0.02 | 0 |
| optimizer | 14.48 | 14.48 | 0 | 0 |
| attention/softmax | 0.93 | 0.93 | 0 | 0 |
| **total** | **148.56** | **110.11** | **−38.46** | **−689** |

Matmul and the optimizer are untouched, as intended — the whole gain is
launches and memory round-trips around the norm. Our own norm kernels replace
33×1 launch (~7 ms) and the fused kernel costs 0.043 ms per 5440×768 call, so
the kernel itself is not where the remaining time went; there is no Python-side
conversion left to blame either (the output dtype is written by the kernel).

## Correctness (see `verify.py` output)

* 33/33 instances reached by the class patch.
* Per-module forward on the tensors each instance actually saw:
  **32 bf16 inputs: max 1 ulp, ≥99.9958% bit-identical**; the first block's norm
  receives **fp32** (autocast leaves the embedding output fp32, so `.type_as`
  is a no-op there) — 2.4e-7 max relative error, and measured against an fp64
  oracle ours is no further off than eager.
* **Backward vs an fp64 oracle**: `dx` is 7–25× *closer to the truth* than
  eager's at every module (bf16: 3.16e-2 → 1.66e-3 RMS relative; fp32:
  3.90e-6 → 1.67e-6). The kernel keeps `rstd` and `dot` in fp32 and rounds
  once; eager rounds intermediates. `dw` is a near-tie at the fp64 noise
  floor (3.2e-5 vs 1.8e-5 bf16).
* 100 fixed-weight steps: max per-step loss difference 2e-4, gradient vector
  L2 relative 9.9e-3 (eager-vs-eager rerun noise floor is 3.7e-3), cosine
  0.999951 (floor 0.999993).
* 100 real training steps (AdamW each step), batch 2: final loss differs by
  0.3–0.8% and the per-step relative difference moves from 1.2e-4 to ≤5.6e-3 —
  the drift an AdamW trajectory accumulates from a 1-ulp `dx`. Both arms are
  identical for the first ~10 steps. (`verify.py --steps 100` prints it.)
* A/B loss columns: both arms see identical weights and batches, so loss@1
  agrees to 4 decimals (8.9018 vs 8.9020) — the timing difference is not a
  data or weight difference.
* `apply([])` restores the eager function object; toggling twice leaves the
  output bit-identical, and MiniMind's `git status` stays clean.

## Known limits

* **Batch 16 vs 32.** Both fit (32×8 peaks at 5.97 GiB); the doc's "batch 32
  OOMs" note is stale — it was measured while the card was busy. `--batch-size`
  overrides the preset.
* **`verify.py` runs two arms in one process**, so its training comparison uses
  batch 2 (2 arms × backward graph at batch 3 OOM on 8 GB). The A/B benchmark
  keeps the real batch; this check only has to compare two runs.
* **Losses on their own are not a speed claim.** The A/B loss columns keep
  weights fixed between steps, so both arms see identical weights and batches.
* **Triton is ~1% faster than CUDA at this size**; the delta is inside the
  measurement noise of the two arms' CVs, so treat them as tied and prefer CUDA
  if you care about avoiding a Triton compile in a fresh process.
