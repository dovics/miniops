# miniops

[中文版说明](README_zh.md)

Hand-written LLM operators in CUDA C++ and Triton. The goal is to learn what
transformers actually do by building their hot operators from scratch —
forward, backward, and a benchmark against PyTorch — rather than calling
`torch.nn.functional`.

Everything here is written from the mathematics and public documentation. No
upstream operator library (flash-attention, liger-kernel, cutlass examples) is
copied or vendored.

## Operators

| operator | backends | forward | backward | benchmark |
|---|---|---|---|---|
| softmax | CUDA, Triton | yes | yes | yes |
| rmsnorm | CUDA, Triton | yes | yes | yes |

Each operator is a `torch.autograd.Function` with the same signature as its
PyTorch counterpart, so a model can swap it in without other changes.

## Docs

- [softmax](docs/ops/softmax.md) — memory-bound reductions, online log-sum-exp, the dispatch-bound caveat
- [rmsnorm](docs/ops/rmsnorm.md) — the first operator written against a real training loop; one-ulp bf16 agreement with MiniMind's eager form
- [MiniMind integration plan](docs/integration.md) — measured breakdown of a real training step, and which operators are worth wiring in (Chinese: [integration_zh.md](docs/integration_zh.md))
- [MiniMind integration layer](integrations/minimind/README.md) — the patch / verify / A/B harness, and the measured end-to-end gain (Chinese: [README_zh.md](integrations/minimind/README_zh.md))

## Layout

```
miniops/
  harness/     correctness suite, tolerance registry, benchmark runner
  refs/        pure-PyTorch reference implementations (ground truth)
  ops/         public autograd.Function wrappers, one module per op
  triton_kernels/  Triton kernels
  specs/       per-op shape/dtype matrix shared by tests and benchmarks
csrc/          CUDA kernels (module.cu holds the single PYBIND11_MODULE block)
tests/         pytest suites (spec-driven)
benches/       benchmark entry points
tools/         Nsight Compute driver script
docs/ops/      per-operator write-ups (en + zh), generated benchmark tables
integrations/  external monkey-patch layers for models that use these operators
```

Every doc ships in both languages — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Setup

```bash
uv venv .venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install pytest numpy ninja
source .venv/bin/activate
```

`ninja` matters: the CUDA kernels build through `torch.utils.cpp_extension`,
which shells out to it. Without a GPU (or without `nvcc`) the CUDA tests skip
and everything else still runs.

## Run

```bash
pytest -q                      # full matrix on a GPU box
python benches/softmax.py      # correctness-adjacent perf table
python benches/rmsnorm.py      # ditto, against F.rms_norm
python benches/softmax.py --markdown --no-backward
tools/ncu_profile.sh softmax forward
```

On a machine with no GPU, `pytest` drives the Triton kernel through
`TRITON_INTERPRET=1` instead of skipping it. The interpreter only emulates fp32
arithmetic, so fp16/bf16/fp64 cases are skipped there by design — see
`miniops/harness/runtime.py`.

## How the harness works

Every operator declares an `OpSpec` (`miniops/harness/op.py`) containing its
reference implementation, its candidate implementation, and four matrices:
forward correctness, backward correctness, gradcheck, and benchmarking. Tests
and benchmarks read the *same* spec, so a shape added in one place is covered in
both and they cannot drift.

Four rules the harness enforces, each of which exists because skipping it
produces tests that pass without testing anything:

1. **Tolerances are registered, not invented per test.** `tolerances.py` holds
   `(op, phase, dtype) → (rtol, atol)`. A regression then shows up as a real
   numerical change rather than a moved threshold.
2. **The harness is itself tested.** `tests/test_harness.py` feeds the comparator
   NaN, inf, wrong shapes and sub-tolerance differences and asserts it reacts
   correctly to each.
3. **Gradcheck validates a derivation, not a convenience wrapper.** Finite
   differences run against the eager reference in fp64. The kernel is then
   compared against the same reference by the fwd/bwd matrix — that chain
   (numerical diff == reference backward == kernel backward) is what proves the
   kernel's gradient. Triton has no fp64 exp path, so gradchecking the kernel
   directly is not an option there; the CUDA kernel, which does support fp64,
   is gradchecked directly.
4. **Degenerate shapes are in the matrix.** A single-element tensor, a
   non-power-of-two row, a non-contiguous view, a 3-D input reduced over dim 0.
   These are what break naive kernels, so they are cases, not afterthoughts.

## Performance measurement

Kernel time comes from the CUDA activity stream, not wall clock: a CUDA event
pair around a batch also measures the gaps where the GPU waits for Python to
enqueue the next launch, which at small shapes is most of the time. Both `fwd`
and `fwd+bwd` are measured, and the CPU enqueue cost is reported alongside —
when Python is the larger of the two, the row is marked ⚠ rather than presented
as a clean win.

The first version of this used `torch.utils.benchmark.Timer.blocked_autorange`
and produced bimodal nonsense (0.38–1.00 ms for a 0.21 ms kernel) because of
clock ramping and because event timing included dispatch gaps. The reasoning and
the three fixes are written up in `miniops/harness/benchmarks.py` and in
`docs/ops/softmax.md` (Chinese: `docs/ops/softmax_zh.md`); the short version is
that a benchmark is an instrument, and an unvalidated instrument reads
plausible nonsense.

Numbers are only meaningful on the machine that produced them. The tables in
`docs/ops/` are regenerated, not copied.

## Nsight Compute

`tools/ncu_profile.sh` runs the kernel under `ncu` with the metrics that matter
for a memory-bound kernel (achieved DRAM throughput as a fraction of peak,
bytes read/written, register count, occupancy limiter).

On GeForce drivers `ncu` refuses performance counters out of the box with
`ERR_NVGPUCTRPERM`. The one-time fix is in the script header and in
`docs/ops/softmax.md` (Chinese: `docs/ops/softmax_zh.md`).
