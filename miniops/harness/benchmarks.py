"""Benchmark runner.

Two measurements per shape case:

``fwd``
    The forward alone, under ``torch.no_grad()``.
``fwd+bwd``
    Forward plus one ``torch.autograd.grad`` call.  Leaf tensors and the output
    seed are built once outside the timed region, so the number is kernels plus
    autograd plumbing rather than allocator or RNG work.

Each row reports two things, because either can be the binding constraint:

``kernel_ms``
    Device time, summed from the profiler's CUDA activity stream.
``cpu_ms``
    Wall time per iteration without synchronising — how fast Python can enqueue.

### Why not wall clock or ``cuda.Event``

Both were tried and both produced numbers that looked plausible and were wrong.

* ``torch.utils.benchmark.Timer.blocked_autorange`` gave a bimodal set of five
  samples spanning 0.38–1.00 ms for a kernel that takes 0.21 ms.  This card
  idles at 210 MHz and picks 1740 or 1965 MHz per burst (~13% swing), so its
  samples were a mix of clock states.
* A ``cuda.Event`` pair around a batch still measures the *gaps*: at small
  shapes Python takes 0.5–1.0 ms per iteration to enqueue against 0.21 ms of
  kernel work, so the GPU is idle most of the batch and the "GPU time" is
  really dispatch time.

Summing per-kernel device durations from the profiler isolates what the kernel
is responsible for.  The profiler adds per-launch overhead to wall time but does
not inflate the recorded device durations, so backend ratios stay fair.

### Two traps in the profiler path, both hit during development

* ``FunctionEventAvg.self_device_time_total`` is **already summed** over all
  calls; multiply by ``count`` again and every number is off by the iteration
  count.  ``_kernel_ms`` guards against that with an implausibility floor.
* Attaching the profiler installs per-launch hooks that persist for the rest of
  the process, roughly doubling later CPU timings.  CPU cost is therefore
  measured *before* any profiling run.

The moral, recorded here because it cost an afternoon: a benchmark is an
instrument, and an unvalidated instrument reads plausible nonsense.
"""

from __future__ import annotations

import dataclasses
import statistics
from typing import Callable

import torch

from .op import OpSpec, move_args

# Kernel time is read from the CUDA activity stream (see `_kernel_ms`), so these
# only control how many iterations are traced — enough to average out launch
# jitter without making the profiler itself the bottleneck.
ITERATIONS = 200
REPEATS = 7


@dataclasses.dataclass
class BenchRow:
    case: str
    phase: str
    candidate_kernel_ms: float
    candidate_iqr_ms: float
    reference_kernel_ms: float
    reference_iqr_ms: float
    candidate_cpu_ms: float = float("nan")
    reference_cpu_ms: float = float("nan")
    backend: str = ""

    @property
    def speedup(self) -> float:
        """reference / candidate kernel time; > 1 means the kernel is faster."""
        if self.candidate_kernel_ms <= 0:
            return float("inf")
        return self.reference_kernel_ms / self.candidate_kernel_ms

    @property
    def dispatch_bound(self) -> bool:
        """True when Python enqueue costs more than the kernels take.

        The kernels are still measured correctly in that case, but a real
        training step would be stalled on the front end, so the row is flagged
        rather than presented as an unqualified win.
        """
        if not (self.candidate_cpu_ms > 0):
            return False
        return self.candidate_cpu_ms > self.candidate_kernel_ms


def _kernel_ms(fn: Callable, iterations: int) -> float:
    """Sum of GPU kernel time per iteration, from the CUDA activity stream.

    This is deliberately *not* `cuda.Event` timing.  An event pair around a batch
    also measures the gaps where the GPU waits for Python to enqueue the next
    launch; at 4096x1024 the Triton wrapper takes ~300 us of CPU per
    `autograd.Function` call against a ~84 us kernel, so event timing reports
    ~1 ms for work that takes 0.10 ms on the device.  Summing the profiler's
    per-kernel device times isolates the number the kernel is responsible for.

    The profiler adds per-launch overhead, but that inflates wall time, not the
    recorded device durations, so the ratio between backends stays fair.
    """
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iterations):
            fn()
        torch.cuda.synchronize()

    events = [e for e in prof.key_averages() if e.self_device_time_total]
    if not events:
        raise RuntimeError(
            "profiler recorded no CUDA kernels — the benchmarked op never ran on "
            "the GPU, so there is nothing to measure"
        )
    # ``self_device_time_total`` is already summed over all calls of that kernel
    # (verified against a known shape: 200 launches of an 84 us kernel report
    # 16.8 ms).  Multiplying by ``e.count`` again is a 200x overcount, which is
    # exactly the bug this comment exists to prevent.
    total = sum(e.self_device_time_total for e in events)
    per_iter = total / iterations / 1e3

    # Sanity floor: no kernel batch can beat a single launch's launch latency.
    # A number below ~1 us means the divisor is wrong, not that the GPU is fast.
    if per_iter < 1e-3:
        raise RuntimeError(f"implausible kernel time {per_iter:.6g} ms/iter")
    return per_iter


def _cpu_ms(fn: Callable, iterations: int) -> float:
    """Wall time per iteration without synchronising: the enqueue cost."""
    import time

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iterations):
        fn()
    elapsed = time.perf_counter() - t0
    torch.cuda.synchronize()
    return elapsed * 1e3 / iterations


def _measure_pair(
    candidate: Callable, reference: Callable | None, *, on_gpu: bool
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Measure candidate and reference in *paired rounds*, same call.

    Rounds alternate rather than measuring one fully and then the other: this
    card idles at 210 MHz and picks its boost level per burst (1740 or
    1965 MHz, a ~13% swing in kernel time), so a sequential A-then-B run can
    land entirely at different clocks and report a speedup that is pure clock
    drift.  Alternating spreads any clock state across both.

    Returns ``((cand_median, cand_iqr, cand_cpu), (ref_median, ref_iqr, ref_cpu))``.
    """
    fns = [f for f in (candidate, reference) if f is not None]

    # Warm-up: clocks, allocator, JIT, autograd cache.
    for fn in fns:
        for _ in range(30):
            fn()

    # CPU enqueue cost is measured FIRST, before any profiler run.  Attaching
    # the CUDA profiler leaves per-launch hooks installed for the rest of the
    # process, which inflates later CPU timings (measured: 0.34 -> 0.69 ms per
    # iteration after a profiling pass).  Kernel time is unaffected by this
    # ordering — the profiler reports device durations either way.
    cpu_samples: dict[int, list[float]] = {i: [] for i in range(len(fns))}
    if on_gpu:
        # Enqueue cost climbs for the first few hundred iterations (allocator
        # pools filling, autograd caches warming) before settling; sampling from
        # a cold process would understate it by 2-3x.  Two warm-up passes, then
        # take the median of five.
        for _ in range(2):
            for fn in fns:
                _cpu_ms(fn, ITERATIONS)
        for _ in range(5):
            for i, fn in enumerate(fns):
                cpu_samples[i].append(_cpu_ms(fn, ITERATIONS))

    samples: dict[int, list[float]] = {i: [] for i in range(len(fns))}
    for _ in range(REPEATS):
        for i, fn in enumerate(fns):
            if on_gpu:
                samples[i].append(_kernel_ms(fn, ITERATIONS))
            else:
                import time

                t0 = time.perf_counter()
                for _ in range(ITERATIONS):
                    fn()
                samples[i].append((time.perf_counter() - t0) * 1e3 / ITERATIONS)

    def summarise(i: int) -> tuple[float, float, float]:
        vals = samples[i]
        q = statistics.quantiles(vals, n=4)
        median = statistics.median(vals)
        cpu = statistics.median(cpu_samples[i]) if cpu_samples[i] else median
        return median, q[2] - q[0], cpu

    cand = summarise(0)
    ref = summarise(1) if reference is not None else (float("nan"),) * 3
    return cand, ref


def _forward_fn(fn, args):
    def run():
        with torch.no_grad():
            fn(*args)

    return run


def _forward_backward_fn(fn, args, seed):
    # Leaf tensors are built ONCE, outside the timed region.  Re-creating them
    # per iteration (`x.detach().requires_grad_(True)`) costs ~0.3 ms of
    # allocator + autograd bookkeeping at these sizes — more than the kernels —
    # and it is not what a training step does anyway: a step calls backward on
    # tensors that are already leaves.  `torch.autograd.grad` does not
    # accumulate, so reuse is safe.
    leaf_args = tuple(
        a.detach().requires_grad_(True) if isinstance(a, torch.Tensor) else a
        for a in args
    )
    inputs = [a for a in leaf_args if isinstance(a, torch.Tensor)]

    def run():
        out = fn(*leaf_args)
        if isinstance(out, tuple):
            out = out[0]
        torch.autograd.grad(out, inputs, seed)

    return run


def run_benchmarks(
    spec: OpSpec,
    *,
    include_backward: bool = True,
    include_reference: bool = True,
    verbose: bool = False,
) -> list[BenchRow]:
    rows: list[BenchRow] = []
    ref = spec.bench_reference or spec.reference
    for case in spec.bench_cases:
        if case.device.startswith("cuda") and not torch.cuda.is_available():
            continue
        on_gpu = case.device.startswith("cuda") and torch.cuda.is_available()
        args = move_args(spec.bench_make_inputs(case), case.device)
        variants: list[tuple[str, Callable, Callable | None]] = [
            ("fwd", _forward_fn(spec.candidate, args), _forward_fn(ref, args) if include_reference else None)
        ]
        if include_backward and spec.bench_backward:
            with torch.no_grad():
                out = spec.candidate(*args)
            out = out[0] if isinstance(out, tuple) else out
            seed = torch.randn_like(out)
            variants.append(
                (
                    "fwd+bwd",
                    _forward_backward_fn(spec.candidate, args, seed),
                    _forward_backward_fn(ref, args, seed) if include_reference else None,
                )
            )
        for phase, c_fn, r_fn in variants:
            (c_med, c_iqr, c_cpu), (r_med, r_iqr, r_cpu) = _measure_pair(
                c_fn, r_fn, on_gpu=on_gpu
            )
            rows.append(
                BenchRow(
                    case.label,
                    phase,
                    c_med,
                    c_iqr,
                    r_med,
                    r_iqr,
                    candidate_cpu_ms=c_cpu,
                    reference_cpu_ms=r_cpu,
                    backend=spec.name,
                )
            )
            if verbose:
                ref_part = f" vs {r_med:.4f} ms ({r_med / c_med:.2f}x)" if r_fn else ""
                bound = " [dispatch-bound]" if rows[-1].dispatch_bound else ""
                print(
                    f"  {case.label} {phase}: {c_med:.4f} ms{ref_part} "
                    f"(cpu {c_cpu:.4f} ms){bound}"
                )
    return rows


def render_report(
    rows: list[BenchRow],
    *,
    title: str,
    device: str = "",
    reference_name: str = "PyTorch eager",
    show_backend: bool = False,
) -> str:
    """Full report: kernel table, the caveat when one applies, then CPU cost."""
    report = render_markdown(
        rows,
        title=title,
        device=device,
        reference_name=reference_name,
        show_backend=show_backend,
    )
    flagged = [r for r in rows if r.dispatch_bound]
    if flagged:
        report += (
            "\n**Dispatch-bound rows:** "
            + ", ".join(f"`{r.case}` {r.backend} {r.phase}" for r in flagged)
            + ". Here Python costs more per iteration than the kernels do, so a "
            "training step at that shape would be limited by the front end. "
            "The kernel speedup is still what the GPU does; it just is not the "
            "number that would show up in an end-to-end training loop.\n"
        )
    return report + render_cpu_table(rows, reference_name=reference_name)


def render_markdown(
    rows: list[BenchRow],
    *,
    title: str,
    device: str = "",
    reference_name: str = "PyTorch eager",
    show_backend: bool = False,
) -> str:
    if not rows:
        return f"### {title}\n\n_no benchmark rows (no matching device)_\n"
    backend_col = "| backend " if show_backend else ""
    backend_sep = "|---" if show_backend else ""
    header = (
        f"### {title}\n\n"
        + (f"Device: `{device}`\n\n" if device else "")
        + f"| case {backend_col}| phase | miniops (ms) | {reference_name} (ms) "
        "| speedup |\n"
        f"|---{backend_sep}|---|---:|---:|---:|\n"
    )
    lines = []
    for r in rows:
        note = " ⚠" if r.dispatch_bound else ""
        lines.append(
            f"| `{r.case}` "
            + (f"| {r.backend} " if show_backend else "")
            + f"| {r.phase} "
            f"| {r.candidate_kernel_ms:.4f} ± {r.candidate_iqr_ms:.4f} "
            f"| {r.reference_kernel_ms:.4f} ± {r.reference_iqr_ms:.4f} "
            f"| {r.speedup:.2f}×{note} |\n"
        )
    return (
        header
        + "".join(lines)
        + "\n> Kernel time per iteration from the CUDA activity stream, median ± "
        f"IQR over {REPEATS} traced batches of {ITERATIONS} after warm-up. "
        "`fwd+bwd` includes one `torch.autograd.grad` call. "
        "⚠ marks rows where Python enqueue cost exceeds kernel time: the "
        "speedup is real for the kernels, but a training step at that shape "
        "would be stalled on the front end. See the CPU table.\n"
    )


def render_cpu_table(rows: list[BenchRow], *, reference_name: str = "PyTorch eager") -> str:
    """CPU enqueue cost per iteration — the other half of the picture."""
    cpu_rows = [r for r in rows if r.candidate_cpu_ms == r.candidate_cpu_ms]
    if not cpu_rows:
        return ""
    header = (
        "\n#### CPU dispatch cost\n\n"
        "| case | backend | phase | miniops (ms) | "
        f"{reference_name} (ms) |\n|---|---|---|---:|---:|\n"
    )
    body = "".join(
        f"| `{r.case}` | {r.backend} | {r.phase} "
        f"| {r.candidate_cpu_ms:.4f} | {r.reference_cpu_ms:.4f} |\n"
        for r in cpu_rows
    )
    return (
        header
        + body
        + "\n> Wall time per iteration without synchronising after each call. "
        "This is how fast Python can enqueue; when it is the larger of the two "
        "tables, that row's GPU time is bounded by dispatch.\n"
    )


def describe_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    props = torch.cuda.get_device_properties(0)
    return (
        f"{props.name} ({props.total_memory // (1024**2)} MiB, "
        f"SM {props.major}.{props.minor})"
    )
