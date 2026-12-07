"""The reusable correctness suite.

A test module is then three lines:

    spec = myspec()
    test_forward = make_forward_test(spec)
    test_backward = make_backward_test(spec)
"""

from __future__ import annotations

import dataclasses

import torch

from .op import OpSpec, ShapeCase
from .runtime import gpu_memory_sufficient, reduced_precision_supported
from .tolerances import get_tolerance
from .utils.compare import assert_close, compare


def _clone_inputs(spec: OpSpec, args, case: ShapeCase) -> tuple:
    """Fresh clones of the differentiable args; non-tensors (dim, eps) pass through."""
    out = []
    for i, t in enumerate(args):
        if not isinstance(t, torch.Tensor):
            out.append(t)
            continue
        needs = spec.needs_grad[i] if i < len(spec.needs_grad) else True
        out.append(t.detach().clone().to(case.device).requires_grad_(needs))
    return tuple(out)


def check_forward(spec: OpSpec, case: ShapeCase) -> None:
    args = _clone_inputs(spec, spec.make_inputs(case), case)
    rtol, atol = get_tolerance(spec.name, "fwd", case.dtype)
    with torch.no_grad():
        actual = spec.candidate(*args)
        expected = spec.reference(*args)
    assert_close(
        actual,
        expected,
        rtol,
        atol,
        name=f"{spec.name} fwd {case}",
    )


def _grads(spec, fn, case: ShapeCase, seed, raw_args=None) -> tuple:
    """Run ``fn`` forward+backward and return the input gradients."""
    inputs = _clone_inputs(spec, raw_args if raw_args is not None else spec.make_inputs(case), case)
    out = fn(*inputs)
    if isinstance(out, tuple):
        out = out[0]
    (out * seed).sum().backward()
    return tuple(getattr(t, "grad", None) for t in inputs)


def check_backward(spec: OpSpec, case: ShapeCase) -> None:
    """Verify the candidate's gradient, at a rigour the dtype can actually support.

    The oracle is always the **fp64 truth**, never the eager reference — in
    reduced precision the reference is itself an approximation, and checking one
    approximation against another produces a test that flips with the random
    seed (measured: the same bf16 case passed 17 times in 30).

    How tight the comparison is depends on the dtype, and the reason is a real
    information limit rather than convenience:

    * **fp32 / fp64**: element-wise, ``|err| <= atol + rtol * row_max|dx|``.
      Tight enough that a 5% error or a dropped term is caught; the mutation
      tests in ``tests/test_harness.py`` assert exactly that.

    * **fp16 / bf16**: "no worse than the reference."  A softmax row dominated
      by one large logit has ``y = 0.9980649``, which bf16 cannot represent —
      it rounds to ``1.0``.  The information needed to compute ``dx`` is gone in
      the *forward pass*, before any kernel runs; the resulting error is
      ``~eps_bf16 * max|dy|`` regardless of how the backward is written.  No
      element-wise tolerance can separate a correct kernel from a slightly wrong
      one at that precision, because both sit inside the noise floor.  So the
      reduced-precision test asserts the only meaningful property — our
      backward is at least as accurate as a straightforward eager one — and
      formula bugs are left to the fp32/fp64 cases and to gradcheck, where
      they are detectable.

    A test that lies about what it can see is worse than a test that says what
    it cannot see.
    """
    seed = torch.randn(case.shape, generator=torch.Generator().manual_seed(0))
    seed = seed.to(case.device).to(case.dtype)

    reduced = case.dtype in (torch.float16, torch.bfloat16)

    # Build the input once and derive every variant from it.  `make_inputs`
    # costs ~1 s at 33M elements (a CPU `randn` plus a device copy), and
    # calling it three times per case — candidate, reference, fp64 truth —
    # tripled the suite's runtime for no new information.
    raw = spec.make_inputs(case)
    cand_grads = _grads(spec, spec.candidate, case, seed, raw)

    # The fp64 oracle is only needed when the candidate's own dtype cannot
    # vouch for it: reduced precision (where the comparison above is
    # reference-relative anyway, so the reference runs in its native dtype) or
    # a non-fp64 candidate that needs a trustworthy *value* to compare against.
    # Computing it for every case doubles the cost of the large shapes for
    # nothing — 33M elements of fp64 softmax is not free.
    truth_grads = _grads(
        spec, spec.reference, dataclasses.replace(case, dtype=torch.float64),
        seed.to(torch.float64), raw,
    )
    # The native-dtype reference is only needed to establish "we are no worse
    # than a plain eager implementation" for reduced precision.
    ref_grads = _grads(spec, spec.reference, case, seed, raw) if reduced else truth_grads

    rtol, atol = get_tolerance(spec.name, "bwd", case.dtype)
    if not spec.deterministic:
        rtol, atol = rtol * 10, atol * 10

    for name, cand, ref, truth in zip(
        spec.input_names, cand_grads, ref_grads, truth_grads
    ):
        if cand is None and truth is None:
            continue
        if cand is None or truth is None:
            raise AssertionError(
                f"{spec.name} bwd {case}: grad presence mismatch for {name}"
            )
        label = f"{spec.name} bwd {case} wrt {name}"
        if reduced:
            _assert_no_worse_than_reference(cand, ref, truth, label)
        else:
            _assert_grad_close(cand, truth, rtol, atol, label)


def _row_max(t: torch.Tensor) -> torch.Tensor:
    """Per-row magnitude; rows are all dims but the last, matching softmax-style ops."""
    if t.dim() <= 1:
        return t.abs().amax()
    return t.abs().amax(dim=tuple(range(t.dim() - 1)), keepdim=True)


def _assert_grad_close(
    cand: torch.Tensor, truth: torch.Tensor, rtol: float, atol: float, name: str
) -> None:
    """Element-wise check scaled by each row's peak gradient."""
    if cand.shape != truth.shape:
        raise AssertionError(f"{name}: shape {tuple(cand.shape)} vs {tuple(truth.shape)}")

    a = cand.detach().to(torch.float64)
    e = truth.detach().to(torch.float64)
    allowed = atol + rtol * _row_max(e).expand_as(e)

    both_nan = torch.isnan(a) & torch.isnan(e)
    comparable = torch.isfinite(a) & torch.isfinite(e)
    err = torch.where(comparable, (a - e).abs(), torch.zeros_like(a))
    bad = (~both_nan & ~comparable) | (comparable & (err > allowed))

    n_bad = int(bad.sum().item())
    # A fraction of a percent of elements may land just outside the bound
    # through pure fp32 rounding — on 33M elements, "2 outside" is 6e-8 of the
    # data and says nothing about the kernel.  Anything more is a pattern.
    max_bad = max(4, int(1e-5 * e.numel()))
    if n_bad > max_bad:
        worst = int(torch.argmax(err).item())
        idx = torch.unravel_index(torch.tensor(worst), e.shape) if e.dim() else ()
        raise AssertionError(
            f"{name}: {n_bad}/{e.numel()} elements outside atol={atol:g} + "
            f"rtol={rtol:g}*row_max (allowed {max_bad}). "
            f"Worst at {tuple(int(i) for i in idx)}: "
            f"got={float(a.flatten()[worst]):.6g} "
            f"want={float(e.flatten()[worst]):.6g}"
        )


def _assert_no_worse_than_reference(
    cand: torch.Tensor, ref: torch.Tensor, truth: torch.Tensor, name: str
) -> None:
    """Reduced precision: the candidate must be as accurate as an eager reference.

    ``1.25`` is slack for the fact that both are approximations of the same
    quantity; a candidate a third worse than a plain eager implementation is a
    real regression.

    The floor matters.  The eager reference accumulates in fp32 and rounds its
    intermediate ``y`` once, so on some shapes its error against the fp64 truth
    is 0.0 — and a bound of ``0.0 * 1.25`` would fail a candidate whose error is
    the unavoidable ``eps_dtype * max|dy|``.  The floor is one ulp of the
    gradient scale: below that, two implementations are the same number.
    """
    if cand.shape != truth.shape:
        raise AssertionError(f"{name}: shape {tuple(cand.shape)} vs {tuple(truth.shape)}")
    t = truth.detach().to(torch.float64)
    err_cand = (cand.detach().to(torch.float64) - t).abs().max().item()
    err_ref = (ref.detach().to(torch.float64) - t).abs().max().item()
    scale = t.abs().max().item()
    # The floor is a couple of ulp at the gradient scale.  The eager reference
    # sometimes reports exactly 0.0 error because it and the fp64 oracle share a
    # code path; that is arithmetically true and not a meaningful bar.
    floor = max(scale, 1.0) * torch.finfo(cand.dtype).eps * 2
    if err_cand > max(err_ref, floor) * 1.25:
        raise AssertionError(
            f"{name}: reduced precision, so element-wise comparison is not "
            f"meaningful (see check_backward). But the candidate is further from "
            f"the fp64 truth than an eager reference is: {err_cand:.3e} vs "
            f"{err_ref:.3e} (floor {floor:.3e})."
        )


def check_gradcheck(spec: OpSpec, case: ShapeCase) -> None:
    """Finite-difference check of one implementation's backward.

    Runs on the *reference* by default.  That is deliberate: fp64 gradcheck of
    a hand-written CUDA/Triton backward is both slow and often unsupported
    (Triton has no fp64 math), while validating the reference derivation once
    and then comparing the candidate's analytic gradient against the reference
    at several dtypes proves the same thing — the chain is
    numerical-diff == reference backward == candidate backward.
    """
    if not spec.deterministic or not spec.gradcheck_target:
        return
    target = (
        spec.candidate if spec.gradcheck_target == "candidate" else spec.reference
    )
    # Finite differences need fp64 arithmetic: the perturbation is ~1e-6 and
    # the difference quotient is computed by subtracting two nearby values, so
    # anything less than fp64 leaves too little mantissa.  The case's dtype is
    # the contract; a `make_inputs` that ignores it (returns fp32 because that
    # is what the operator normally runs on) must not silently downgrade the
    # check — that produces a Jacobian mismatch that looks like a backward bug
    # in the operator.
    grad_case = dataclasses.replace(case, dtype=torch.float64)
    args = _clone_inputs(spec, spec.make_inputs(grad_case), grad_case)

    def fn(*tensors):
        out = target(*tensors)
        return out[0] if isinstance(out, tuple) else out

    torch.autograd.gradcheck(
        fn,
        args,
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
        raise_exception=True,
    )


def case_runnable(case: ShapeCase, spec: OpSpec | None = None) -> bool:
    """Skip cases the current machine cannot validate *meaningfully*."""
    return case_skip_reason(case, spec) is None


def case_skip_reason(
    case: ShapeCase,
    spec: OpSpec | None = None,
    *,
    needs_grad: bool = False,
    runtime: bool = False,
) -> str | None:
    """Why this case cannot run here, or ``None`` if it can."""
    if case.device.startswith("cuda"):
        if not torch.cuda.is_available():
            return "needs a CUDA device"
        # 8 GB cards get shared; a case that cannot fit is not a kernel failure.
        numel = 1
        for s in case.shape:
            numel *= s
        ok, why = gpu_memory_sufficient(
            (numel, case.dtype.itemsize), with_backward=needs_grad, force=runtime
        )
        return None if ok else why
    if spec is not None and spec.cuda_only:
        return "backend is CUDA-only"
    if not reduced_precision_supported(case.dtype):
        return "Triton interpreter only emulates fp32 math"
    return None


@dataclasses.dataclass
class CorrectnessReport:
    passed: int = 0
    failures: list[str] = dataclasses.field(default_factory=list)
    skipped: list[tuple[str, str]] = dataclasses.field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def ran_anything(self) -> bool:
        return self.passed > 0

    def summary(self) -> str:
        return (
            f"{self.passed} passed, {len(self.failures)} failed, "
            f"{len(self.skipped)} skipped"
        )


def run_correctness(spec: OpSpec, verbose: bool = False) -> CorrectnessReport:
    """Run the full correctness matrix.

    Returns a report rather than a bare failure list: the caller must be able to
    tell "everything passed" from "everything was skipped", which is the most
    common way a test suite lies.  ``ok`` is false when nothing ran.
    """
    report = CorrectnessReport()
    phases = [
        ("fwd", spec.fwd_cases, check_forward, False),
        ("bwd", spec.bwd_cases, check_backward, True),
        ("gradcheck", spec.gradcheck_cases, check_gradcheck, True),
    ]
    for phase, cases, fn, needs_grad in phases:
        for case in cases:
            reason = case_skip_reason(case, spec, needs_grad=needs_grad, runtime=True)
            if reason is not None:
                report.skipped.append((f"{phase} {case}", reason))
                if verbose:
                    print(f"  skip {spec.name} {phase} {case}: {reason}")
                continue
            try:
                fn(spec, case)
                report.passed += 1
                if verbose:
                    print(f"  ok   {spec.name} {phase} {case}")
            except AssertionError as exc:  # noqa: PERF203 - report every case
                report.failures.append(f"{phase} {case}: {exc}")
    if not report.ran_anything:
        report.failures.append(
            f"{spec.name}: no correctness case ran at all — every one was skipped "
            f"({len(report.skipped)} skips). A green run with zero cases tested is "
            "not a pass."
        )
    return report
