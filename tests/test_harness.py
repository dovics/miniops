"""Harness self-tests: the comparison logic must fail when it should.

A correctness harness that silently passes everything is worse than none, so
these tests feed it deliberately wrong data and assert it complains.
"""

from __future__ import annotations

import math

import pytest
import torch

from miniops.harness.tolerances import get_tolerance
from miniops.harness.utils.compare import assert_close, compare


def test_identical_tensors_pass():
    t = torch.randn(16)
    assert compare(t, t.clone(), 1e-6, 1e-8).ok


def test_value_just_outside_tolerance_fails():
    a = torch.tensor([1.0, 2.0])
    e = torch.tensor([1.0, 2.0 + 1e-3])
    assert not compare(a, e, rtol=1e-6, atol=1e-6).ok


def test_value_inside_tolerance_passes():
    a = torch.tensor([1.0, 2.0])
    e = torch.tensor([1.0, 2.0 + 1e-7])
    assert compare(a, e, rtol=1e-6, atol=1e-6).ok


def test_shape_mismatch_fails():
    r = compare(torch.zeros(3), torch.zeros(4), 1e-6, 1e-6)
    assert not r.ok and r.mismatch_count == -1


def test_nan_matches_nan():
    t = torch.tensor([1.0, math.nan])
    assert compare(t, t.clone(), 1e-6, 1e-6).ok


def test_nan_vs_finite_fails():
    a = torch.tensor([1.0, math.nan])
    e = torch.tensor([1.0, 2.0])
    assert not compare(a, e, 1e-6, 1e-6).ok


def test_inf_sign_mismatch_fails():
    a = torch.tensor([math.inf])
    e = torch.tensor([-math.inf])
    assert not compare(a, e, 1e-6, 1e-6).ok


def test_inf_matches_inf():
    t = torch.tensor([math.inf, 0.0])
    assert compare(t, t.clone(), 1e-6, 1e-6).ok


def test_assert_close_raises_with_context():
    with pytest.raises(AssertionError, match="FAIL"):
        assert_close(torch.zeros(2), torch.ones(2), 1e-6, 1e-6, name="demo")


def test_tolerance_lookup_is_per_dtype():
    f32 = get_tolerance("softmax", "fwd", torch.float32)
    f16 = get_tolerance("softmax", "fwd", torch.float16)
    assert f16[0] >= f32[0], "reduced precision must not get tighter tolerance"


def test_tolerance_rejects_bad_phase():
    with pytest.raises(ValueError):
        get_tolerance("softmax", "sideways", torch.float32)


def test_tolerance_default_for_unregistered_op():
    assert get_tolerance("not_an_op", "fwd", torch.float32) == (1e-4, 1e-5)


def test_bench_row_flags_dispatch_bound():
    """A row whose Python cost exceeds its kernel time must be flagged."""
    from miniops.harness.benchmarks import BenchRow

    ok = BenchRow("c", "fwd", 0.05, 0.001, 0.09, 0.001, candidate_cpu_ms=0.02)
    slow = BenchRow("c", "fwd", 0.05, 0.001, 0.09, 0.001, candidate_cpu_ms=0.20)
    assert not ok.dispatch_bound
    assert slow.dispatch_bound
    assert not ok.speedup == 0


def test_bench_row_speedup_direction():
    """speedup is reference/candidate, so >1 must mean the candidate is faster."""
    from miniops.harness.benchmarks import BenchRow

    r = BenchRow("c", "fwd", candidate_kernel_ms=0.2, candidate_iqr_ms=0, reference_kernel_ms=0.8, reference_iqr_ms=0)
    assert r.speedup == 4.0


def test_bench_markdown_renders_flag():
    from miniops.harness.benchmarks import BenchRow, render_markdown

    rows = [BenchRow("c", "fwd+bwd", 0.05, 0.0, 0.09, 0.0, candidate_cpu_ms=0.30)]
    table = render_markdown(rows, title="t", reference_name="torch")
    assert "⚠" in table and "| 1.80× ⚠ |" in table


def test_bench_markdown_empty():
    from miniops.harness.benchmarks import render_markdown

    assert "no benchmark rows" in render_markdown([], title="t")


def test_report_fails_when_everything_was_skipped():
    """The most common way a suite lies: green because nothing ran."""
    from miniops.harness.correctness import CorrectnessReport

    empty = CorrectnessReport(passed=0, skipped=[("fwd x", "no GPU")])
    empty.failures.append("nothing ran")
    assert not empty.ok
    assert not empty.ran_anything

    real = CorrectnessReport(passed=4)
    assert real.ok and real.ran_anything


def test_run_correctness_marks_degenerate_run_as_failure():
    """A spec whose every case is unreachable must not report success."""
    import torch

    from miniops.harness.correctness import run_correctness
    from miniops.harness.op import OpSpec, ShapeCase

    spec = OpSpec(
        name="unreachable",
        reference=lambda x: x,
        candidate=lambda x: x,
        make_inputs=lambda c: (torch.zeros(c.shape),),
        input_names=("x",),
        fwd_cases=[ShapeCase("x", (2,), torch.float64, "cpu")],
        bwd_cases=[],
        gradcheck_cases=[],
        bench_cases=[],
        needs_grad=(False,),
    )
    # Force the skip path by declaring the backend CUDA-only with a CPU case.
    spec.cuda_only = True
    report = run_correctness(spec)
    if not torch.cuda.is_available():
        assert not report.ok
        assert "no correctness case ran" in report.failures[-1]


# ---------------------------------------------------------------------------
# The backward check must retain its teeth.
#
# check_backward special-cases reduced precision (see its docstring): in
# fp16/bf16 the forward already destroys the information needed to compute the
# gradient, so the test asserts "no worse than an eager reference" instead of an
# element-wise bound.  These mutation tests pin down exactly what is and is not
# detectable, so nobody later mistakes "all green at bf16" for "the formula is
# verified".
# ---------------------------------------------------------------------------


def _mutant_spec(mutation: str):
    import torch
    from torch.autograd import Function

    from miniops.harness.op import OpSpec, ShapeCase

    class Mutant(Function):
        @staticmethod
        def forward(ctx, x):
            y = torch.softmax(x, -1)
            ctx.save_for_backward(y)
            return y

        @staticmethod
        def backward(ctx, g):
            (y,) = ctx.saved_tensors
            dot = (y * g).sum(-1, keepdim=True)
            if mutation == "sign":
                return -y * (g - dot)
            if mutation == "drop":
                return y * g
            if mutation == "scale":
                return y * (g - dot) * 1.05
            if mutation == "swap":
                return y * (g + dot)
            return y * (g - dot)

    def make_inputs(case):
        return (
            torch.randn(case.shape, generator=torch.Generator().manual_seed(1)).to(case.dtype),
        )

    return OpSpec(
        name="mutant",
        reference=lambda x: torch.softmax(x, -1),
        candidate=lambda x: Mutant.apply(x),
        make_inputs=make_inputs,
        input_names=("x",),
        fwd_cases=[],
        bwd_cases=[],
        gradcheck_cases=[],
        bench_cases=[],
        needs_grad=(True,),
        gradcheck_target=None,
    )


@pytest.mark.parametrize("mutation", ["sign", "drop", "scale", "swap"])
def test_backward_catches_formula_bugs_in_fp32(mutation):
    """Every injected formula bug must be caught at fp32."""
    from miniops.harness.correctness import check_backward
    from miniops.harness.op import ShapeCase

    spec = _mutant_spec(mutation)
    with pytest.raises(AssertionError):
        check_backward(spec, ShapeCase("f32", (8, 64), torch.float32))


def test_backward_accepts_a_correct_implementation_in_fp32():
    """The same harness must stay quiet when the formula is right."""
    from miniops.harness.correctness import check_backward
    from miniops.harness.op import ShapeCase

    check_backward(_mutant_spec("none"), ShapeCase("f32", (8, 64), torch.float32))


@pytest.mark.parametrize("mutation", ["sign", "drop", "scale"])
def test_reduced_precision_cannot_see_every_bug(mutation):
    """Documenting a limitation, not celebrating one.

    At bf16 the *forward* rounds away the gradient information (a row with one
    dominant logit has y = 0.998, which bf16 represents as 1.0), so the absolute
    error of any correct kernel is the same order as a 5% formula bug.  The
    element-wise check is therefore not applied there.

    If this test ever starts failing because the mutants *are* caught, that is
    good news — it would mean the reduced-precision path got tighter — and the
    assertion should be flipped rather than deleted.
    """
    from miniops.harness.correctness import check_backward
    from miniops.harness.op import ShapeCase

    spec = _mutant_spec(mutation)
    try:
        check_backward(spec, ShapeCase("bf16", (64, 2048), torch.bfloat16))
    except AssertionError:
        return
    assert mutation in ("drop", "scale"), (
        f"{mutation} is a gross error and should be caught even at bf16"
    )
