"""Shared pytest driver for an operator spec.

A new operator gets its own ``conftest``-free test module by writing:

    from miniops.specs.myreopspec import spec
    from tests.op_driver import bind

    globals().update(bind(spec()))

and nothing else — the shape/dtype matrix and the phase coverage all come from
the spec, so tests and benchmarks can never drift apart.
"""

from __future__ import annotations

from typing import Callable

import pytest
import torch

from miniops.harness.correctness import (
    case_skip_reason,
    check_backward,
    check_forward,
    check_gradcheck,
)
from miniops.harness.op import OpSpec, ShapeCase


def _devices(spec: OpSpec) -> tuple[str, ...]:
    if spec.cuda_only:
        return ("cuda",)
    return ("cpu", "cuda")


def _params(spec: OpSpec, cases: list[ShapeCase], *, needs_grad: bool = False):
    """Expand each case over the devices the backend supports.

    Only *deterministic* skips are applied here — a missing device, or a dtype
    the Triton interpreter cannot emulate — because those are known at
    collection time and stable.  Whether the GPU has enough free memory is not:
    it depends on what ran earlier in the session and on any other process
    sharing the card, so it is re-checked inside each test body.
    """
    out = []
    for case in cases:
        for device in _devices(spec):
            c = ShapeCase(case.name, case.shape, case.dtype, device)
            out.append(pytest.param(c, id=str(c)))
    return out


def _gate(spec: OpSpec, case: ShapeCase, *, needs_grad: bool) -> None:
    """Run-time skip: the state of a shared GPU can change between tests."""
    reason = case_skip_reason(case, spec, needs_grad=needs_grad, runtime=True)
    if reason is not None:
        pytest.skip(reason)


def bind(spec: OpSpec) -> dict[str, Callable]:
    """Build the three test functions for one operator spec."""
    name = spec.name

    @pytest.mark.parametrize("case", _params(spec, spec.fwd_cases))
    def test_forward(case: ShapeCase) -> None:
        _gate(spec, case, needs_grad=False)
        check_forward(spec, case)

    @pytest.mark.parametrize("case", _params(spec, spec.bwd_cases, needs_grad=True))
    def test_backward(case: ShapeCase) -> None:
        _gate(spec, case, needs_grad=True)
        check_backward(spec, case)

    @pytest.mark.parametrize("case", _params(spec, spec.gradcheck_cases, needs_grad=True))
    def test_gradcheck(case: ShapeCase) -> None:
        _gate(spec, case, needs_grad=True)
        check_gradcheck(spec, case)

    test_forward.__name__ = f"test_{name}_forward"
    test_backward.__name__ = f"test_{name}_backward"
    test_gradcheck.__name__ = f"test_{name}_gradcheck"
    return {
        test_forward.__name__: test_forward,
        test_backward.__name__: test_backward,
        test_gradcheck.__name__: test_gradcheck,
    }
