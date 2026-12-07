"""The operator contract the harness runs against.

An operator's spec module declares one ``OpSpec``; tests and benchmarks both
consume it and the harness knows nothing about the operator itself.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Sequence

import torch

Tensor = torch.Tensor


@dataclasses.dataclass
class ShapeCase:
    """One shape/dtype/device point of the correctness or benchmark matrix."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype = torch.float32
    device: str = "cpu"

    @property
    def label(self) -> str:
        """``shape/dtype/device`` — what a benchmark table shows."""
        dtype = str(self.dtype).replace("torch.", "")
        return f"{self.shape}/{dtype}/{self.device}"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.name}{self.label}"


@dataclasses.dataclass
class OpSpec:
    """Everything the harness needs to validate and benchmark one operator.

    ``reference`` is the ground truth (forward only for the forward check, with
    autograd for the backward check).  ``candidate`` is the thing under test and
    must take the same positional arguments and return the same structure.

    ``make_inputs(case)`` builds a *reproducible* argument tuple: same shapes,
    same values on every call, so the candidate and the reference see identical
    inputs.  Non-tensor args (a ``dim`` int, an ``eps`` float) are allowed and
    passed through untouched.

    ``needs_grad`` defaults to "every floating-point tensor input"; set it
    explicitly for ops that take index tensors.

    ``gradcheck_target`` picks what finite differences validate:
    ``"reference"`` (default — validates the derivation, works everywhere),
    ``"candidate"`` (validates the kernel itself where it supports fp64), or
    ``None`` to skip.
    """

    name: str
    reference: Callable[..., Any]
    candidate: Callable[..., Any]
    make_inputs: Callable[[ShapeCase], Sequence[Any]]
    input_names: tuple[str, ...]
    fwd_cases: list[ShapeCase]
    bwd_cases: list[ShapeCase]
    gradcheck_cases: list[ShapeCase]
    bench_cases: list[ShapeCase]
    bench_reference: Callable[..., Any] | None = None
    bench_reference_name: str = "PyTorch eager"
    # Inputs for benchmarking, if they should differ from the correctness
    # inputs.  They often should: correctness wants values that stress the
    # kernel (huge logits, near-ties), while a benchmark wants the distribution
    # a real model produces.  Feeding a kernel-testing input to a benchmark can
    # measure a data-dependent code path instead of the operator.
    bench_make_inputs: Callable[[ShapeCase], Sequence[Any]] | None = None
    needs_grad: tuple[bool, ...] = ()
    gradcheck_target: str | None = "reference"
    # False for scatter/atomic kernels: tolerances get widened and gradcheck
    # becomes meaningless, so the harness says so instead of quietly passing.
    deterministic: bool = True
    # True for kernels that only exist for CUDA: every case is forced onto the
    # GPU and skipped entirely on a machine without one.
    cuda_only: bool = False
    # Elementwise ops get no separate backward benchmark row by default.
    bench_backward: bool = True

    def __post_init__(self) -> None:
        if self.bench_reference is None:
            self.bench_reference = self.reference
        if self.bench_make_inputs is None:
            self.bench_make_inputs = self.make_inputs
        if not self.needs_grad:
            sample = self.make_inputs(self.fwd_cases[0])
            self.needs_grad = tuple(
                t.is_floating_point() for t in sample if isinstance(t, torch.Tensor)
            )[: len(sample)]


def move_args(args: Sequence[Any], device: str) -> tuple[Any, ...]:
    """Move tensor args to ``device``; leave scalars and ints alone."""
    return tuple(
        t.detach().to(device) if isinstance(t, torch.Tensor) else t for t in args
    )


def tensor_args(args: Sequence[Any]) -> list[Tensor]:
    return [t for t in args if isinstance(t, torch.Tensor)]
