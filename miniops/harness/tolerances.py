"""Numerical tolerance registry.

Every operator registers its tolerances here instead of sprinkling ad-hoc
``rtol`` / ``atol`` values through tests.  A regression then shows up as a real
numerical difference rather than as a "someone moved the threshold" mystery.

Keys are ``(op, phase, dtype)`` with ``phase`` in ``{"fwd", "bwd"}``.  A missing
entry falls back to a dtype-level default so a new operator can land before its
tuned values do.
"""

from __future__ import annotations

import torch

# (op, phase, dtype) -> (rtol, atol)
_OVERRIDES: dict[tuple[str, str, torch.dtype], tuple[float, float]] = {
    ("softmax", "fwd", torch.float64): (1e-12, 1e-12),
    ("softmax", "bwd", torch.float64): (1e-11, 1e-12),
    ("softmax", "fwd", torch.float32): (1e-5, 1e-6),
    ("softmax", "bwd", torch.float32): (5e-5, 1e-6),
    ("softmax", "fwd", torch.float16): (1e-2, 1e-3),
    ("softmax", "bwd", torch.float16): (2e-2, 2e-3),
    ("softmax", "fwd", torch.bfloat16): (2e-2, 2e-3),
    ("softmax", "bwd", torch.bfloat16): (4e-2, 4e-3),
    # CPU fp32 kernels frequently run in fp64 internally; keep those tighter.
    ("vec_add", "fwd", torch.float32): (1e-6, 1e-6),
    ("relu", "fwd", torch.float32): (0.0, 0.0),  # exact by definition
    ("relu", "bwd", torch.float32): (0.0, 1e-6),
    ("gelu", "fwd", torch.float32): (1e-5, 1e-6),
    ("gelu", "bwd", torch.float32): (5e-5, 1e-6),
    # RMSNorm.  Both backends reduce in fp32 (fp64 for fp64), so the error
    # against the fp64 oracle is one rounding of the row reduction — tighter
    # than the dtype default, and loose enough that a different reduction order
    # is not itself a failure.  The reduced-precision rows go through the
    # harness's "no worse than an eager reference" check rather than these.
    ("rmsnorm", "fwd", torch.float64): (1e-12, 1e-12),
    ("rmsnorm", "bwd", torch.float64): (1e-11, 1e-12),
    ("rmsnorm", "fwd", torch.float32): (1e-5, 1e-6),
    ("rmsnorm", "bwd", torch.float32): (5e-5, 1e-6),
    ("rmsnorm_cuda", "fwd", torch.float64): (1e-12, 1e-12),
    ("rmsnorm_cuda", "bwd", torch.float64): (1e-11, 1e-12),
    ("rmsnorm_cuda", "fwd", torch.float32): (1e-5, 1e-6),
    ("rmsnorm_cuda", "bwd", torch.float32): (5e-5, 1e-6),
}

# Fallback: fp32-ish tolerances, loosened for reduced precision types.
_DEFAULT: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-12, 1e-12),
    torch.float32: (1e-4, 1e-5),
    torch.float16: (2e-2, 2e-3),
    torch.bfloat16: (4e-2, 4e-3),
}


def get_tolerance(op: str, phase: str, dtype: torch.dtype) -> tuple[float, float]:
    """Return ``(rtol, atol)`` for one operator phase at one dtype."""
    if phase not in ("fwd", "bwd"):
        raise ValueError(f"phase must be 'fwd' or 'bwd', got {phase!r}")
    if dtype not in _DEFAULT:
        raise ValueError(f"no tolerance default registered for dtype {dtype}")
    return _OVERRIDES.get((op, phase, dtype), _DEFAULT[dtype])
