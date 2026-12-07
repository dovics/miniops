"""Pure PyTorch eager reference implementations — the ground truth.

Each module here implements the forward *and* backward of one operator in the
most readable way possible.  Correctness over speed: these are what gradcheck
and the candidate kernels are measured against.
"""

from __future__ import annotations

__all__: list[str] = []
