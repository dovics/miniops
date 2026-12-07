"""Operator public API — every op is a ``torch.autograd.Function`` drop-in."""

from __future__ import annotations

from .softmax import softmax

__all__ = ["softmax"]
