"""Operator public API — every op is a ``torch.autograd.Function`` drop-in."""

from .softmax import softmax

__all__ = ["softmax"]
