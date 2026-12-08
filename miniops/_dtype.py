"""Dispatch and accumulation-dtype rules shared by every operator.

Both the eager references and the public wrappers need to answer the same two
questions — "is fp64 in, fp64 math?" and "does this tensor go to the Triton
kernel or the CPU fallback?" — and a third copy of either answer is how the
reference and the kernel drift apart without anyone noticing.
"""

import os

import torch

__all__ = ["accum_dtype", "interpreter_mode", "use_triton"]

_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def interpreter_mode() -> bool:
    """True when Triton is running through its CPU interpreter.

    Read once at import: Triton itself latches the flag at import time, so a
    later change would only make the two disagree.
    """
    return _INTERPRET


def use_triton(x: torch.Tensor) -> bool:
    """CUDA tensors and the interpreter run the kernel; plain CPU does not."""
    return x.is_cuda or _INTERPRET


def accum_dtype(x: torch.Tensor) -> torch.dtype:
    """fp64 in -> fp64 math; anything else accumulates in fp32.

    fp32 is what the eager references do for half and bf16 (``x.float()`` in
    MiniMind, and Triton's own reductions), so matching it here keeps the
    reference and the kernel comparable rather than testing one rounding
    against another.
    """
    return torch.float64 if x.dtype == torch.float64 else torch.float32
