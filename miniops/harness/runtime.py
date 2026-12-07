"""Execution-environment facts the harness branches on."""

from __future__ import annotations

import os

import torch

__all__ = [
    "cuda_available",
    "interpreter_mode",
    "reduced_precision_supported",
]


def cuda_available() -> bool:
    return torch.cuda.is_available()


def interpreter_mode() -> bool:
    """Triton is running through its CPU interpreter (``TRITON_INTERPRET=1``).

    The interpreter is an fp32 simulator: it ignores the kernel's fp16/bf16/fp64
    arithmetic and evaluates everything in fp32.  Checking a reduced-precision
    or fp64 case against a true-fp64 reference under it measures the
    interpreter's rounding, not the kernel — so those cases are GPU-only.
    """
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def reduced_precision_supported(dtype: torch.dtype) -> bool:
    """Whether this dtype can be validated in the current environment."""
    if interpreter_mode():
        return dtype == torch.float32
    return True


def gpu_memory_sufficient(
    *tensors_hint: tuple[int, int], with_backward: bool = False, force: bool = False
) -> tuple[bool, str]:
    """Whether the GPU has room for a case of this size.

    ``tensors_hint`` is a sequence of ``(numel, element_size)`` pairs for the
    large allocations a case needs (input, output, grad, reference, plus the
    fp64 scratch the comparator uses).

    The multipliers below were measured, not estimated — see the inline comment.
    A spurious skip is cheap (one line in the summary); a spurious OOM looks
    like a kernel bug, so the numbers err high.

    This exists because the target hardware is an 8 GB consumer card that may be
    shared — another training run holding 6.6 GB turns a correctness suite into
    a wall of CUDA OOMs that look like kernel bugs.  Skipping with a stated
    reason is honest; failing is misleading and a silent pass would be worse.
    """
    if not cuda_available():
        return True, ""
    if force:
        # A check that runs mid-suite must see the true current state, including
        # blocks the allocator released back to the driver.
        torch.cuda.empty_cache()
    free, _total = torch.cuda.mem_get_info()
    # Memory this process has cached but not in use is reclaimable by the
    # allocator without asking the driver, so count it as available.
    reclaimable = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    free += reclaimable
    raw = sum(numel * esize for numel, esize in tensors_hint)
    # Measured on an RTX 3070 by tracking max_memory_allocated around a real
    # check, expressed as a multiple of the raw input bytes:
    #
    #   forward          9x   (input, candidate out, reference out, fp64-of-input
    #                          inside the reference, comparison scratch, and the
    #                          allocator's ~2x rounding)
    #   forward+backward 12x  (both of the above plus input clones, gradients)
    #
    # These are a floor, not a guess: 9x was measured directly and the backward
    # adds the extra tensors on top.
    needed = int(raw * (12 if with_backward else 9))
    # Leave headroom so the allocator is not asked for the last few MB.
    headroom = 128 * 1024 * 1024
    if free < needed + headroom:
        return False, (
            f"needs ~{needed / 2**20:.0f} MiB + headroom, "
            f"{free / 2**20:.0f} MiB free on the GPU"
        )
    return True, ""
