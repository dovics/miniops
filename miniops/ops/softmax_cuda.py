"""Public ``softmax_cuda`` op over the hand-written CUDA kernels.

Same contract as ``miniops.softmax``: ``torch.autograd.Function`` with the
``torch.softmax`` signature.  The only difference is the backend — this one
requires a CUDA device, since the kernels are hand-written CUDA.

Kept as a separate op rather than a dispatch branch inside one op so the two
implementations can be benchmarked against each other directly, which is the
point of having both.
"""

from __future__ import annotations

import torch

from .softmax import _from_2d, _to_2d

__all__ = ["softmax_cuda"]

_cuda_ext = None


def _ext():
    global _cuda_ext
    if _cuda_ext is None:
        from miniops.cuda_ext import load_cuda_ext

        _cuda_ext = load_cuda_ext()
    return _cuda_ext


class SoftmaxCuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int) -> torch.Tensor:
        if not x.is_cuda:
            raise RuntimeError("softmax_cuda needs a CUDA tensor")
        if not 0 <= dim < x.ndim:
            raise IndexError(f"dim {dim} out of range for {x.ndim}-D tensor")
        ext = _ext()
        y2d = ext.softmax_forward(_to_2d(x, dim).contiguous())
        ctx.save_for_backward(x)
        ctx.dim = dim
        return _from_2d(y2d, x.shape, dim)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        (x,) = ctx.saved_tensors
        dim = ctx.dim
        ext = _ext()
        dx2d = ext.softmax_backward(_to_2d(dy, dim).contiguous(), _to_2d(x, dim).contiguous())
        return _from_2d(dx2d, x.shape, dim), None


def softmax_cuda(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """CUDA softmax; drop-in for ``torch.softmax`` on CUDA tensors."""
    if dim < 0:
        dim += x.ndim
    return SoftmaxCuda.apply(x, dim)
