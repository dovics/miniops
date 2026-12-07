"""Public ``softmax`` op: ``autograd.Function`` over the Triton kernel.

Signature matches ``torch.softmax`` so model code can swap it in untouched.

The common case — reducing the last dim of a contiguous tensor — needs no
reshaping at all and goes straight to the kernel, because every aten call on the
Python side costs microseconds of dispatch that dwarf the kernel launch itself.
Other layouts are handled generically by viewing the tensor as ``[M, N]`` with
the reduced dim trailing.

Dispatch:
* CUDA tensor, or ``TRITON_INTERPRET=1``  -> Triton kernel
* everything else (plain CPU)              -> pure-Python equivalent, so the
  suite still runs on a machine without a GPU
"""

from __future__ import annotations

import os

import torch

from miniops.triton_kernels.softmax import launch_backward, launch_forward

__all__ = ["softmax", "Softmax"]

_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or _INTERPRET


def _accum_dtype(x: torch.Tensor) -> torch.dtype:
    """fp64 in -> fp64 math; half precision -> fp32 accumulation."""
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _cpu_loop_softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Elementwise-equivalent path for hosts where Triton cannot run at all."""
    acc = _accum_dtype(x)
    xf = x.to(acc)
    m = xf.amax(dim=dim, keepdim=True)
    e = (xf - m).exp()
    return (e / e.sum(dim=dim, keepdim=True)).to(x.dtype)


def _to_2d(x: torch.Tensor, dim: int) -> torch.Tensor:
    """``[..., N, ...]`` -> contiguous ``[M, N]``; no-op for last-dim input."""
    if x.ndim == 1:
        return x.reshape(1, -1)
    if dim == x.ndim - 1 and x.is_contiguous():
        return x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
    return x.movedim(dim, -1).reshape(-1, x.shape[dim]).contiguous()


def _from_2d(y2d: torch.Tensor, shape: torch.Size, dim: int) -> torch.Tensor:
    if dim == len(shape) - 1:
        return y2d if y2d.shape == shape else y2d.reshape(shape)
    out = y2d.reshape(*[s for i, s in enumerate(shape) if i != dim], shape[dim])
    return out.movedim(-1, dim)


class Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int) -> torch.Tensor:
        if not 0 <= dim < x.ndim:
            raise IndexError(f"dim {dim} out of range for {x.ndim}-D tensor")

        if not _use_triton(x):
            ctx.save_for_backward(x)
            ctx.dim = dim
            ctx.cpu_path = True
            return _cpu_loop_softmax(x, dim)

        x2d = _to_2d(x, dim)
        out = torch.empty_like(x2d)
        launch_forward(x2d, out)

        ctx.save_for_backward(x)
        ctx.dim = dim
        ctx.cpu_path = False
        return _from_2d(out, x.shape, dim)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        (x,) = ctx.saved_tensors
        dim = ctx.dim
        if ctx.cpu_path:
            y = _cpu_loop_softmax(x, dim)
            acc = _accum_dtype(x)
            yf, dyf = y.to(acc), dy.to(acc)
            dot = (yf * dyf).sum(dim=dim, keepdim=True)
            return ((yf * (dyf - dot)).to(x.dtype), None)

        x2d = _to_2d(x, dim)
        dy2d = _to_2d(dy, dim)
        dx2d = torch.empty_like(x2d)
        launch_backward(dy2d, x2d, dx2d)
        return _from_2d(dx2d, x.shape, dim), None


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Row-wise softmax along ``dim``; drop-in for ``torch.softmax``."""
    if dim < 0:
        dim += x.ndim
    return Softmax.apply(x, dim)
