"""Public ``rmsnorm`` op: ``autograd.Function`` over the Triton kernel.

Signature: ``rmsnorm(x, weight, eps)``.  MiniMind's ``RMSNorm.forward`` calls
``(self.weight * self.norm(x.float())).type_as(x)``, so the norm is over the
last dim, ``weight`` has shape ``(x.shape[-1],)``, and the output has ``x``'s
dtype.  The reduction always runs in fp32 (fp64 for fp64 input), matching the
upstream ``.float()``.

The output is written in the target dtype **by the kernel**.  That is not a
detail: in eager, ``.type_as(x)`` is a separate fp32→bf16 device-to-device
copy, 33 of them per MiniMind step (~2.5 ms measured).  A wrapper that computed
in fp32 and then called ``.to(x.dtype)`` in Python would hand that copy back and
cancel most of the operator's reason to exist.

Dispatch:
* CUDA tensor, or ``TRITON_INTERPRET=1``  -> Triton kernel
* everything else (plain CPU)              -> pure-PyTorch equivalent, so the
  suite still runs on a machine without a GPU
"""

import torch

from miniops.triton_kernels.rmsnorm import (
    launch_backward_dw,
    launch_backward_dx,
    launch_forward,
)

from miniops._dtype import accum_dtype as _accum_dtype
from miniops._dtype import use_triton as _use_triton

__all__ = ["rmsnorm", "RMSNorm"]


def _check(x: torch.Tensor, weight: torch.Tensor) -> None:
    if x.dim() == 0:
        raise ValueError("rmsnorm needs at least a 1-D input")
    if weight.dim() != 1:
        raise ValueError(f"weight must be 1-D, got shape {tuple(weight.shape)}")
    if weight.shape[0] != x.shape[-1]:
        raise ValueError(
            f"weight has {weight.shape[0]} elements but the last dim of x is {x.shape[-1]}"
        )


def _to_2d(x: torch.Tensor) -> torch.Tensor:
    """``[..., N]`` -> contiguous ``[M, N]``; a no-op for a contiguous 2-D input."""
    if x.dim() == 2 and x.is_contiguous():
        return x
    return x.reshape(-1, x.shape[-1]) if x.is_contiguous() else x.reshape(-1, x.shape[-1]).contiguous()


def _cpu_forward(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    dt = _accum_dtype(x)
    xf = x.to(dt)
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.to(dt) * (xf * rstd)).to(x.dtype), rstd


def _cpu_backward(
    x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = _accum_dtype(x)
    xf = x.to(dt)
    dyf = dy.to(dt)
    wf = weight.to(dt)
    r = rstd.to(dt)
    n = xf.shape[-1]

    dz = dyf * wf
    dot = (dz * xf).sum(-1, keepdim=True)
    dx = r * dz - (r * r * r / n) * xf * dot

    rows = tuple(range(dyf.dim() - 1))
    dw = (dyf * xf * r).sum(dim=rows) if rows else dyf * xf * r
    return dx.to(x.dtype), dw.to(weight.dtype)


class RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        _check(x, weight)

        if not _use_triton(x):
            y, rstd = _cpu_forward(x, weight, eps)
            ctx.save_for_backward(x, weight, rstd)
            ctx.cpu_path = True
            return y

        x2d = _to_2d(x)
        y2d = torch.empty(x2d.shape, dtype=x.dtype, device=x.device)
        rstd = torch.empty(x.shape[:-1], dtype=_accum_dtype(x), device=x.device)
        launch_forward(x2d, weight, y2d, rstd.reshape(-1), eps)

        ctx.save_for_backward(x, weight, rstd)
        ctx.cpu_path = False
        return y2d.view(x.shape) if x.dim() != 2 else y2d

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x, weight, rstd = ctx.saved_tensors

        if ctx.cpu_path:
            dx, dw = _cpu_backward(x, weight, dy, rstd)
            return dx, dw, None

        x2d = _to_2d(x)
        dy2d = _to_2d(dy)
        dx2d = torch.empty(x2d.shape, dtype=x.dtype, device=x.device)

        # dw is requested only when the weight actually needs a gradient; a
        # frozen norm (the common inference case) then skips one kernel launch
        # and an M-row scan.
        need_dw = ctx.needs_input_grad[1]
        dw = None
        if need_dw:
            dw = torch.zeros(weight.shape, dtype=_accum_dtype(x), device=x.device)

        launch_backward_dx(x2d, weight, dy2d, dx2d, rstd.reshape(-1))
        if need_dw:
            launch_backward_dw(x2d, dy2d, rstd.reshape(-1), dw)
            dw = dw.to(weight.dtype)

        dx = dx2d.view(x.shape) if x.dim() != 2 else dx2d
        return dx, dw, None


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm over the last dim; drop-in for MiniMind's ``RMSNorm`` module."""
    return RMSNorm.apply(x, weight, eps)
