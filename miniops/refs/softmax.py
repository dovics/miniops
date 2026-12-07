"""Eager reference softmax — the ground truth for the Triton kernel.

Deliberately written as explicit math rather than ``torch.softmax`` so the
derivation is visible and testable:

Forward
    m_i = max_j x_ij                         (stability shift)
    p_ij = exp(x_ij - m_i) / sum_k exp(x_ik - m_i)
    y_ij = p_ij

Backward (given y and dy = dL/dy)
    dx_ij = y_ij * (dy_ij - sum_k dy_ik * y_ik)

The second term is the softmax Jacobian contracted with dy: because softmax's
Jacobian is ``diag(y) - y yᵀ``, the whole row reduction ``<dy, y>`` appears as a
scalar per row.  This is exactly the formula the backward kernel implements.
"""

from __future__ import annotations

import torch

__all__ = ["softmax_ref", "softmax_ref_backward", "accum_dtype"]


def accum_dtype(x: torch.Tensor) -> torch.dtype:
    """fp64 in -> fp64 math; anything else accumulates in fp32.

    fp32 accumulation is what the kernels do for fp16/bf16 inputs (Triton's
    reductions do not accumulate in half precision), so matching it here keeps
    the reference and the kernel comparable.
    """
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def softmax_ref(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax straight from the definition."""
    xf = x.to(accum_dtype(x))
    m = xf.amax(dim=dim, keepdim=True)
    e = (xf - m).exp()
    y = e / e.sum(dim=dim, keepdim=True)
    return y.to(x.dtype)


def softmax_ref_backward(y: torch.Tensor, dy: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """dL/dx from dL/dy and the forward output, per the formula above."""
    dt = accum_dtype(y)
    yf = y.to(dt)
    dyf = dy.to(dt)
    dot = (yf * dyf).sum(dim=dim, keepdim=True)
    return (yf * (dyf - dot)).to(y.dtype)


class _SoftmaxRefFunction(torch.autograd.Function):
    """Autograd wrapper so the reference can be used with gradcheck."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int) -> torch.Tensor:
        y = softmax_ref(x, dim)
        ctx.save_for_backward(y)
        ctx.dim = dim
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        (y,) = ctx.saved_tensors
        return softmax_ref_backward(y, dy, ctx.dim), None


def softmax_autograd_ref(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return _SoftmaxRefFunction.apply(x, dim)
