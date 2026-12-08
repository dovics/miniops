"""Eager reference RMSNorm — the ground truth for both kernels.

Written as MiniMind writes it (``model/model_minimind.py``)::

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

Three details of that formula matter and each is reproduced here:

* The reduction runs in fp32 even when the activations are bf16.  The squared
  sum of a 768-element bf16 row loses most of its mantissa in bf16, and the
  result feeds a reciprocal square root — the whole point of the upstream
  ``.float()``.
* The weight multiply happens in fp32 and only the *result* is rounded to the
  activation dtype.  In MiniMind ``weight`` is an fp32 ``Parameter`` while
  ``x`` is bf16 under autocast, so the product is fp32 and ``.type_as(x)``
  rounds it once.
* ``rsqrt`` is used rather than ``1 / sqrt`` so the kernel has a single
  operation to match, and so the magnitude of the intermediate is bounded.

Formulas (per row, ``N`` = last-dim length, ``r`` = rsqrt(mean(x²) + eps)):

Forward
    y_i = w_i · x_i · r

Backward, given ``dy``:
    dz_i = dy_i · w_i
    dot  = Σ_j dz_j x_j
    dx_i = r·dz_i − (r³/N) · x_i · dot
    dw_i = Σ_rows dy_i · x_i · r_i

The ``dx`` term comes from ``r`` depending on every element of the row:
``dr/dx_i = −x_i r³ / N``.
"""

import torch

from miniops._dtype import accum_dtype

__all__ = [
    "accum_dtype",
    "rmsnorm_ref",
    "rmsnorm_ref_backward",
    "rmsnorm_autograd_ref",
]


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Forward, straight from MiniMind's eager implementation."""
    dt = accum_dtype(x)
    xf = x.to(dt)
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.to(dt) * (xf * r)).to(x.dtype)


def rmsnorm_ref_backward(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(dx, dw) from the formulas in the module docstring."""
    dt = accum_dtype(x)
    xf = x.to(dt)
    wf = weight.to(dt)
    dyf = dy.to(dt)

    n = xf.shape[-1]
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)

    dz = dyf * wf
    dot = (dz * xf).sum(-1, keepdim=True)
    dx = r * dz - (r * r * r / n) * xf * dot

    # dw sums over every row: all dims but the last.
    rows = tuple(range(dyf.dim() - 1))
    z = xf * r
    dw = (dyf * z).sum(dim=rows) if rows else dyf * z
    return dx.to(x.dtype), dw.to(weight.dtype)


class _RMSNormRefFunction(torch.autograd.Function):
    """Autograd wrapper so the reference can be used with gradcheck."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return rmsnorm_ref(x, weight, eps)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x, weight = ctx.saved_tensors
        dx, dw = rmsnorm_ref_backward(x, weight, dy, ctx.eps)
        return dx, dw, None


def rmsnorm_autograd_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _RMSNormRefFunction.apply(x, weight, eps)
