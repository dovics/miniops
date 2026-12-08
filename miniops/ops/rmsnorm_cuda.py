"""Public ``rmsnorm_cuda`` op over the hand-written CUDA kernels.

Same contract as ``miniops.ops.rmsnorm.rmsnorm``: ``rmsnorm_cuda(x, weight,
eps)``, reducing over the last dim, output in ``x``'s dtype.  The only
difference is the backend — this one requires a CUDA device.

Kept as a separate op rather than a dispatch branch inside one op so the two
implementations can be benchmarked against each other directly, which is the
point of having both.
"""

import torch

from .rmsnorm import _accum_dtype, _check, _to_2d

__all__ = ["rmsnorm_cuda"]

_cuda_ext = None


def _ext():
    global _cuda_ext
    if _cuda_ext is None:
        from miniops.cuda_ext import load_cuda_ext

        _cuda_ext = load_cuda_ext()
    return _cuda_ext


class RMSNormCuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if not x.is_cuda:
            raise RuntimeError("rmsnorm_cuda needs a CUDA tensor")
        _check(x, weight)
        ext = _ext()

        x2d = _to_2d(x)
        y2d = torch.empty(x2d.shape, dtype=x.dtype, device=x.device)
        rstd = torch.empty(x.shape[:-1], dtype=_accum_dtype(x), device=x.device)
        ext.rmsnorm_forward_out(x2d, weight.contiguous(), y2d, rstd.reshape(-1), eps)

        ctx.save_for_backward(x, weight, rstd)
        return y2d.view(x.shape) if x.dim() != 2 else y2d

    @staticmethod
    def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
        x, weight, rstd = ctx.saved_tensors
        ext = _ext()

        x2d = _to_2d(x)
        dy2d = _to_2d(dy)
        dx2d = torch.empty(x2d.shape, dtype=x.dtype, device=x.device)
        ext.rmsnorm_backward_dx_out(x2d, weight.contiguous(), dy2d, dx2d, rstd.reshape(-1))

        dw = None
        if ctx.needs_input_grad[1]:
            # The kernel accumulates in fp32 (fp64) and writes through
            # ``store_from<WT>``, so an fp32 weight gets an exact fp32 sum —
            # no Python-side cast, no extra launch.
            dw = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
            ext.rmsnorm_backward_dw_out(x2d, dy2d, rstd.reshape(-1), dw)

        dx = dx2d.view(x.shape) if x.dim() != 2 else dx2d
        return dx, dw, None


def rmsnorm_cuda(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """CUDA RMSNorm; drop-in for MiniMind's ``RMSNorm`` module."""
    return RMSNormCuda.apply(x, weight, eps)
