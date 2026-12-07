"""Properties every softmax backend must satisfy, independent of the reference."""

from __future__ import annotations

import pytest
import torch

from miniops.cuda_ext import cuda_ext_available
from miniops.ops.softmax import softmax as softmax_triton
from miniops.ops.softmax_cuda import softmax_cuda

BACKENDS = [pytest.param(softmax_triton, id="triton")]
if cuda_ext_available():
    BACKENDS.append(pytest.param(softmax_cuda, id="cuda"))


def _device(backend) -> str:
    return "cuda" if backend is softmax_cuda else "cpu"


@pytest.mark.parametrize("backend", BACKENDS)
def test_rows_sum_to_one(backend):
    x = torch.randn(257, 1000, device=_device(backend))
    y = backend(x, -1)
    torch.testing.assert_close(y.sum(-1), torch.ones(257, device=_device(backend)), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_matches_torch_softmax(backend):
    """The op must be a drop-in for the API it replaces."""
    x = torch.randn(64, 512, device=_device(backend))
    torch.testing.assert_close(backend(x, -1), torch.softmax(x, -1), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shift_invariance(backend):
    """softmax(x + c) == softmax(x) exactly, in fp64.

    Deliberately fp64: the property is exact in real arithmetic, but adding a
    large constant to fp32 inputs already rounds the inputs themselves, so the
    test would be measuring float representability rather than the kernel's
    max-shift.  Skipped where fp64 is not available (the Triton interpreter).
    """
    if backend is softmax_triton and not torch.cuda.is_available():
        pytest.skip("fp64 comparison needs real fp64 math")
    x = torch.randn(8, 64, dtype=torch.float64, device=_device(backend))
    torch.testing.assert_close(
        backend(x, -1), backend(x + 1e4, -1), rtol=1e-11, atol=1e-12
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_large_magnitude_no_overflow(backend):
    """Without the max shift, exp(1000) overflows to inf and the result is NaN."""
    x = torch.tensor([[1000.0, 1001.0, 999.0]], device=_device(backend))
    y = backend(x, -1)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.sum(-1), torch.ones(1, device=_device(backend)), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_non_contiguous_input(backend):
    """A transposed view must not silently read the wrong memory."""
    base = torch.randn(64, 128, device=_device(backend))
    x = base.t()
    torch.testing.assert_close(backend(x, -1), torch.softmax(x, -1), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_reduction_dims(backend):
    """dim=0 and a middle dim on a 3-D tensor."""
    x = torch.randn(4, 8, 16, device=_device(backend))
    for dim in (0, 1, 2, -1):
        torch.testing.assert_close(backend(x, dim), torch.softmax(x, dim), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backward_matches_autograd(backend):
    """The hand-derived gradient against torch.autograd on the same op output."""
    x = torch.randn(16, 128, device=_device(backend))
    xa = x.detach().clone().requires_grad_(True)
    xb = x.detach().clone().requires_grad_(True)
    seed = torch.randn_like(x)

    (backend(xa, -1) * seed).sum().backward()
    (torch.softmax(xb, -1) * seed).sum().backward()
    torch.testing.assert_close(xa.grad, xb.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not cuda_ext_available(), reason="needs CUDA")
def test_cuda_and_triton_agree():
    """Two independent implementations agreeing is the strongest check we have."""
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(1024, 2048, device="cuda", dtype=dtype)
        a = softmax_triton(x, -1)
        b = softmax_cuda(x, -1)
        exact_after_rounding = (a - b).abs().max().item() <= 2 * torch.finfo(dtype).eps
        assert exact_after_rounding or torch.allclose(a, b, rtol=2e-2, atol=2e-3), dtype
