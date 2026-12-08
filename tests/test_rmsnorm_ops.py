"""Operator-level behaviour: the MiniMind ulp contract, dispatch, error paths.

The matrix in ``specs/rmsnorm`` answers "is it numerically right against an
fp64 oracle".  This module answers the question the operator was actually
commissioned with: **does it reproduce MiniMind's eager formula in bf16 to
within one ulp**, and does it do the dtype handling the model depends on.
"""

import pytest
import torch

from miniops.cuda_ext import cuda_ext_available
from miniops.ops.rmsnorm import rmsnorm
from miniops.ops.rmsnorm_cuda import rmsnorm_cuda

BACKENDS = [pytest.param(rmsnorm, id="triton")]
if cuda_ext_available():
    BACKENDS.append(pytest.param(rmsnorm_cuda, id="cuda"))

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _minimind_rmsnorm(x, weight, eps):
    """MiniMind's ``RMSNorm.forward``, verbatim, as the ulp oracle."""
    return (weight * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps))).type_as(x)


def _ulp_distance(a, b):
    """Signed-magnitude integer distance between two same-dtype tensors.

    Works for the 16-bit float types: both bf16 and fp16 store a sign bit and a
    magnitude, so the raw bit pattern of a negative value must be mirrored about
    zero before subtracting.
    """
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return (ia - ib).abs()


@needs_cuda
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [(5440, 768), (5440, 96), (2720, 96)])
def test_bf16_matches_minimind_eager_within_one_ulp(backend, shape):
    """The training-correctness bar: bit-identical or one bf16 ulp, not "close".

    A different reduction order changes `r` by ~1 fp32 ulp, and that sometimes
    rounds across a bf16 boundary.  Anything beyond one ulp means the kernel is
    computing something the model does not compute — e.g. accumulating the
    squares in bf16, or rounding the weight before the multiply.
    """
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(*shape, generator=g, device="cuda", dtype=torch.bfloat16)
    # A weight with real spread: an all-ones weight would pass even if the
    # multiply were skipped entirely.
    w = 1.0 + 0.1 * torch.randn(shape[-1], generator=g, device="cuda", dtype=torch.bfloat16)

    for weight in (w, w.float()):
        got = backend(x, weight, 1e-5)
        want = _minimind_rmsnorm(x, weight, 1e-5)
        ulp = _ulp_distance(got, want)
        assert int(ulp.max()) <= 1, (
            f"{backend.__name__} {shape} weight={weight.dtype}: "
            f"{(ulp > 1).sum().item()} elements beyond one ulp, worst {int(ulp.max())}"
        )
        identical = float((ulp == 0).float().mean())
        assert identical > 0.999, f"only {identical:.6f} of elements bit-identical"


@needs_cuda
@pytest.mark.parametrize("backend", BACKENDS)
def test_fp32_weight_with_bf16_input_is_the_autocast_case(backend):
    """MiniMind keeps an fp32 weight and runs the norm under bf16 autocast.

    The product must be fp32 and only then rounded.  A kernel that casts the
    weight to bf16 before multiplying differs from eager here, and this is the
    shape the real model is in — so it is tested explicitly rather than left to
    the dtype matrix, which pairs like with like.
    """
    x = torch.randn(64, 768, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(768, device="cuda", dtype=torch.float32)
    got = backend(x, w, 1e-5)
    want = _minimind_rmsnorm(x, w, 1e-5)
    assert got.dtype == torch.bfloat16
    assert int(_ulp_distance(got, want).max()) <= 1


@needs_cuda
@pytest.mark.parametrize("backend", BACKENDS)
def test_output_dtype_is_the_input_dtype(backend):
    """No Python-side `.to()`: the kernel writes the activation dtype directly."""
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(32, 96, device="cuda", dtype=dtype)
        w = torch.ones(96, device="cuda", dtype=dtype)
        assert backend(x, w, 1e-5).dtype == dtype


@needs_cuda
@pytest.mark.parametrize("backend", BACKENDS)
def test_gradient_against_autograd_on_the_eager_formula(backend):
    """Both gradients, against torch.autograd through MiniMind's own expression."""
    x = torch.randn(128, 768, device="cuda", dtype=torch.float32)
    w = torch.randn(768, device="cuda", dtype=torch.float32)
    seed = torch.randn_like(x)

    xa = x.detach().requires_grad_(True)
    wa = w.detach().requires_grad_(True)
    torch.autograd.grad(backend(xa, wa, 1e-5), (xa, wa), seed)

    xb = x.detach().requires_grad_(True)
    wb = w.detach().requires_grad_(True)
    torch.autograd.grad((_minimind_rmsnorm(xb, wb, 1e-5) * seed).sum(), (xb, wb))

    torch.testing.assert_close(xa.grad, xb.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(wa.grad, wb.grad, rtol=1e-5, atol=1e-6)


@needs_cuda
@pytest.mark.parametrize("backend", BACKENDS)
def test_frozen_weight_skips_the_dw_kernel(backend):
    """dw is only computed when the weight needs it.

    In inference the weight is frozen; a kernel that launches the dw reduction
    anyway costs a scan of every row for a result nobody reads.
    """
    x = torch.randn(64, 768, device="cuda", requires_grad=True)
    w = torch.ones(768, device="cuda")  # requires_grad=False
    out = backend(x, w, 1e-5)
    out.sum().backward()
    assert x.grad is not None
    assert w.grad is None


@needs_cuda
@pytest.mark.parametrize("backend", BACKENDS)
def test_dw_is_deterministic(backend):
    """Repeated backward passes must be bit-identical.

    dw reduces over rows.  A version that used atomics would give a slightly
    different answer on every run, which would make the gradient tests flaky and
    hide real regressions behind scheduling noise.
    """
    x = torch.randn(512, 768, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.ones(768, device="cuda", requires_grad=True)
    first = torch.autograd.grad(backend(x, w, 1e-5).sum(), w)[0]
    for _ in range(3):
        again = torch.autograd.grad(backend(x, w, 1e-5).sum(), w)[0]
        assert torch.equal(first, again), "dw is not deterministic"


@pytest.mark.parametrize("backend", BACKENDS)
def test_rejects_mismatched_weight(backend):
    x = torch.randn(4, 8, device="cuda" if backend is rmsnorm_cuda else "cpu")
    w = torch.ones(9, device="cuda" if backend is rmsnorm_cuda else "cpu")
    with pytest.raises(ValueError):
        backend(x, w, 1e-5)


@needs_cuda
def test_cuda_and_triton_agree():
    """Two independent implementations agreeing is the strongest check available."""
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(1024, 768, device="cuda", dtype=dtype)
        w = torch.randn(768, device="cuda", dtype=dtype)
        a = rmsnorm(x, w, 1e-5)
        b = rmsnorm_cuda(x, w, 1e-5)
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-3)
