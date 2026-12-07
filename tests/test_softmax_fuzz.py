"""Randomised shape/dim/dtype/device coverage.

The spec's matrix is curated — chosen for specific failure modes.  This is the
opposite: random shapes, every dim, every dtype, contiguous and transposed,
against torch as the oracle.  Fuzzing finds the layout and degenerate-shape
combinations a curated matrix forgets (`dim=1` on a 4-D tensor, a 1-element
leading dim, a transposed view of a 3-D tensor).
"""

from __future__ import annotations

import random

import pytest
import torch

from miniops.cuda_ext import cuda_ext_available
from miniops.ops.softmax import softmax as softmax_triton
from miniops.ops.softmax_cuda import softmax_cuda

BACKENDS = ["triton"] + (["cuda"] if cuda_ext_available() else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.float64]


@pytest.mark.parametrize("seed", range(20))
def test_random_slice(seed):
    rng = random.Random(seed)
    ndim = rng.choice([1, 2, 3, 4])
    shape = tuple(rng.choice([1, 2, 3, 7, 16, 33]) for _ in range(ndim))
    dim = rng.randrange(ndim)
    dtype = rng.choice(DTYPES)
    device = rng.choice(["cpu", "cuda"]) if torch.cuda.is_available() else "cpu"

    x = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)
    x = x.to(device)
    if rng.random() < 0.3 and x.ndim >= 2:
        x = x.transpose(0, -1)  # non-contiguous, and changes which dim is last

    expected = torch.softmax(x, dim=dim)

    for name in BACKENDS:
        fn = softmax_triton if name == "triton" else softmax_cuda
        if name == "cuda" and device != "cuda":
            continue
        actual = fn(x, dim=dim)
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=2e-2, atol=2e-3,
            msg=lambda m, n=name, s=shape, d=dim, t=dtype: f"{n} shape={s} dim={d} {t}: {m}",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("seed", range(6))
def test_random_gradient_slice(seed):
    """Same fuzz, but through autograd — catches layout bugs in the backward."""
    rng = random.Random(1000 + seed)
    ndim = rng.choice([2, 3])
    shape = tuple(rng.choice([2, 3, 5, 17]) for _ in range(ndim))
    dim = rng.randrange(ndim)
    dtype = rng.choice([torch.float32, torch.float64])
    x = torch.randn(*shape, generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda").to(dtype)

    for fn in (softmax_triton, softmax_cuda):
        a = x.detach().clone().requires_grad_(True)
        b = x.detach().clone().requires_grad_(True)
        seed_t = torch.randn_like(x)
        (fn(a, dim=dim) * seed_t).sum().backward()
        (torch.softmax(b, dim=dim) * seed_t).sum().backward()
        torch.testing.assert_close(a.grad, b.grad, rtol=5e-2, atol=5e-3)
