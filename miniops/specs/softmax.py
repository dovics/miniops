"""Test/bench matrix for the softmax operator.

One spec, three backends: ``softmax()`` (Triton) and ``softmax_cuda()`` (hand
written CUDA) are each driven through the identical matrix, so their numbers are
directly comparable.

Shape coverage rationale:
* power-of-two row lengths (128)   -> no masking, the fast path
* non-power-of-two (768, 1000)     -> masking correctness
* rows past one block of threads   -> multi-warp reduction (4096)
* rows past the register cache     -> streaming fallback (32768 in bench)
* 3-D input                        -> non-last-dim handling
* tiny / single-row                -> degenerate shapes that crash naive kernels
"""

from __future__ import annotations

import dataclasses

import torch

from miniops.harness.op import OpSpec, ShapeCase
from miniops.ops.softmax import softmax
from miniops.ops.softmax_cuda import softmax_cuda
from miniops.refs.softmax import softmax_autograd_ref

_F32 = torch.float32
_F16 = torch.float16
_BF16 = torch.bfloat16
_F64 = torch.float64


def _make_inputs(case: ShapeCase):
    """Correctness inputs: deliberately harsh.

    Every seventh element is scaled by 20 so the max-shift and the near-zero
    tail of the distribution are both exercised.  Real logits do not look like
    this — see ``_make_bench_inputs``.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.randn(case.shape, generator=g, dtype=torch.float32)
    x[..., ::7] *= 20.0
    x = x.to(case.dtype)
    return (x, len(case.shape) - 1)  # reduce over the last dim


def _make_bench_inputs(case: ShapeCase):
    """Benchmark inputs: what a trained model actually produces.

    Logits at the softmax of a trained transformer are O(1), so the output has
    no denormal entries.  The correctness inputs do have them, and they change
    the *reference's* speed: torch's softmax drops from 0.331 to 0.388 ms on
    4096x4096 fp32 when ~2% of the outputs are denormal, while the hand-written
    kernels are unaffected.  Benchmarking with the harsh input therefore
    reported an 18% win that had nothing to do with the kernels.

    A standard normal is the honest default.  It is also what makes the number
    comparable to PyTorch's own published softmax benchmarks.
    """
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(case.shape, generator=g, dtype=torch.float32).to(case.dtype)
    return (x, len(case.shape) - 1)


def _name(shape, dtype):
    return "x".join(str(s) for s in shape) + "_" + str(dtype).replace("torch.", "")


# Every benchmark shape also appears here: a shape that is timed but never
# correctness-checked would just measure the speed of being wrong.  The large
# ones are the bench shapes; the rest are the edge cases that break naive kernels.
_SHAPES = [
    (1, 8),
    (4, 128),
    (17, 768),
    (3, 1000),
    (2, 4, 4096),
    (64, 64),
    (4096, 1024),
    (4096, 4096),
    (8192, 2048),
    (1024, 32768),
]
_BWD_SHAPES = [
    (4, 128),
    (17, 768),
    (3, 1000),
    (2, 4, 4096),
    (4096, 1024),
    (4096, 4096),
    (8192, 2048),
    (1024, 32768),
]


def spec(backend: str = "triton") -> OpSpec:
    """Build the spec for one backend: ``"triton"`` or ``"cuda"``."""
    if backend not in ("triton", "cuda"):
        raise ValueError(f"unknown backend {backend!r}")
    candidate = softmax if backend == "triton" else softmax_cuda
    backend_note = (
        "Triton has no fp64 exp path, so finite differences validate the eager "
        "reference's derivation; the kernel is then compared against it by the "
        "fwd/bwd matrix at every dtype."
        if backend == "triton"
        else "CUDA kernel validates in every dtype incl. fp64, against the same "
        "eager reference."
    )
    def _on_cuda(cases: list[ShapeCase]) -> list[ShapeCase]:
        """CUDA-only backend: every case has to run on the GPU."""
        return [dataclasses.replace(c, device="cuda") for c in cases]

    return OpSpec(
        name=f"softmax_{backend}" if backend == "cuda" else "softmax",
        reference=softmax_autograd_ref,
        candidate=candidate,
        make_inputs=_make_inputs,
        bench_make_inputs=_make_bench_inputs,
        input_names=("x", "dim"),
        fwd_cases=_on_cuda(
            [ShapeCase(_name(s, d), s, d) for s in _SHAPES for d in (_F32, _F16, _BF16)]
            + [ShapeCase(_name((3, 1000), _F64), (3, 1000), _F64)]
        ),
        bwd_cases=_on_cuda(
            [ShapeCase(_name(s, d), s, d) for s in _BWD_SHAPES for d in (_F32, _F16, _BF16)]
            + [ShapeCase("x3x1000_f64", (3, 1000), _F64)]
        ),
        gradcheck_cases=_on_cuda([
            ShapeCase("x2x3x1_f64", (2, 3, 1), _F64),
            ShapeCase("x5x17_f64", (5, 17), _F64),
        ]),
        bench_cases=[
            ShapeCase("x4096x1024_f32_cuda", (4096, 1024), _F32, "cuda"),
            ShapeCase("x4096x4096_f32_cuda", (4096, 4096), _F32, "cuda"),
            ShapeCase("x8192x2048_f16_cuda", (8192, 2048), _F16, "cuda"),
            ShapeCase("x1024x32768_f16_cuda", (1024, 32768), _F16, "cuda"),
        ],
        bench_reference=torch.softmax,
        bench_reference_name="torch.softmax",
        needs_grad=(True, False),
        gradcheck_target="reference" if backend == "triton" else "candidate",
        # The CUDA op cannot run on CPU, so its cases are CUDA-only.
        cuda_only=backend == "cuda",
    )
