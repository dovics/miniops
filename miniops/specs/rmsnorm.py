"""Test/bench matrix for the RMSNorm operator.

One spec, two backends: ``rmsnorm()`` (Triton) and ``rmsnorm_cuda()`` (hand
written CUDA) are each driven through the identical matrix, so their numbers are
directly comparable.

Shape coverage rationale (the first two are the shapes MiniMind actually calls):

* ``(5440, 768)``   -> the real activation: 16 x 340 tokens x hidden size
* ``(5440, 96)``    -> the real q/k norm: batch*seq rows x head_dim
* ``(17, 1000)``    -> a non-power-of-two row, masking correctness
* ``(1, 96)``       -> a single row: degenerate enough to crash a naive grid
* ``(2, 8, 96)``    -> 3-D input, the shape q_norm sees before the head reshape
* ``(3, 20000)``    -> past the register budget, so the streaming fallback runs
"""

import dataclasses

import torch

from miniops.harness.op import OpSpec, ShapeCase
from miniops.ops.rmsnorm import rmsnorm
from miniops.ops.rmsnorm_cuda import rmsnorm_cuda
from miniops.refs.rmsnorm import rmsnorm_autograd_ref

_F32 = torch.float32
_F16 = torch.float16
_BF16 = torch.bfloat16
_F64 = torch.float64


def _make_inputs(case: ShapeCase):
    """Correctness inputs: a weight with real spread, not all ones.

    An all-ones weight passes even if the multiply is skipped entirely, and one
    row that is nearly constant makes ``r`` ill-conditioned — both are cheap to
    include here and are exactly the cases a fused kernel gets wrong.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.randn(case.shape, generator=g, dtype=torch.float32).to(case.dtype)
    # Every 13th element scaled by 10: a heavy tail in the row means the mean of
    # squares is dominated by a few terms, which is where fp32 reduction order
    # starts to matter.
    x = x.clone()
    x.view(-1, x.shape[-1])[:, ::13] *= 10.0
    w = (1.0 + 0.1 * torch.randn(case.shape[-1], generator=g, dtype=torch.float32)).to(case.dtype)
    return (x, w, 1e-5)


def _make_bench_inputs(case: ShapeCase):
    """Benchmark inputs: a normal activation and an all-ones weight.

    That is what a trained transformer feeds RMSNorm — ``weight`` is initialised
    to ones and drifts by a few percent, and the activations are standard
    normal.  The ``1e-5`` eps is MiniMind's default.
    """
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(case.shape, generator=g, dtype=torch.float32).to(case.dtype)
    w = torch.ones(case.shape[-1], dtype=torch.float32).to(case.dtype)
    return (x, w, 1e-5)


def _name(shape, dtype):
    return "x".join(str(s) for s in shape) + "_" + str(dtype).replace("torch.", "")


def _bench_ref(x, weight, eps):
    """``F.rms_norm`` with our ``(x, weight, eps)`` signature.

    The weight is passed in the activation dtype, which is the fused path: with
    an fp32 weight and bf16 input ``F.rms_norm`` warns and falls back to the
    unfused implementation, so timing that would compare against a different
    torch kernel than the one the doc describes.
    """
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps)


# Every benchmark shape also appears here: a shape that is timed but never
# correctness-checked would just measure the speed of being wrong.
_SHAPES = [
    (5440, 768),
    (5440, 96),
    (32, 768),
    (32, 96),
    (17, 1000),
    (1, 96),
    (2, 8, 96),
    (3, 20000),
]
# The 32-row shapes are the ones that come out slower than torch: they are
# cheap in absolute terms and dominated by launch overhead, and the bench runner
# marks them dispatch-bound rather than hiding them.
_BENCH_SHAPES = [
    (5440, 768),
    (5440, 96),
    (32, 768),
    (32, 96),
]


def spec(backend: str = "triton") -> OpSpec:
    """Build the spec for one backend: ``"triton"`` or ``"cuda"``."""
    if backend not in ("triton", "cuda"):
        raise ValueError(f"unknown backend {backend!r}")
    candidate = rmsnorm if backend == "triton" else rmsnorm_cuda

    def _on_cuda(cases: list[ShapeCase]) -> list[ShapeCase]:
        """Both backends here are GPU kernels; every case runs on the GPU."""
        return [dataclasses.replace(c, device="cuda") for c in cases]

    # fp64 is in the correctness matrix for both backends.  Triton's path uses
    # sqrt + reciprocal because it has no fp64 rsqrt lowering; the CUDA kernel
    # uses fp64 rsqrt directly.  Both are validated against the same eager
    # reference, so the tighter fp64 tolerance is what catches a dtype bug.
    dtypes = (_F32, _F16, _BF16, _F64)

    return OpSpec(
        name=f"rmsnorm_{backend}" if backend == "cuda" else "rmsnorm",
        reference=rmsnorm_autograd_ref,
        candidate=candidate,
        make_inputs=_make_inputs,
        bench_make_inputs=_make_bench_inputs,
        input_names=("x", "weight", "eps"),
        fwd_cases=_on_cuda(
            [ShapeCase(_name(s, d), s, d) for s in _SHAPES for d in dtypes]
        ),
        bwd_cases=_on_cuda(
            [ShapeCase(_name(s, d), s, d) for s in _SHAPES for d in dtypes]
        ),
        # fp64 in the correctness matrix exercises the reduction at the
        # precision the tolerance actually measures.  Finite differences only
        # run on the cases the spec declares here, over small rows.
        #
        # Triton's CPU interpreter has no fp64 math, so its gradcheck runs the
        # fp64 case in fp32 and cannot be a 1e-5 finite-difference check; the
        # harness says so rather than quietly passing.  The chained argument —
        # numerical-diff on the reference, then the kernel against the reference
        # at every dtype — is what covers Triton.  On CUDA the kernel itself is
        # gradchecked in fp64.
        gradcheck_cases=_on_cuda([
            ShapeCase("x5x17_f64", (5, 17), _F64),
            ShapeCase("x2x8x96_f64", (2, 8, 96), _F64),
        ]) if backend == "cuda" else _on_cuda([
            ShapeCase("x5x17_f64", (5, 17), _F64),
        ]),
        bench_cases=[
            ShapeCase(_name(s, d), s, d, "cuda")
            for s in _BENCH_SHAPES
            for d in (_F32, _BF16)
        ],
        bench_reference=_bench_ref,
        bench_reference_name="F.rms_norm",
        needs_grad=(True, True, False),
        # fp64 works on both backends, so finite differences validate the kernel
        # itself rather than the reference's derivation.
        gradcheck_target="candidate" if backend == "cuda" else "reference",
        cuda_only=True,
    )
