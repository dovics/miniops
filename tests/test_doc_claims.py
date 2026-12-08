"""The claims in docs/ops/softmax.md, asserted rather than described.

Documentation that quotes numbers goes stale silently.  These tests re-derive
the claims that are cheap to check: the kernels agree, they beat torch exactly
where the doc says they do (and only there), and the benchmark's inputs are the
ones the doc describes.
"""

import pytest
import torch

from miniops.harness.benchmarks import _kernel_ms
from miniops.ops.rmsnorm import rmsnorm as rmsnorm_triton
from miniops.ops.rmsnorm_cuda import rmsnorm_cuda
from miniops.ops.softmax import softmax as softmax_triton
from miniops.ops.softmax_cuda import softmax_cuda
from miniops.specs.rmsnorm import spec as rmsnorm_spec
from miniops.specs.softmax import spec

# These assert timing facts, so they need real horsepower: the Triton
# interpreter on CPU takes ~40 ms per element and would make every comparison
# meaningless.
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_every_bench_case_is_in_the_correctness_matrix():
    """A shape that is benchmarked but never correctness-checked is a gap.

    The benchmark exists to compare implementations; comparing an unverified one
    just measures the speed of being wrong.
    """
    s = spec("triton")
    checked = {(c.shape, c.dtype) for c in s.fwd_cases}
    for case in s.bench_cases:
        assert (case.shape, case.dtype) in checked, (
            f"bench shape {case.shape}/{case.dtype} has no forward correctness case"
        )


@needs_cuda
def test_bench_inputs_are_not_the_adversarial_test_inputs():
    """Benchmarks must run on production-like data, not on kernel stress data.

    The doc explains why: the correctness input (every 7th logit × 20) pushes
    ~2% of softmax outputs into fp32 denormals, which slows the *reference*
    down and inflated the measured speedup by 18%.  If someone points the
    benchmark back at `make_inputs`, this test fails before the table does.
    """
    s = spec("triton")
    assert s.bench_make_inputs is not s.make_inputs
    case = s.bench_cases[0]
    bench_x = s.bench_make_inputs(case)[0]
    y = torch.softmax(bench_x.double(), dim=-1)
    fraction_denormal = (y.abs() < 1e-38).double().mean().item()
    assert fraction_denormal < 1e-4, (
        f"{fraction_denormal:.2%} of benchmark outputs are denormal — "
        "the benchmark is measuring a denormal code path in the reference"
    )


@needs_cuda
def test_forward_meets_the_memory_bound():
    """Forward traffic must be 1 read + 1 write, not 3 reads + 1 write.

    Asserted *relative to torch*, not as an absolute bandwidth.  An absolute
    floor looked fine in isolation and failed in CI on a shared card: another
    training job was holding 6.6 GB and, more to the point, consuming DRAM
    bandwidth, so the same kernel measured 184 GB/s instead of 400.  Total
    bandwidth is a shared resource and never a stable local constant.

    What *is* stable is the ratio: torch's forward is also 1 read + 1 write, so
    a kernel that re-reads `x` per pass would be ~3x slower than torch rather
    than tied with it.  This is the property the register cache in
    csrc/softmax.cu exists to provide.
    """
    x = torch.randn(4096, 4096, device="cuda")
    for _ in range(50):
        softmax_cuda(x, -1)
        torch.softmax(x, -1)
    ours = _kernel_ms(lambda: softmax_cuda(x, -1), 50)
    theirs = _kernel_ms(lambda: torch.softmax(x, -1), 50)
    assert ours < theirs * 1.15, (
        f"{ours:.4f} vs torch {theirs:.4f} ms — a 3-read kernel would be ~3x slower"
    )


@needs_cuda
def test_forward_is_at_parity_not_ahead_at_mid_size():
    """The doc claims forward is a *tie* at 4096x4096; it must not claim a win.

    Both implementations are at the DRAM roof there, so anything outside ±15%
    means one of them is leaving bandwidth on the table and the doc is wrong.
    """
    x = torch.randn(4096, 4096, device="cuda")
    for _ in range(50):
        softmax_cuda(x, -1)
        torch.softmax(x, -1)
    ours = _kernel_ms(lambda: softmax_cuda(x, -1), 50)
    theirs = _kernel_ms(lambda: torch.softmax(x, -1), 50)
    assert abs(ours / theirs - 1.0) < 0.15, f"{ours:.4f} vs {theirs:.4f} ms"


@needs_cuda
@pytest.mark.parametrize("backend", [softmax_cuda, softmax_triton], ids=["cuda", "triton"])
def test_backward_beats_torch(backend):
    """The doc's actual headline: forward+backward wins by 1.4-1.8x.

    Unlike the forward, this one is a real algorithmic difference — one fused
    backward kernel versus torch's sequence of elementwise launches — so it
    should hold with room to spare.
    """
    x = torch.randn(4096, 4096, device="cuda")
    seed = torch.randn_like(x)
    leaf_c = x.detach().requires_grad_(True)
    leaf_r = x.detach().requires_grad_(True)

    def ours():
        torch.autograd.grad(backend(leaf_c, -1), leaf_c, seed)

    def theirs():
        torch.autograd.grad(torch.softmax(leaf_r, -1), leaf_r, seed)

    for _ in range(50):
        ours()
        theirs()
    a = _kernel_ms(ours, 50)
    b = _kernel_ms(theirs, 50)
    assert a < b * 0.85, f"{a:.4f} ms vs torch {b:.4f} ms — less than the claimed 1.15x"


# ---------------------------------------------------------------------------
# rmsnorm
#
# The doc's headline claims are structural (one ulp, a real speedup on the two
# MiniMind shapes) rather than a transcription of the generated table, so they
# are asserted as ratios with slack — the same discipline as the softmax claims
# above. The full table lives in docs/ops/rmsnorm_bench.md and is regenerated,
# never hand-edited.
# ---------------------------------------------------------------------------


def test_every_rmsnorm_bench_case_is_in_the_correctness_matrix():
    """A benchmarked shape that is never correctness-checked measures being wrong."""
    s = rmsnorm_spec("triton")
    checked = {(c.shape, c.dtype) for c in s.fwd_cases}
    for case in s.bench_cases:
        assert (case.shape, case.dtype) in checked, (
            f"bench shape {case.shape}/{case.dtype} has no forward correctness case"
        )


@needs_cuda
@pytest.mark.parametrize("backend", [rmsnorm_triton, rmsnorm_cuda], ids=["triton", "cuda"])
def test_rmsnorm_forward_beats_torch_on_the_narrow_row(backend):
    """The doc's 3x claim: a 96-wide row is where torch's block-per-row geometry hurts.

    Asserted as a ratio with room rather than the measured 3.16x, because the
    exact ratio moves with clocks and with how busy the card is. Triton gets a
    looser bar than CUDA here: its forward is also limited by how many programs
    it has (5440, not millions) so its ratio is 1.8x against CUDA's 3.2x; the
    claim that must hold for both is that the narrow row is a real, large win.
    """
    x = torch.randn(5440, 96, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(96, device="cuda", dtype=torch.bfloat16)
    for _ in range(50):
        backend(x, w, 1e-5)
        torch.nn.functional.rms_norm(x, (96,), w, 1e-5)
    ours = _kernel_ms(lambda: backend(x, w, 1e-5), 50)
    theirs = _kernel_ms(lambda: torch.nn.functional.rms_norm(x, (96,), w, 1e-5), 50)
    bar = 2.0 if backend is rmsnorm_cuda else 1.4
    assert ours * bar < theirs, f"{ours:.4f} vs torch {theirs:.4f} ms — less than {bar}x"


@needs_cuda
@pytest.mark.parametrize("backend", [rmsnorm_triton, rmsnorm_cuda], ids=["triton", "cuda"])
def test_rmsnorm_forward_is_at_the_memory_roof_on_the_wide_row(backend):
    """The doc's 1.03x claim: at 5440x768 the forward is bounded by DRAM, not geometry.

    Both implementations move the same bytes at the same width, so anything
    outside ±25% means one of them is leaving bandwidth on the table and the doc
    is wrong. This is a tie, not a win — the doc says so.
    """
    x = torch.randn(5440, 768, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(768, device="cuda", dtype=torch.bfloat16)
    for _ in range(50):
        backend(x, w, 1e-5)
        torch.nn.functional.rms_norm(x, (768,), w, 1e-5)
    ours = _kernel_ms(lambda: backend(x, w, 1e-5), 50)
    theirs = _kernel_ms(lambda: torch.nn.functional.rms_norm(x, (768,), w, 1e-5), 50)
    assert abs(ours / theirs - 1.0) < 0.25, f"{ours:.4f} vs torch {theirs:.4f} ms"
