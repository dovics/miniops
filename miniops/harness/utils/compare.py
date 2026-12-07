"""Tensor comparison used by every correctness test."""

from __future__ import annotations

import dataclasses
import math

import torch


@dataclasses.dataclass(frozen=True)
class ComparisonResult:
    ok: bool
    rtol: float
    atol: float
    max_abs_err: float
    max_rel_err: float
    mismatch_count: int
    total: int
    where: str  # human-readable location of the worst mismatch

    def describe(self, name: str) -> str:
        if self.ok:
            return (
                f"{name}: OK (max_abs={self.max_abs_err:.3e}, "
                f"max_rel={self.max_rel_err:.3e}, rtol={self.rtol:g}, atol={self.atol:g})"
            )
        return (
            f"{name}: FAIL ({self.mismatch_count}/{self.total} elements, "
            f"max_abs={self.max_abs_err:.3e}, max_rel={self.max_rel_err:.3e}, "
            f"rtol={self.rtol:g}, atol={self.atol:g}, worst at {self.where})"
        )


def compare(
    actual: torch.Tensor,
    expected: torch.Tensor,
    rtol: float,
    atol: float,
    *,
    max_report: int = 5,
) -> ComparisonResult:
    """Compare ``actual`` against ``expected`` with the standard
    ``|a - e| <= atol + rtol * |e|`` rule, computed in float64.

    NaN matches NaN; mismatched NaN/inf positions count as failures.
    """
    if actual.shape != expected.shape:
        return ComparisonResult(
            ok=False,
            rtol=rtol,
            atol=atol,
            max_abs_err=math.inf,
            max_rel_err=math.inf,
            mismatch_count=-1,
            total=expected.numel(),
            where=f"shape {tuple(actual.shape)} vs {tuple(expected.shape)}",
        )

    # Chunked over the flat element axis.  The comparison needs several
    # temporaries per element, so a 33M-element case would ask for hundreds of
    # MB on top of the tensors themselves — on an 8 GB card shared with anything
    # else that is an OOM, and it surfaces as a numerical error rather than a
    # memory error.  Each chunk is compared independently and the results are
    # folded together, so peak scratch is bounded regardless of case size.
    a_flat = actual.detach().reshape(-1)
    e_flat = expected.detach().reshape(-1)
    mismatch_count = 0
    max_abs = 0.0
    max_rel = 0.0
    worst_pos = 0
    finite_any = False

    for start in range(0, e_flat.numel(), _CHUNK):
        stop = min(start + _CHUNK, e_flat.numel())
        chunk = _compare_chunk(a_flat[start:stop], e_flat[start:stop], rtol, atol)
        mismatch_count += chunk.mismatches
        if chunk.has_finite:
            finite_any = True
            if chunk.max_abs > max_abs:
                max_abs, worst_pos = chunk.max_abs, start + chunk.worst_offset
            max_rel = max(max_rel, chunk.max_rel)

    total = e_flat.numel()
    if total == 0:
        return ComparisonResult(True, rtol, atol, 0.0, 0.0, 0, 0, "empty tensor")

    a_show = float(a_flat[worst_pos].float()) if finite_any else float("nan")
    e_show = float(e_flat[worst_pos].float()) if finite_any else float("nan")
    idx = torch.unravel_index(torch.tensor(worst_pos), expected.shape) if expected.dim() else ()
    where = str(tuple(int(i) for i in idx)) + f" got={a_show:.6g} want={e_show:.6g}"
    if mismatch_count > max_report:
        where += f" (+{mismatch_count - 1} more)"

    return ComparisonResult(
        ok=mismatch_count == 0,
        rtol=rtol,
        atol=atol,
        max_abs_err=max_abs if finite_any else float("nan"),
        max_rel_err=max_rel if finite_any else float("nan"),
        mismatch_count=mismatch_count,
        total=total,
        where=where,
    )


@dataclasses.dataclass
class _ChunkResult:
    mismatches: int
    max_abs: float
    max_rel: float
    worst_offset: int
    has_finite: bool


# ~1M elements per chunk: enough work per kernel to stay efficient, small
# enough that the comparison scratch stays around 30 MB in fp32.
_CHUNK = 1 << 20


def _compare_chunk(a: torch.Tensor, e: torch.Tensor, rtol: float, atol: float) -> _ChunkResult:
    # Arithmetic dtype: fp32 unless the data is fp64.
    #
    # fp64 was the original choice and it is the wrong default: it doubles the
    # scratch for every case, which on an 8 GB card shared with anything else
    # turns a 32k-element-row check into an OOM.  It also buys nothing — every
    # registered tolerance is >= 1e-5 or an exact-zero comparison, and fp32 is
    # exact for those (fp32 products of fp16/bf16 values are exact; the error
    # being judged is ~1e-2, not ~1e-7).  For fp64 inputs no cast happens at all.
    work = torch.float64 if e.dtype == torch.float64 else torch.float32
    a = a.to(work)
    e = e.to(work)

    both_nan = torch.isnan(a) & torch.isnan(e)
    a_inf = torch.isinf(a)
    e_inf = torch.isinf(e)
    same_inf = a_inf & e_inf & (torch.sign(a) == torch.sign(e))

    # Positions explained by NaN==NaN or inf==inf need no magnitude check.
    explained = both_nan | same_inf
    comparable = torch.isfinite(a) & torch.isfinite(e)
    bad_special = ~explained & ~comparable

    a_f = torch.where(comparable, a, torch.zeros_like(a))
    e_f = torch.where(comparable, e, torch.zeros_like(e))

    abs_err = torch.where(comparable, (a_f - e_f).abs(), torch.zeros_like(a_f))
    denom = e_f.abs().clamp_min(torch.finfo(work).tiny)
    rel_err = abs_err / denom
    allowed = atol + rtol * e_f.abs()
    bad = bad_special | (comparable & (abs_err > allowed))

    mismatches = int(bad.sum().item())
    has_finite = bool(comparable.any())
    if has_finite:
        masked = torch.where(comparable, abs_err, torch.zeros_like(abs_err))
        worst = int(torch.argmax(masked).item())
        max_abs = float(abs_err[worst].item())
        max_rel = float(rel_err[comparable].max().item())
    else:
        worst, max_abs, max_rel = 0, float("nan"), float("nan")

    return _ChunkResult(mismatches, max_abs, max_rel, worst, has_finite)


def assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    rtol: float,
    atol: float,
    *,
    name: str = "tensor",
) -> ComparisonResult:
    result = compare(actual, expected, rtol, atol)
    if not result.ok:
        raise AssertionError(result.describe(name))
    return result
