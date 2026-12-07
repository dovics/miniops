"""The numbers in the integration docs, asserted against the generated tables.

Same idea as ``test_doc_claims.py``: documentation that quotes measurements goes
stale silently.  These tests re-read the tables ``bench_ab.py`` writes and pin
the claims that are cheap to check without a GPU.

They deliberately do **not** re-run the benchmark — that needs MiniMind's venv,
the 1.3 GB dataset and minutes on a GPU.  They check that what the prose says
matches what the generated files say, so a re-run on different hardware fails
here instead of leaving the prose behind.
"""

import pathlib
import re

import pytest

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"

TABLES = {
    "16x1": DOCS / "integration_ab_doc.md",
    "16x8": DOCS / "integration_ab_doc_acc8.md",
    "32x8": DOCS / "integration_ab_official.md",
}


def _rows(path: pathlib.Path) -> dict[str, dict]:
    """Parse an ``bench_ab.py`` table: arm -> (ms, cv, kernels, base)."""
    if not path.exists():
        pytest.skip(f"{path.name} not generated yet")
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(
            r"^(baseline \(eager\)|\+ miniops RMSNorm \(\w+\))\s+"
            r"([\d.]+)\s+([\d.]+)%\s+(\d+)\s+([\d.]+)×",
            line,
        )
        if m:
            out[m.group(1)] = {
                "ms": float(m.group(2)),
                "cv": float(m.group(3)),
                "kernels": int(m.group(4)),
                "vs_base": float(m.group(5)),
            }
    assert out, f"{path.name}: no table rows parsed (format changed?)"
    return out


@pytest.mark.parametrize("condition", list(TABLES))
def test_variance_is_under_one_percent(condition):
    """The issue's bar: variance > 1% means the measurement is broken."""
    rows = _rows(TABLES[condition])
    for arm, r in rows.items():
        assert r["cv"] < 1.0, f"{condition} {arm}: CV {r['cv']}% ≥ 1%"


@pytest.mark.parametrize("condition", list(TABLES))
def test_patch_removes_kernels_and_time(condition):
    rows = _rows(TABLES[condition])
    for backend in ("CUDA", "Triton"):
        arm = f"+ miniops RMSNorm ({backend})"
        if arm not in rows:
            continue
        base = rows["baseline (eager)"]
        ours = rows[arm]
        assert ours["ms"] < base["ms"], f"{condition} {backend}: no speedup"
        assert ours["kernels"] < base["kernels"], f"{condition} {backend}: no kernel reduction"
        # 33 eager norms are replaced by one launch each; the kernel count after
        # the patch is the model's remaining launches, not a property of the norm.
        expected = {"16x1": 970, "16x8": 1030, "32x8": 1030}[condition]
        if backend == "CUDA":
            assert ours["kernels"] == expected, f"{condition}: expected {expected} kernels"


def test_the_two_arms_see_the_same_losses():
    """The A/B pairing: same weights, same batches, same loss on both arms.

    If this fails the arms diverged in data or weights, and the timing
    difference is no longer attributable to the norm.
    """
    for condition, path in TABLES.items():
        if not path.exists():
            continue
        text = path.read_text()
        losses = re.findall(r"(\d\.\d{4})\s+(\d\.\d{4})\s+(\d\.\d{4})\s*$", text, re.M)
        assert len(losses) >= 3, f"{condition}: expected a loss triplet per arm"
        # loss@1 must agree across arms to 3 decimals; it is a no-grad forward
        # on identical weights.
        firsts = [float(t[0]) for t in losses]
        assert max(firsts) - min(firsts) < 5e-3, f"{condition}: arms disagree on loss"


def test_docs_quote_the_generated_gain():
    """The prose's headline number must be the table's number."""
    for doc_name, condition in (("integration.md", "16x1"), ("integration_zh.md", "16x1")):
        doc = DOCS / doc_name
        rows = _rows(TABLES[condition])
        base, cuda = rows["baseline (eager)"], rows["+ miniops RMSNorm (CUDA)"]
        gain = 100 * (base["ms"] - cuda["ms"]) / base["ms"]
        quoted = {float(x) for x in re.findall(r"−(\d\d\.\d\d)%", doc.read_text())}
        assert any(abs(g - gain) < 0.05 for g in quoted), (
            f"{doc_name}: table says {gain:.2f}%, doc quotes {sorted(quoted)}"
        )


def test_doc_has_no_unmeasured_placeholders_for_rmsnorm():
    """RMSNorm's row is measured; the placeholders belong to later operators."""
    for doc_name in ("integration.md", "integration_zh.md"):
        text = (DOCS / doc_name).read_text()
        rmsnorm_line = next(
            line for line in text.splitlines()
            if "RMSNorm**" in line and ("fwd+bwd)" in line or "fwd+bwd）" in line)
        )
        assert "implemented" in rmsnorm_line or "已实现" in rmsnorm_line
        assert "to implement" not in rmsnorm_line and "待实现" not in rmsnorm_line
