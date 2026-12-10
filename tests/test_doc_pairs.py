"""Every document ships in both languages, and each links to its sibling.

``CONTRIBUTING.md`` states the convention; this file is what makes it fail in CI
instead of in review.  It cannot check that the two texts say the same thing —
only a reviewer can — but it does catch the failure mode that actually happens:
a new doc is written in one language and the pair is never created, or the pair
exists but nothing points at it, so readers never find it.

Generated tables are exempt by design (see CONTRIBUTING): they have no prose and
both language docs link to the same file.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: Prose documents that must exist as an en/zh pair.  Generated tables and
#: code are deliberately absent.  Paths are discovered, not hard-coded per
#: operator, so a new `docs/ops/<op>.md` is covered the moment it lands.
PAIRS = [
    (ROOT / "README.md", ROOT / "README_zh.md"),
    (ROOT / "docs" / "integration.md", ROOT / "docs" / "integration_zh.md"),
    *sorted(
        (p, p.with_name(p.stem + "_zh.md"))
        for p in (ROOT / "docs" / "ops").glob("*.md")
        if not p.stem.endswith("_zh") and not p.stem.endswith("_bench")
    ),
    *sorted(
        (p, p.with_name(p.stem + "_zh.md"))
        for p in (ROOT / "integrations").glob("*/README.md")
    ),
]


def test_every_english_doc_has_a_chinese_sibling():
    missing = [en for en, zh in PAIRS if en.exists() and not zh.exists()]
    assert not missing, (
        "docs with no Chinese version: " + ", ".join(str(p.relative_to(ROOT)) for p in missing)
    )


def test_no_orphan_chinese_doc():
    """A `_zh.md` with no English original is a doc that was half-deleted."""
    known = {zh for _, zh in PAIRS}
    for zh in ROOT.glob("**/*_zh.md"):
        if ".venv" in zh.parts:
            continue
        assert zh in known, (
            f"{zh.relative_to(ROOT)} has no English original listed in tests/test_doc_pairs.py"
        )


def test_each_pair_links_to_the_other():
    """The link is what makes the pair discoverable; without it nobody finds it."""
    broken = []
    for en, zh in PAIRS:
        if not (en.exists() and zh.exists()):
            continue
        en_text = en.read_text()
        zh_text = zh.read_text()
        # English -> the `_zh` file; the Chinese -> the English file.
        if zh.name not in en_text:
            broken.append(f"{en.relative_to(ROOT)} does not link to {zh.name}")
        if en.name not in zh_text:
            broken.append(f"{zh.relative_to(ROOT)} does not link to {en.name}")
    assert not broken, "\n".join(broken)


def test_readmes_list_the_integration_docs_in_both_languages():
    """The root READMEs are the entry point; a doc nobody links to is invisible."""
    for name, needle in (
        ("README.md", "integrations/minimind/README.md"),
        ("README_zh.md", "integrations/minimind/README_zh.md"),
    ):
        text = (ROOT / name).read_text()
        assert needle in text, f"{name} does not link to {needle}"


def test_contributing_states_the_rule():
    text = (ROOT / "CONTRIBUTING.md").read_text()
    assert re.search(r"bilingual", text, re.I)
    assert "_zh" in text
