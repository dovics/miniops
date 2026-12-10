# Repository conventions

Rules a change to miniops is expected to follow. If a rule needs a test to be
enforceable, there is one in `tests/` — a convention that only lives in prose
drifts.

## Documentation is bilingual, always

Every document in this repository ships as a pair: an English file and a
`_zh.md` sibling.

| English | Chinese |
|---|---|
| `README.md` | `README_zh.md` |
| `docs/integration.md` | `docs/integration_zh.md` |
| `docs/ops/<op>.md` | `docs/ops/<op>_zh.md` |
| `integrations/<name>/README.md` | `integrations/<name>/README_zh.md` |

Both files carry a link to the other in their first lines. When you edit one,
edit the other in the same commit — a change that lands in one language only is
an incomplete change, not a follow-up. `tests/test_doc_pairs.py` enforces the
pairing and the links; it cannot check that the two texts say the same thing,
so that part is on the reviewer.

Two deliberate exceptions:

* **Generated tables** (`docs/ops/*_bench.md`, `docs/integration_ab*.md`) have
  no language: they are written by a script, have no prose, and both language
  docs link to the same file.
* **Code and its docstrings are English.** A Chinese copy of a docstring is a
  second thing to keep in sync for no reader's benefit.

## Numbers in docs are measured, never estimated

A performance claim that has not been measured stays as "to be measured" (中文
「待测」). Do not fill a table with an estimate and do not carry a number over
from a different measurement condition — write the condition in the table
header. `tests/test_integration_docs.py` and `tests/test_doc_claims.py` re-read
the generated tables and pin the claims that can be checked without a GPU.

## Same-machine, alternating A/B, variance < 1%

Sequential runs book clock drift as a speedup on this class of card. Alternate
the arms within each round and reverse the arm order on odd rounds; report the
per-arm CV. Above 1%, fix the measurement before publishing the number.

## Do not modify MiniMind

Integration happens from the outside, through `integrations/minimind/patch.py`.
The MiniMind checkout must stay `git status`-clean so it can be pulled at any
time.
