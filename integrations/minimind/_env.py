"""Where MiniMind is, and what one "training step" means for it.

Every number in this integration layer depends on two things being explicit:
the interpreter the model runs in, and the shape of the loop being measured.
Both used to be implicit, and both produced misleading numbers once already
(see ``docs/integration_zh.md`` §1 and the roadmap audit on HYPE-50).

Interpreter
    MiniMind's own ``.venv`` (Python 3.13, torch 2.15+cu132) is the only one
    that can import MiniMind: it needs ``transformers`` and ``datasets``, which
    miniops' ``.venv`` does not carry.  The A/B benchmark therefore runs there,
    with miniops on ``sys.path``.  The CUDA extension is JIT-rebuilt by torch for
    that interpreter — once, cached under ``~/.cache/torch_extensions``.

Loop shape
    ``train_pretrain.py`` defaults to ``batch_size=32`` with
    ``accumulation_steps=8``, so AdamW + clip_grad_norm run once per 8
    micro-steps.  ``docs/integration.md`` §1.1 profiled the optimizer every
    step, which overstates its share 12× (12.61 ms/8.6% vs 0.69% in the real
    loop).  ``PRESETS`` names both loops so every script says which one it ran.
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import sys

MINIOPS_ROOT = pathlib.Path(__file__).resolve().parents[2]
MINIMIND_ROOT = pathlib.Path(
    os.environ.get("MINIOPS_MINIMIND", "/home/dovics/data/minimind")
).resolve()

# (batch_size, accumulation_steps).  seq_len is 340 in both.
PRESETS: dict[str, dict[str, int]] = {    # The trainer's actual default: 32 samples per micro-step, 8 micro-steps
    # per optimizer step.
    "official": {"batch_size": 32, "accumulation_steps": 8},
    # The condition every number in docs/integration*.md §1/§2 was measured
    # under; used for a like-for-like comparison against 146.67 ms/step.
    "doc": {"batch_size": 16, "accumulation_steps": 1},
    # The trainer's accumulation shape at a batch that fits the backward graph
    # on this card: AdamW + clip run once per 8 micro-steps, so optimizer cost
    # is amortised the way it is in the real loop.
    "doc_acc8": {"batch_size": 16, "accumulation_steps": 8},
}

SEQ_LEN = 340

#: How many dataset rows to tokenize for the whole run.  Read + tokenized once
#: (~0.1 s for 2k rows); batches are then replayed, so every arm sees identical
#: inputs.  That pairing is what makes the A/B difference mean something.
DATASET_ROWS = 2048



def ensure_paths() -> None:
    """Make ``import miniops`` and ``import model.model_minimind`` work.

    Also puts the interpreter's own ``bin`` on ``PATH``: torch's cpp_extension
    needs a ``ninja`` *executable* and does not look inside the venv when a
    script was started by absolute path.  HYPE-51 and the HYPE-50 audit both hit
    this as "Ninja is required to load C++ extensions" on a machine where ninja
    was installed.
    """
    for p in (str(MINIOPS_ROOT), str(MINIMIND_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    bin_dir = str(pathlib.Path(sys.executable).parent)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if bin_dir not in parts:
        os.environ["PATH"] = os.pathsep.join([bin_dir, *parts])


def require_minimind() -> None:
    """Fail with a useful message instead of an ImportError from deep inside."""
    ensure_paths()
    missing = []
    for mod in ("torch", "transformers", "datasets"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise SystemExit(
            f"missing {missing} in {sys.executable}\n"
            f"run this with MiniMind's interpreter: {MINIMIND_ROOT}/.venv/bin/python"
        )
    model_py = MINIMIND_ROOT / "model" / "model_minimind.py"
    if not model_py.exists():
        raise SystemExit(f"MiniMind not found at {MINIMIND_ROOT} (set MINIOPS_MINIMIND)")


def preset(name: str) -> dict[str, int]:
    try:
        return dict(PRESETS[name], seq_len=SEQ_LEN, name=name)
    except KeyError:
        raise SystemExit(f"unknown preset {name!r}; have {sorted(PRESETS)}") from None


def reexec_in_minimind_interpreter() -> None:
    """Re-exec this script under MiniMind's ``.venv`` when it is the wrong one.

    ``python integrations/minimind/verify.py`` should just work, whether the
    shell's ``python`` is miniops' venv or the system one.  The model needs
    ``transformers``/``datasets``, which only MiniMind's venv carries, so a
    missing import means re-exec rather than a confusing traceback.  Only
    scripts call this — pytest never re-execs.
    """
    import importlib.util

    if all(importlib.util.find_spec(m) for m in ("transformers", "datasets")):
        ensure_paths()
        return
    venv_python = MINIMIND_ROOT / ".venv" / "bin" / "python"
    if not venv_python.exists() or os.environ.get("MINIOPS_NO_REEXEC") == "1":
        require_minimind()  # raises with the full explanation
        return
    os.execv(str(venv_python), [str(venv_python), *sys.argv])



def setup_seed(seed: int) -> None:
    """Same seeding the trainer uses (``trainer_utils.setup_seed``), plus two
    settings that make an A/B *bit*-reproducible rather than merely close.

    * ``allow_tf32 = False``: the card defaults to TF32 for bf16 matmul
      (``matmul.allow_tf32`` is False by default in this torch build, but
      ``cudnn.allow_tf32`` is True).  TF32 rounds the *inputs* of a GEMM, so two
      runs of the same step can differ in the last bits even with the same seed,
      which would show up as noise in a 1% variance budget.  Full precision
      costs a few percent of matmul time on both arms equally, so the A/B ratio
      is unaffected while the reproducible part is maximised.
    * deterministic cudnn algorithms, as in the trainer.
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def build_model(seed: int, device: str = "cuda:0", dtype: str = "bfloat16"):
    """A fresh, seeded, fp32-parameter model on ``device``.

    Weights are fp32 (``init_model`` casts only at save time), matching the
    trainer: the norm's ``weight`` is an fp32 Parameter while the activations
    are bf16, which is exactly the mixed-dtype path the RMSNorm kernel exists to
    handle.
    """
    import torch
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    if dtype != "bfloat16":
        raise SystemExit("the integration baseline is bf16 autocast only")
    setup_seed(seed)
    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
    model = MiniMindForCausalLM(config).to(device)
    model.train()
    return model, config


def tokenize_rows(rows: int = DATASET_ROWS) -> list[list[int]]:
    """Tokenize the head of the pretraining set exactly like ``PretrainDataset``."""
    from transformers import AutoTokenizer

    path = MINIMIND_ROOT / "dataset" / "pretrain_t2t_mini.jsonl"
    if not path.exists():
        raise SystemExit(f"dataset not found: {path}")
    texts = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= rows:
                break
            texts.append(json.loads(line)["text"])
    tok = AutoTokenizer.from_pretrained(str(MINIMIND_ROOT / "model"))
    encoded = tok(
        texts,
        add_special_tokens=False,
        max_length=SEQ_LEN - 2,
        truncation=True,
    ).input_ids
    out = []
    for ids in encoded:
        ids = [tok.bos_token_id] + ids + [tok.eos_token_id]
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = ids + [pad] * (SEQ_LEN - len(ids))
        out.append(ids)
    return out


def build_batches(cfg: dict, seed: int, steps: int, batch_size: int | None = None):
    """``steps`` fixed *micro*-batches, identical for every arm of an A/B run.

    One entry is one micro-batch of ``batch_size`` samples; gradient
    accumulation is the training loop's job, not the data's.  (Putting
    ``batch_size × accumulation_steps`` samples in one entry made the 32×8 loop
    a single 256-sample forward and OOM'd the card — the GPU sees micro-batches,
    never the accumulation window.)

    Rows are the real dataset, right-padded to ``seq_len`` so every step costs
    the same amount of work — the variance requirement is under 1%, and variable
    sequence lengths alone would blow through it.  Labels are ``-100`` on pad,
    like ``PretrainDataset``.

    ``batch_size`` overrides the preset's, for a one-step loss check at a size
    that fits next to a second model on this 8 GB card.
    """
    import torch

    ensure_paths()
    bs = cfg["batch_size"] if batch_size is None else batch_size
    needed = steps * bs
    rows = tokenize_rows(max(DATASET_ROWS, needed))
    order = list(range(len(rows)))
    # One deterministic order, replayed, is what makes the A/B pairing
    # meaningful.  If a run needs more rows than are loaded, the order wraps;
    # tokenizing more up front avoids revisiting a row inside one run.
    random.Random(seed).shuffle(order)
    batches = []
    for step in range(steps):
        idx = [order[(step * bs + i) % len(order)] for i in range(bs)]
        idx.sort()  # keep each step's rows contiguous: cheaper gathers, same cost
        ids = torch.tensor([rows[i] for i in idx], dtype=torch.long)
        labels = ids.clone()
        labels[ids == pad_id()] = -100
        batches.append((ids, labels))
    return batches


_PAD_ID: int | None = None


def pad_id() -> int:
    """The tokenizer's pad id (``Minimind`` has none set; the dataset uses 0)."""
    global _PAD_ID
    if _PAD_ID is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(MINIMIND_ROOT / "model"))
        _PAD_ID = tok.pad_token_id if tok.pad_token_id is not None else 0
    return _PAD_ID
