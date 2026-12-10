"""Run MiniMind's own training loop with miniops operators patched in.

``trainer/train_pretrain.py`` finishes with ``if __name__ == "__main__":`` and
never imports this package, so there is no hook to patch through.  This script
is that hook: apply the patch first, then hand control to the trainer's own
``__main__`` block with ``runpy``, so the loop, the data pipeline, the
optimizer, the LR schedule and the checkpointing are all the trainer's code —
nothing is reimplemented here.

    # 20 micro-steps, CUDA backend, everything else the trainer's defaults
    python integrations/minimind/train.py --backend cuda --max-steps 20

    # the same run without the patch, for a loss-curve comparison
    python integrations/minimind/train.py --eager --max-steps 20

    # any flag this script does not know is forwarded to train_pretrain.py
    python integrations/minimind/train.py --backend cuda -- --learning_rate 1e-3

Two things this wrapper deliberately changes from a bare
``python -m trainer.train_pretrain`` run, both to keep repeated smoke runs from
destroying real checkpoints:

* ``--save_weight`` defaults to ``pretrain_miniops`` (the trainer's default is
  ``pretrain``), so this never overwrites ``checkpoints/pretrain_768.pth``.
* ``--num_workers`` defaults to 0.  Eight workers each pay the ``datasets``
  import and pin the whole 1.2 GB JSONL; for a short run that dominates.

``--max-steps`` works by handing the trainer a truncated copy of the dataset,
so the step count is a property of the data, not a loop rewrite.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import runpy
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from integrations.minimind import _env  # noqa: E402

TRAINER = "trainer.train_pretrain"

# The re-exec must not happen at *import* time.  verify.py and bench_ab.py are
# only ever run as scripts, but this module is imported by the test suite, and
# `os.execv` there would replace the pytest process mid-run: pytest collected
# 13 tests, executed 11, and exited 0 with no summary.  Importing must be free.
if __name__ == "__main__":
    _env.reexec_in_minimind_interpreter()

from integrations.minimind.patch import apply, current  # noqa: E402  (safe to import)


def _env_patch_state(backend: str):
    """What ``apply`` *would* install, without importing MiniMind to install it."""
    from integrations.minimind.patch import resolve

    return resolve(["rmsnorm", f"backend={backend}"] if backend != "eager" else [])


def _truncate_dataset(src: pathlib.Path, rows: int, dest_dir: pathlib.Path) -> pathlib.Path:
    """Write the first ``rows`` lines of the pretraining JSONL to a temp file.

    ``--max-steps`` is a data property rather than a loop rewrite: the trainer
    computes ``iters = len(loader)`` and saves/logs at ``step == iters``, so a
    smaller file shortens the epoch through the trainer's own logic.
    """
    dest = dest_dir / "pretrain_head.jsonl"
    with src.open(encoding="utf-8") as fh, dest.open("w", encoding="utf-8") as out:
        for i, line in enumerate(fh):
            if i >= rows:
                break
            out.write(line)
    return dest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run MiniMind pretraining with miniops operators patched in. "
                    "Unrecognised flags are forwarded to trainer/train_pretrain.py.",
    )
    parser.add_argument("--backend", default="triton", choices=("triton", "cuda"),
                        help="which miniops RMSNorm to patch in (default: triton, "
                             "same as apply([\"rmsnorm\"]))")
    parser.add_argument("--eager", action="store_true",
                        help="do not patch anything — a baseline run through the same wrapper")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="truncate the dataset so one epoch is roughly this many steps")
    parser.add_argument("--save-weight", default="pretrain_miniops",
                        help="checkpoint prefix (default: pretrain_miniops, so a smoke run "
                             "never overwrites checkpoints/pretrain_768.pth)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved command and patch state, then exit")
    our, forwarded = parser.parse_known_args(argv)

    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    if our.eager:
        state = apply([]) if not our.dry_run else _env_patch_state("eager")
    else:
        # ``apply`` imports MiniMind's model module, which needs transformers.
        # --dry-run is documented as "resolve and print, then exit", so it must
        # not require the model (or a GPU, or the dataset) to be importable.
        state = apply(["rmsnorm", f"backend={our.backend}"]) if not our.dry_run else _env_patch_state(our.backend)

    # Trainer flags this wrapper sets a safer default for.  A flag the caller
    # passed explicitly always wins.
    def has(flag: str) -> bool:
        return any(a == flag or a.startswith(flag + "=") for a in forwarded)

    trainer_args: list[str] = []
    if not has("--save_weight"):
        trainer_args += ["--save_weight", our.save_weight]
    if not has("--num_workers"):
        trainer_args += ["--num_workers", "0"]
    if not has("--log_interval"):
        trainer_args += ["--log_interval", "10"]
    if not has("--save_dir"):
        trainer_args += ["--save_dir", str(_env.MINIMIND_ROOT / "out")]

    tmpdir = None
    if our.max_steps:
        # The trainer's batch_size default is 32; respect an explicit override.
        batch = 32
        for a in forwarded:
            if a.startswith("--batch_size="):
                batch = int(a.split("=", 1)[1])
        for i, a in enumerate(forwarded):
            if a == "--batch_size" and i + 1 < len(forwarded):
                batch = int(forwarded[i + 1])
        rows = our.max_steps * batch
        if our.dry_run:
            trunc_desc = f"<first {rows} rows of the pretraining set>"
        else:
            tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="miniops-train-"))
            src = _env.MINIMIND_ROOT / "dataset" / "pretrain_t2t_mini.jsonl"
            trunc_desc = str(_truncate_dataset(src, rows, tmpdir))
        if not has("--data_path"):
            trainer_args += ["--data_path", trunc_desc]
        print(f"[miniops] dataset truncated to {rows} rows ({our.max_steps} steps × batch {batch})")

    cmd = [sys.executable, "-m", TRAINER, *trainer_args, *forwarded]
    print(f"[miniops] patch: {'eager (no patch)' if our.eager else state}")
    print(f"[miniops] trainer: {' '.join(cmd)}")
    if our.dry_run:
        return 0

    # train_pretrain.py reads sys.argv; give it exactly the trainer's arguments.
    sys.argv = [f"-m {TRAINER}", *trainer_args, *forwarded]
    # The trainer resolves the tokenizer, dataset and checkpoint directories
    # against the CWD ('../model', '../dataset/...'), which is how it is meant
    # to be launched ("cd trainer && python train_pretrain.py").  Run from
    # there rather than rewriting paths the trainer owns.
    trainer_cwd = _env.MINIMIND_ROOT / "trainer"
    previous_cwd = pathlib.Path.cwd()
    os.chdir(trainer_cwd)
    try:
        runpy.run_module(TRAINER, run_name="__main__")
    finally:
        os.chdir(previous_cwd)
        if not our.eager:
            apply([])  # leave the process as we found it
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
