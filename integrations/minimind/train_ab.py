"""Train the same model twice — once eager, once with RMSNorm patched — and time it.

This is the end-to-end number: the trainer's own loop, the real dataset, the
real optimizer and LR schedule, two runs that differ only in which ``RMSNorm``
forward executes.

    python integrations/minimind/train_ab.py --steps 2500 --rounds 2

Measurement rules, carried over from ``bench_ab.py``:

* **Interleaved, order reversed each round.** Sequential A-then-B on this card
  books clock drift as a speedup.
* **Startup is measured once and subtracted.** A run pays Python import, CUDA
  init, the 1.2 GB dataset tokenization and the model build before the first
  step; that cost is identical for both arms and would otherwise dilute the
  ratio. Both the raw and startup-subtracted numbers are reported.
* **The constant tail is reported, not hidden.** The trainer always saves a
  checkpoint on its last step; it lands in both arms' wall time and makes the
  speedup *conservative*.

Both arms get the same seed, the same truncated dataset, the same LR schedule
and ``--epochs 1``, so the only difference is the operator.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from integrations.minimind import _env  # noqa: E402

ARMS = ("eager", "patched")


def _run(steps: int, arm: str, backend: str, batch: int, accum: int, seed: int,
         save_weight: str, log_interval: int) -> dict:
    cmd = [sys.executable, str(pathlib.Path(__file__).parent / "train.py")]
    if arm == "eager":
        cmd += ["--eager"]
    else:
        cmd += ["--backend", backend]
    cmd += ["--max-steps", str(steps), "--save-weight", save_weight, "--"]
    cmd += ["--epochs", "1", "--batch_size", str(batch),
            "--accumulation_steps", str(accum), "--seed", str(seed),
            "--log_interval", str(log_interval)]

    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    wall = time.perf_counter() - start
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise SystemExit(f"{arm} run failed (exit {proc.returncode}):\n{tail}")

    losses = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(
        r"Epoch:\[[^\]]*\]\((\d+)/\d+\), loss: ([\d.]+)", proc.stdout)]
    return {"arm": arm, "wall_s": wall, "losses": losses, "steps": steps}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", type=int, default=2500, help="micro-steps per run")
    p.add_argument("--rounds", type=int, default=2, help="interleaved pairs (≥2)")
    p.add_argument("--backend", default="cuda", choices=("cuda", "triton"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--write", default=None, help="write the markdown table here")
    args = p.parse_args(argv)
    if args.rounds < 2:
        raise SystemExit("need at least 2 rounds to separate the arms from clock drift")

    log_interval = max(1, args.steps // 10)

    print(f"[train_ab] {args.steps} micro-steps/cell, batch {args.batch_size} × accum "
          f"{args.accum}, seed {args.seed}, {args.rounds} interleaved rounds", flush=True)

    # Startup: one trivially short run, so the fixed cost can be subtracted.
    boot = _run(1, "eager", args.backend, args.batch_size, args.accum, args.seed,
                "_startup_probe", 1)
    startup = boot["wall_s"]
    print(f"[train_ab] measured startup (import + data + model): {startup:.1f} s", flush=True)

    samples: dict[str, list[dict]] = {a: [] for a in ARMS}
    for rnd in range(args.rounds):
        order = ARMS if rnd % 2 == 0 else tuple(reversed(ARMS))
        for arm in order:
            save_weight = f"train_ab_{arm}_{rnd}"
            r = _run(args.steps, arm, args.backend, args.batch_size, args.accum,
                     args.seed, save_weight, log_interval)
            samples[arm].append(r)
            final = f"{r['losses'][-1][1]:.4f}" if r["losses"] else "n/a"
            print(f"  round {rnd + 1}/{args.rounds}  {arm:8s} {r['wall_s']:7.1f} s  "
                  f"final loss {final}", flush=True)

    stats = {}
    for arm in ARMS:
        walls = [r["wall_s"] for r in samples[arm]]
        train = [w - startup for w in walls]
        mean_wall = statistics.fmean(walls)
        mean_train = statistics.fmean(train)
        sd = statistics.stdev(train) if len(train) > 1 else 0.0
        stats[arm] = {
            "wall": mean_wall,
            "train": mean_train,
            "per_step_ms": 1000 * mean_train / args.steps,
            "cv_pct": 100 * sd / mean_train if mean_train else 0.0,
            "losses": samples[arm][0]["losses"],
        }

    base, ours = stats["eager"], stats["patched"]
    speedup_train = base["train"] / ours["train"]
    speedup_wall = base["wall"] / ours["wall"]

    # The per-arm CV is inflated by a monotone drift: over a 15-minute run this
    # card gets steadily faster (thermal/clock settling), so round 3 is faster
    # than round 1 for *both* arms.  Round 1 and round 3 are opposite arms under
    # the interleaving, so the drift partly cancels in a per-round ratio and
    # does not cancel in a per-arm mean.  The paired ratio is therefore the
    # statistic to trust — the per-arm CVs are reported so the drift is visible,
    # not as the uncertainty on the speedup.
    paired = [
        (e["wall_s"] - startup) / (o["wall_s"] - startup)
        for e, o in zip(samples["eager"], samples["patched"])
    ]
    paired_mean = statistics.fmean(paired)
    paired_sd = statistics.stdev(paired) if len(paired) > 1 else 0.0

    steps_per_epoch = 39_695  # 1,270,238 rows / 32, the trainer's own count
    lines = [
        f"MiniMind 8L-768H · RTX 3070 · bf16 · batch {args.batch_size} × accum {args.accum}"
        f" · seq 340 · seed {args.seed} · {args.steps} micro-steps/run"
        f" · {args.rounds} interleaved rounds",
        "",
        "| arm | wall clock s | training s | ms/micro-step | speedup | final loss |",
        "|---|---:|---:|---:|---:|---:|",
        f"| eager | {base['wall']:.1f} | {base['train']:.1f} | {base['per_step_ms']:.1f} "
        f"| 1.00× | {base['losses'][-1][1]:.4f} |",
        f"| + miniops RMSNorm ({args.backend}) | {ours['wall']:.1f} | {ours['train']:.1f} "
        f"| {ours['per_step_ms']:.1f} | **{speedup_train:.2f}×** | {ours['losses'][-1][1]:.4f} |",
        "",
        f"Training-loop speedup **{speedup_train:.2f}×** on the arm means "
        f"({100 * (1 - 1 / speedup_train):.1f}% less time); "
        f"wall-clock speedup {speedup_wall:.2f}× (startup {startup:.1f} s is identical in both).",
        f"**Paired per-round speedup {paired_mean:.2f}× ± {paired_sd:.2f}** "
        f"(rounds {', '.join(f'{x:.2f}×' for x in paired)}) — this is the number to quote.",
        f"Per-arm CV: eager {base['cv_pct']:.2f}%, patched {ours['cv_pct']:.2f}%. These are larger "
        f"than the spread of the ratio because both arms drift the same way over a long run "
        f"(clock/thermal settling); the interleaving is what removes it.",
        f"Loss: final {base['losses'][-1][1]:.4f} (eager) vs {ours['losses'][-1][1]:.4f} "
        f"(patched), |Δ| {abs(base['losses'][-1][1] - ours['losses'][-1][1]):.4f}.",
    ]
    lines += [
        f"Extrapolated to one full official epoch ({steps_per_epoch} micro-steps): "
        f"{base['per_step_ms'] * steps_per_epoch / 1000 / 60:.0f} min eager vs "
        f"{ours['per_step_ms'] * steps_per_epoch / 1000 / 60:.0f} min patched.",
    ]

    # Loss curves side by side at matched steps.
    bl, ol = base["losses"], ours["losses"]
    if bl and ol:
        lines += ["", "| step | eager loss | patched loss | Δ |", "|---:|---:|---:|---:|"]
        for (s1, l1), (_, l2) in zip(bl, ol):
            lines.append(f"| {s1} | {l1:.4f} | {l2:.4f} | {abs(l1 - l2):.4f} |")

    table = "\n".join(lines)
    print("\n" + table)
    if args.write:
        path = pathlib.Path(args.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "<!-- generated by python integrations/minimind/train_ab.py; "
            "re-run on your own hardware -->\n\n" + table + "\n"
        )
        print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
