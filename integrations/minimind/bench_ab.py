"""Alternating A/B benchmark: MiniMind's eager norm vs miniops' kernels.

What it measures, and why each choice:

* **The loop is the trainer's loop**, not a synthetic one.  A micro-step is
  ``forward + backward``; the optimizer steps every ``accumulation_steps``
  micro-steps, as in ``train_pretrain.py``.  ``ms/step`` below is *per
  micro-step*, the unit the 146.67 baseline was reported in, and it is labelled
  that way everywhere so a 32×8 number is never compared to a 16×1 number.
* **Alternating, not sequential** (§5.3).  This card idles at 210 MHz and boosts
  per burst; runs are interleaved round by round and the arm order is reversed
  on odd rounds so neither arm systematically gets the boost.
* **Kernel counts and device time from the CUDA activity stream**, measured in a
  separate profiling pass *after* every wall-clock run, because attaching the
  profiler installs hooks that inflate later timings (§5.3).
* **Identical weights and identical batches for every arm.**  Each arm run
  re-seeds and rebuilds the model from the same seed; the batch list is built
  once.  Without that, arms diverge in data and the difference stops being a
  measurement of the norm.

    python integrations/minimind/bench_ab.py                    # both presets
    python integrations/minimind/bench_ab.py --preset doc --rounds 6
    python integrations/minimind/bench_ab.py --write docs/integration_ab.md
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from integrations.minimind import _env  # noqa: E402

_env.reexec_in_minimind_interpreter()

import torch  # noqa: E402

from integrations.minimind.patch import apply  # noqa: E402

ARMS = [
    ("baseline", []),                    # eager RMSNorm
    ("rmsnorm-cuda", ["rmsnorm", "backend=cuda"]),
    ("rmsnorm-triton", ["rmsnorm", "backend=triton"]),
]


def _run_micro_steps(model, batches, optimizer, accumulation: int) -> None:
    """One arm's timed region: the trainer's inner loop, verbatim.

    No ``GradScaler``: bf16 does not need loss scaling (it has fp32's exponent
    range), and with ``enabled=False`` it only added Python overhead plus a
    deprecation warning — the same amount on every arm, so the A/B ratio is
    unaffected, but it inflates all three arms' wall clock.
    """
    for i, (ids, labels) in enumerate(batches, start=1):
        ids, labels = ids.cuda(), labels.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(ids, labels=labels).loss / accumulation
        loss.backward()
        if i % accumulation == 0 or i == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)


def _time_arm(cfg, specs, seed: int, batches, batch_size: int | None = None) -> float:
    """Wall-clock ms per micro-step for one arm, after a warm-up."""
    _env.ensure_paths()
    apply(specs)
    model, _ = _env.build_model(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    warmup = _env.build_batches(cfg, seed, steps=3, batch_size=batch_size)[:3]
    _run_micro_steps(model, warmup, optimizer, cfg["accumulation_steps"])
    # Warm-up covers *compile* as well: an autotuning Triton kernel compiles on
    # its first call, and a `cache=''` kernel recompiles on its first call with
    # new pointers, so a model whose buffers move after warm-up would book that
    # one-off in the timed region (measured: one Triton arm at 111.9 ms against
    # 98.8–99.0 in the other three rounds).  A second synchronized pass makes
    # that impossible.
    _run_micro_steps(model, warmup, optimizer, cfg["accumulation_steps"])
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    _run_micro_steps(model, batches, optimizer, cfg["accumulation_steps"])
    end.record()
    torch.cuda.synchronize()
    apply([])
    del model, optimizer
    torch.cuda.empty_cache()
    return start.elapsed_time(end) / len(batches)


def _profile_arm(cfg, specs, seed: int, batches, batch_size: int | None = None) -> dict:
    """Kernel launches and device time per micro-step, from the activity stream."""
    from torch.profiler import ProfilerActivity, profile

    _env.ensure_paths()
    apply(specs)
    model, _ = _env.build_model(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    _run_micro_steps(model, batches[:2], optimizer, cfg["accumulation_steps"])
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _run_micro_steps(model, batches, optimizer, cfg["accumulation_steps"])
        torch.cuda.synchronize()

    events = [e for e in prof.key_averages() if e.self_device_time_total]
    kernels = sum(e.count for e in events)
    device_ms = sum(e.self_device_time_total for e in events) / 1e3
    # A step's kernel count is dominated by launches; the few Python-side
    # memcpys the eager path emits (``.type_as``) are included on purpose —
    # they are exactly what the fused kernel removes.
    apply([])
    del model, optimizer
    torch.cuda.empty_cache()
    return {"kernels_per_step": kernels / len(batches), "device_ms_per_step": device_ms / len(batches)}


def _loss_trajectory(cfg, specs, seed: int, batches) -> list[float]:
    """Loss at each micro-step, parameters held fixed between steps.

    Forward only, under ``no_grad``: the point is that the *same* weights and
    the *same* batches give the *same* loss on both arms, so the only variable
    is the norm.  A training run would update the weights and both arms would
    diverge for reasons that have nothing to do with the kernel.
    """
    _env.ensure_paths()
    apply(specs)
    model, _ = _env.build_model(seed)
    losses = []
    with torch.no_grad():
        for ids, labels in batches:
            ids, labels = ids.cuda(), labels.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses.append(model(ids, labels=labels).loss.item())
    apply([])
    del model
    torch.cuda.empty_cache()
    return losses


def bench_preset(name: str, rounds: int, steps: int, loss_steps: int, seed: int,
                 batch_size: int | None = None) -> dict:
    cfg = _env.preset(name)
    bs = cfg["batch_size"] if batch_size is None else batch_size
    batches = _env.build_batches(cfg, seed, steps=steps, batch_size=bs)
    losses_batches = _env.build_batches(cfg, seed, steps=loss_steps, batch_size=bs)

    print(f"\n== preset {name}: batch {bs} × accum "
          f"{cfg['accumulation_steps']} × seq {cfg['seq_len']}, {rounds} alternating rounds "
          f"× {steps} micro-steps")
    samples: dict[str, list[float]] = {arm: [] for arm, _ in ARMS}
    for rnd in range(rounds):
        order = ARMS if rnd % 2 == 0 else list(reversed(ARMS))
        for arm, specs in order:
            ms = _time_arm(cfg, specs, seed, batches, batch_size=bs)
            samples[arm].append(ms)
            print(f"   round {rnd + 1}/{rounds}  {arm:16s} {ms:8.3f} ms/micro-step")

    stats = {}
    for arm, values in samples.items():
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        stats[arm] = {"mean_ms": mean, "sd_ms": sd, "cv_pct": 100 * sd / mean, "rounds": values}

    base = stats["baseline"]["mean_ms"]
    for arm in stats:
        stats[arm]["vs_baseline"] = base / stats[arm]["mean_ms"]

    # Profiling and loss runs come after every wall-clock measurement.
    for arm, specs in ARMS:
        stats[arm].update(_profile_arm(cfg, specs, seed, batches, batch_size=bs))
        stats[arm]["losses"] = _loss_trajectory(cfg, specs, seed, losses_batches)

    return {"preset": name, "config": cfg, "batch_size": bs, "rounds": rounds, "steps": steps,
            "loss_steps": loss_steps, "seed": seed, "arms": stats}


def _table(result: dict) -> str:
    cfg = result["config"]
    arms = result["arms"]
    base = arms["baseline"]
    lines = [
        f"MiniMind 8L-768H · RTX 3070 · bf16 · batch {result.get('batch_size', cfg['batch_size'])} × "
        f"accum {cfg['accumulation_steps']} × seq {cfg['seq_len']} · "
        f"{result['rounds']} alternating rounds × {result['steps']} micro-steps",
        "",
        "配置                     ms/step   ±CV      kernel/step   vs 基线   loss@1    loss@50   loss@100",
        "─" * 100,
    ]
    labels = {"baseline": "baseline (eager)", "rmsnorm-cuda": "+ miniops RMSNorm (CUDA)",
              "rmsnorm-triton": "+ miniops RMSNorm (Triton)"}
    for arm, _ in ARMS:
        s = arms[arm]
        losses = s["losses"]
        def at(i):
            return f"{losses[i]:.4f}" if i < len(losses) else "—"
        lines.append(
            f"{labels[arm]:24s} {s['mean_ms']:8.2f}  {s['cv_pct']:5.2f}%   "
            f"{s['kernels_per_step']:10.0f}   {s['vs_baseline']:6.2f}×   "
            f"{at(0):>8s}  {at(min(49, len(losses) - 1)):>8s}  {at(min(99, len(losses) - 1)):>8s}"
        )
    d = arms["rmsnorm-cuda"]
    delta_k = base["kernels_per_step"] - d["kernels_per_step"]
    delta_ms = base["mean_ms"] - d["mean_ms"]
    lines += [
        "",
        f"CUDA backend: {delta_ms:+.2f} ms/micro-step ({100 * delta_ms / base['mean_ms']:+.2f}%), "
        f"{delta_k:+.0f} kernels/micro-step.",
        f"Device time: eager {base['device_ms_per_step']:.2f} ms, "
        f"patched {d['device_ms_per_step']:.2f} ms "
        f"(gap to wall clock = Python enqueue + allocator).",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", action="append", default=None,
                        choices=[*sorted(_env.PRESETS), "all"])
    parser.add_argument("--rounds", type=int, default=4, help="alternating rounds (≥4)")
    parser.add_argument("--steps", type=int, default=12, help="micro-steps timed per arm per round")
    parser.add_argument("--loss-steps", type=int, default=100, help="micro-steps in the loss run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="override the preset's batch; the trainer's 32 does not fit "
                             "the backward graph on an 8 GB card (see README)")
    parser.add_argument("--write", type=str, default=None,
                        help="write the markdown tables here")
    parser.add_argument("--json", type=str, default=None, help="write raw results here")
    args = parser.parse_args(argv)

    presets = args.preset or ["doc"]
    if "all" in presets:
        presets = sorted(_env.PRESETS)
    if args.rounds < 4:
        raise SystemExit("the issue requires at least 4 alternating rounds")

    def run_one(p):
        try:
            return bench_preset(p, args.rounds, args.steps, args.loss_steps, args.seed,
                                batch_size=args.batch_size)
        except torch.OutOfMemoryError:
            msg = (
                f"preset {p!r} does not fit this 8 GB card with batch {args.batch_size or _env.PRESETS[p]['batch_size']}: "
                "the backward graph plus AdamW does not leave room for the 5440×6400 logits."
            )
            print(f"\nSKIP: {msg}", file=sys.stderr)
            return None

    results = [r for r in (run_one(p) for p in presets) if r is not None]
    if not results:
        raise SystemExit("no preset fit; try --batch-size 16")
    tables = [_table(r) for r in results]
    for t in tables:
        print("\n" + t + "\n")

    ok = all(a["cv_pct"] < 1.0 for r in results for a in r["arms"].values())
    print("\nVariance check (<1% per arm):", "PASS" if ok else "FAIL — fix the measurement first")

    text = "\n\n".join(tables)
    if args.write:
        path = pathlib.Path(args.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "<!-- generated by python integrations/minimind/bench_ab.py; "
            "re-run on your own hardware -->\n\n" + text + "\n"
        )
        print(f"wrote {path}", file=sys.stderr)
    if args.json:
        path = pathlib.Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2, default=str))
        print(f"wrote {path}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
