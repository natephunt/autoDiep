#!/usr/bin/env python3
"""Short summary of a battle royale training run.

    ./venv/bin/python -m rl.br_status              # newest checkpoints/br_* run
    ./venv/bin/python -m rl.br_status checkpoints/br_2026-11-23_01-08-28
"""

import csv
import json
import math
import os
import sys
import time

from game.settings import MAX_LEVEL

STAT_NAMES = ["Regen", "MaxHP", "Body", "BSpeed", "Pen", "BDmg", "Reload", "Move"]
BARS = "▁▂▃▄▅▆▇█"


def num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def spark(values, lo, hi):
    """Unicode sparkline; lower `lo`..`hi` maps bottom..top."""
    out = ""
    for v in values:
        f = (v - lo) / (hi - lo) if hi != lo else 0.5
        out += BARS[max(0, min(len(BARS) - 1, int(f * (len(BARS) - 1) + 0.5)))]
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt_dur(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def main():
    root = "checkpoints"
    if len(sys.argv) > 1:
        run = sys.argv[1]
    else:
        # The run trained most recently (several experiments share checkpoints/).
        runs = [os.path.join(root, d) for d in os.listdir(root) if d.startswith("br_")
                and os.path.isfile(os.path.join(root, d, "metrics.csv"))]
        if not runs:
            raise SystemExit("No checkpoints/br_* run with a metrics.csv yet.")
        run = max(runs, key=lambda r: os.path.getmtime(os.path.join(r, "metrics.csv")))
    path = os.path.join(run, "metrics.csv")
    with open(path, newline="") as f:
        rows = [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        raise SystemExit(f"{path} has no rows yet - training just started.")
    cfg = {}
    if os.path.isfile(os.path.join(run, "run.json")):
        with open(os.path.join(run, "run.json")) as f:
            cfg = json.load(f)

    last = rows[-1]
    t, fps = last["timesteps"], last["fps"] or 0
    age = time.time() - os.path.getmtime(path)
    state = "RUNNING" if age < 120 else f"STOPPED? (no update for {fmt_dur(age)})"
    if cfg.get("timesteps") and t >= cfg["timesteps"]:
        state = "FINISHED"

    print(f"\n  {os.path.basename(run)}  [{state}]")
    line = f"  steps {t / 1e6:.1f}M"
    if cfg.get("timesteps"):
        target = cfg["timesteps"]
        pct = min(1.0, t / target)
        bar = "█" * int(pct * 20) + "·" * (20 - int(pct * 20))
        line += f" / {target / 1e6:.0f}M  {bar} {pct:.0%}"
        if fps and state == "RUNNING":
            line += f"  ETA {fmt_dur((target - t) / fps)}"
    print(line + f"   ({fps:,.0f} steps/s)")

    evals = [r for r in rows if r.get("eval_place_sto") is not None]
    if evals:
        recent, first = evals[-3:], evals[:3]
        print("\n  vs 9 scripted bots (place: 1 = win, 10 = first out, 5.5 = average)")
        for label, key in (("stochastic", "eval_place_sto"), ("deterministic", "eval_place_det")):
            series = [r[key] for r in evals[-30:]]
            now, then = mean(r[key] for r in recent), mean(r[key] for r in first)
            trend = "better" if now < then - 0.3 else "worse" if now > then + 0.3 else "flat"
            # Inverted sparkline: higher bar = better placement.
            print(f"    {label:<13} place {now:4.1f} (was {then:4.1f}, {trend:<6})  "
                  f"{spark([-x for x in series], -10, -1)}")
        win = mean(r["eval_win_det"] for r in recent)
        lvl = mean(r["eval_level_sto"] for r in recent)
        print(f"    win rate {win:.0%} (det)   level reached {lvl:.1f}  (max {MAX_LEVEL})")

    print("\n  self-play (last 400 tanks)")
    print(f"    match {last['match_len'] or 0:.0f}s   level {last['avg_level'] or 0:.1f}   "
          f"kills {last['avg_kills'] or 0:.2f}   aim spread {math.degrees(last['aim_std'] or 0):.1f}°")
    stats = [last.get(f"stat{i}") or 0 for i in range(8)]
    order = sorted(range(8), key=lambda i: -stats[i])
    print("    build: " + "  ".join(f"{STAT_NAMES[i]} {stats[i]:.1f}" for i in order if stats[i] >= 0.05)
          if sum(stats) > 0.05 else "    build: (no points spent)")

    shares = [(k[4:], last.get(k)) for k in last if k.startswith("cls_") and last.get(k)]
    if shares:
        print("    class (share of tanks, avg place in self-play):")
        for name, share in sorted(shares, key=lambda x: -x[1]):
            place = last.get(f"place_{name}")
            print(f"      {name:<12} {share:4.0%}" + (f"   place {place:4.1f}" if place else ""))

    notes = []
    if evals and lvl is not None and lvl < 7:
        notes.append("not reaching level 7 vs bots - it rarely gets to pick a class")
    if (last["ev"] or 0) < 0.3:
        notes.append(f"value fn weak (explained variance {last['ev']:.2f})")
    if (last["kl"] or 0) > 0.03:
        notes.append(f"large policy updates (kl {last['kl']:.3f}) - may be unstable")
    if notes:
        print("\n  notes: " + "\n         ".join(notes))
    if os.path.isfile(os.path.join(run, "pipeline.json")):
        with open(os.path.join(run, "pipeline.json")) as f:
            from .br_pipeline import table
            print("\n  plan chunks (200 matches vs bots each; rl.br_pipeline):")
            print(table(json.load(f)))
    print()


if __name__ == "__main__":
    main()
