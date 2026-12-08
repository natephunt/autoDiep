#!/usr/bin/env python3
"""Graph training progress from a run's metrics.csv.

    ./venv/bin/python -m rl.plot                          # latest run, saves PNG
    ./venv/bin/python -m rl.plot --run checkpoints/2026-09-23_14-32-05
    ./venv/bin/python -m rl.plot --watch                  # live-updating window
"""

import argparse
import csv
import math
import os

from .checkpoint_utils import resolve_metrics_path

PANELS = [
    ("avg_return", "Episode return (avg, last 200)", None),
    ("win_rate", "Win rate (self-play: tautologically ~50%)", None),
    ("avg_length", "Episode length (steps)", None),
    ("avg_damage_dealt|avg_damage_taken", "Damage dealt vs. taken", ["dealt", "taken"]),
    ("accuracy", "Shot accuracy", None),
    ("explained_variance", "Value fn explained variance", None),
    ("policy_loss|value_loss", "Policy / value loss", ["policy", "value"]),
    ("entropy", "Policy entropy", None),
    ("entropy_coef", "Entropy coef (decay schedule)", None),
    ("approx_kl|clip_fraction", "Approx. KL / clip fraction", ["KL", "clip frac"]),
    ("eval_win_rate_vs_scripted", "Win rate vs. scripted bot (held-out eval)", None),
]

# --separate-networks writes blue_/red_-prefixed columns instead (two
# independent networks, so every metric can genuinely differ between them -
# unlike shared-weight self-play, win_rate/avg_return are NOT tautological
# here). Auto-selected by column sniffing in main().
TWO_PLAYER_PANELS = [
    ("eval_win_rate_vs_scripted", "Win rate vs. scripted bot (held-out eval)", ["blue", "red"]),
    ("avg_return", "Episode return (avg, last 200)", ["blue", "red"]),
    ("win_rate", "Win rate (blue vs. red, mirrored matches)", ["blue", "red"]),
    ("avg_length", "Episode length (steps)", None),
    ("avg_damage_dealt", "Damage dealt per episode", ["blue", "red"]),
    ("accuracy", "Shot accuracy", ["blue", "red"]),
    ("explained_variance", "Value fn explained variance", ["blue", "red"]),
    ("entropy", "Policy entropy", ["blue", "red"]),
    ("entropy_coef", "Entropy coef (decay schedule)", None),
    ("approx_kl", "Approx. KL", ["blue", "red"]),
    ("clip_fraction", "Clip fraction", ["blue", "red"]),
]
NCOLS = 3


def detect_panels(rows):
    if rows and any(k.startswith("blue_") for k in rows[0]):
        return TWO_PLAYER_PANELS, True
    return PANELS, False


def read_metrics(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    parsed[k] = float("nan")
            rows.append(parsed)
    return rows


def _series(rows, key):
    """(x, y) pairs with NaN/missing values dropped - handles both sparse
    columns (e.g. eval_win_rate_vs_scripted, only populated every N
    rollouts) and metrics.csv files from before a column existed."""
    xs, ys = [], []
    for r in rows:
        y = r.get(key, float("nan"))
        if y == y:  # NaN != NaN
            xs.append(r["timesteps"])
            ys.append(y)
    return xs, ys


def draw(fig, axes, rows, run_name, panels, two_player):
    for ax, (key, title, legend) in zip(axes, panels):
        ax.clear()
        if two_player and legend is not None and "|" not in key:
            # legend is ["blue", "red"]: plot f"blue_{key}" and f"red_{key}"
            keys, labels = [f"{side}_{key}" for side in ("blue", "red")], legend
        elif "|" in key:
            keys, labels = key.split("|"), legend
        else:
            keys, labels = [key], None

        any_points = False
        for k, i in zip(keys, range(len(keys))):
            xs, ys = _series(rows, k)
            any_points = any_points or bool(xs)
            marker = "o" if len(xs) < 60 else None
            ax.plot(xs, ys, label=(labels[i] if labels else None), marker=marker, markersize=3)
        if labels and any_points:
            ax.legend(fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[len(panels):]:
        ax.axis("off")
    for ax in axes[max(0, len(panels) - NCOLS):len(panels)]:
        ax.set_xlabel("timesteps")
    fig.suptitle(run_name, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, default="checkpoints",
                         help="a metrics.csv file, a run folder, or the checkpoints root "
                              "(uses the most recent run)")
    parser.add_argument("--out", type=str, default=None,
                         help="output PNG path (default: <run_dir>/progress.png, or "
                              "progress_two_player.png for a --separate-networks run - "
                              "never the same default file for both, since one run "
                              "folder can hold both kinds of history)")
    parser.add_argument("--watch", action="store_true",
                         help="keep a window open, redrawing every --interval seconds "
                              "as the run's metrics.csv grows")
    parser.add_argument("--interval", type=float, default=5.0)
    args = parser.parse_args()

    metrics_path = resolve_metrics_path(args.run)
    run_dir = os.path.dirname(metrics_path)
    # metrics.csv -> progress.png, metrics_two_player.csv -> progress_two_player.png:
    # derived from the metrics filename so the two schemas can never collide on
    # one default output file the way they collided on metrics.csv itself before
    # open_metrics_csv learned to refuse incompatible migrations.
    metrics_basename = os.path.basename(metrics_path)
    suffix = metrics_basename[len("metrics"):-len(".csv")]
    out_path = args.out or os.path.join(run_dir, f"progress{suffix}.png")

    run_name = os.path.basename(run_dir)
    rows = read_metrics(metrics_path)
    if not rows:
        print(f"{metrics_path} has no rows yet - run some training first.")
        return
    panels, two_player = detect_panels(rows)
    if two_player:
        print("Detected two-network (--separate-networks) metrics schema.")

    import matplotlib
    if not args.watch:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nrows = math.ceil(len(panels) / NCOLS)
    fig, axes = plt.subplots(nrows, NCOLS, figsize=(13, 3 * nrows))
    axes = axes.flatten()

    draw(fig, axes, rows, run_name, panels, two_player)

    if not args.watch:
        fig.savefig(out_path, dpi=120)
        print(f"Saved -> {out_path}")
        return

    plt.ion()
    plt.show()
    try:
        while True:
            plt.pause(args.interval)
            rows = read_metrics(metrics_path)
            if rows:
                draw(fig, axes, rows, run_name, panels, two_player)
    except KeyboardInterrupt:
        pass
    fig.savefig(out_path, dpi=120)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
