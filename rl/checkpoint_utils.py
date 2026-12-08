"""Shared helpers for saving/loading checkpoints across train.py, watch.py, and
play_full_game.py.

Checkpoints live in per-run folders: checkpoints/<run-name>/latest.pt plus
checkpoints/<run-name>/step_<n>.pt snapshots. `run_name` is a timestamp
("2026-09-23_14-32-05") assigned once when a run starts; resuming a run
reuses that same folder (and therefore the same run name) instead of
minting a new one, so all of one training run's history stays together.
"""

import csv
import os
import time

import torch

RUN_NAME_FORMAT = "%Y-%m-%d_%H-%M-%S"


def new_run_name():
    return time.strftime(RUN_NAME_FORMAT)


def open_metrics_csv(path, fieldnames):
    """Open a run's metrics.csv for appending, migrating it in place first if
    its header doesn't match `fieldnames` (e.g. a diagnostic column - like
    eval_win_rate_vs_scripted for --self-play - was added after this run
    already had data). Without this, appending rows with more columns than
    the file's existing header silently misaligns every field: csv.DictReader
    has no way to know the new columns' names, so it buckets their values
    under a hidden restkey instead of the field you asked for. Migrating
    rewrites old rows under the new header, backfilling missing columns
    blank, so everything reads back under the right name.

    Only ever migrates an ADDITIVE change (every existing column name still
    appears in `fieldnames`) - a genuinely different schema (e.g. a run's
    flat columns vs. another mode's blue_/red_-prefixed ones) raises instead
    of guessing, because there is no correct mapping between them and
    silently forcing one together previously destroyed a real run's history.
    Callers with an incompatible schema should use a different metrics
    filename for that mode, not migrate into this one.

    Never truncates the original file up front: the rewrite is built
    completely in a temp file first and only swapped in (os.replace, atomic
    on POSIX) once it has fully and successfully written, so a crash
    mid-migration can't leave the file half-written like the direct-write
    version of this function once did.
    """
    if not os.path.isfile(path):
        f = open(path, "a", newline="")
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        return f, writer

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        existing_fields = reader.fieldnames or []
        needs_migration = existing_fields != fieldnames
        rows = list(reader) if needs_migration else None

    if needs_migration:
        incompatible = [f for f in existing_fields if f not in fieldnames]
        if incompatible:
            raise ValueError(
                f"{path} has columns that don't exist in the new schema: {incompatible}. "
                "This looks like a different metrics format (e.g. a different training "
                "mode), not an additive change - refusing to guess a mapping and "
                "possibly destroy data. Use a different metrics filename for this mode."
            )
        print(f"Migrating {path}: columns changed since this run started "
              f"({len(existing_fields)} -> {len(fieldnames)} columns); backfilling old rows.")
        tmp_path = path + ".migrating.tmp"
        with open(tmp_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)  # DictWriter blanks any field missing from `row`
        os.replace(tmp_path, path)  # atomic - only now does the rewrite become visible

    f = open(path, "a", newline="")
    return f, csv.DictWriter(f, fieldnames=fieldnames)


def _resolve(path, filename):
    """A direct file, a single run directory (uses <run>/<filename>), or a
    checkpoints root containing many run directories (uses the most recent
    run's <filename>) - shared by resolve_checkpoint_path and
    resolve_metrics_path, which just plug in "latest.pt" / "metrics.csv"."""
    if not os.path.isdir(path):
        return path

    direct = os.path.join(path, filename)
    if os.path.isfile(direct):
        return direct

    run_dirs = sorted(
        (d for d in os.listdir(path) if os.path.isfile(os.path.join(path, d, filename))),
        reverse=True,  # timestamp-named folders sort chronologically as strings
    )
    if not run_dirs:
        raise FileNotFoundError(f"No run with a {filename} found under {path}")
    return os.path.join(path, run_dirs[0], filename)


def resolve_checkpoint_path(path, name="latest"):
    """`name` picks which checkpoint file within a run folder: "latest" (the
    default, single-network case) looks for latest.pt; a two-network run
    uses name="blue" / name="red" to find blue.pt / red.pt alongside it."""
    return _resolve(path, f"{name}.pt")


METRICS_FILENAMES = ("metrics.csv", "metrics_two_player.csv")


def resolve_metrics_path(path):
    """Like resolve_checkpoint_path, but a run can have EITHER metrics.csv
    (single-network mode) or metrics_two_player.csv (--separate-networks),
    or both if it went through both training modes - picks whichever was
    written to most recently."""
    if not os.path.isdir(path):
        return path

    direct = [os.path.join(path, fn) for fn in METRICS_FILENAMES
              if os.path.isfile(os.path.join(path, fn))]
    if direct:
        return max(direct, key=os.path.getmtime)

    all_candidates = [
        os.path.join(path, d, fn)
        for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))
        for fn in METRICS_FILENAMES if os.path.isfile(os.path.join(path, d, fn))
    ]
    if not all_candidates:
        raise FileNotFoundError(f"No {' or '.join(METRICS_FILENAMES)} found under {path}")
    return max(all_candidates, key=os.path.getmtime)


def save_checkpoint(net, optimizer, timesteps, run_dir, obs_dim, core_obs_only, name="latest"):
    """`name="latest"` (default) writes latest.pt + step_<n>.pt, exactly as a
    single-network run always has. Any other name (e.g. "blue"/"red") writes
    <name>.pt + step_<n>_<name>.pt instead, so two independently-trained
    networks can each keep their own full history side by side in the same
    run folder without clobbering each other."""
    os.makedirs(run_dir, exist_ok=True)
    payload = {
        "model": net.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "timesteps": timesteps,
        "obs_dim": obs_dim,
        "core_obs_only": core_obs_only,
    }
    path = os.path.join(run_dir, f"{name}.pt")
    torch.save(payload, path)
    suffix = "" if name == "latest" else f"_{name}"
    stamped = os.path.join(run_dir, f"step_{timesteps}{suffix}.pt")
    torch.save(payload, stamped)
    print(f"Saved checkpoint -> {path} (and {stamped})")


def load_checkpoint(path, device, name="latest"):
    path = resolve_checkpoint_path(path, name=name)
    return torch.load(path, map_location=device), path


def load_flexible(net, state_dict, source_label=""):
    """Load a state_dict into net, tolerating architecture drift: any
    parameter whose name or shape no longer matches is left at its freshly
    initialized value instead of raising. Prints what got skipped so you know
    those parts (e.g. a newly-added head) are un-pretrained rather than
    silently guessing wrong. Returns True iff every parameter matched exactly
    (nothing skipped or left fresh) - callers should treat that as the only
    safe case to also load optimizer state (see the RuntimeError note below).

    Use this whenever a checkpoint might predate an architecture change -
    a strict net.load_state_dict(...) hard-crashes the moment a single
    parameter's name or shape drifts, which throws away every layer that
    *did* transfer over cleanly.

    Note: don't rely on wrapping optimizer.load_state_dict(...) in a
    try/except to catch a similar shape mismatch there - Adam's
    load_state_dict happily accepts stale momentum buffers of the wrong
    shape (it does no validation), and the RuntimeError only surfaces later,
    inside the *first* optimizer.step() call, by which point it's a crash
    mid-training rather than a caught, reported condition at startup. Check
    this return value first instead.
    """
    current = net.state_dict()
    compatible = {}
    skipped = []
    for key, tensor in state_dict.items():
        if key not in current:
            skipped.append(f"{key} (no longer exists in this architecture)")
        elif tensor.shape != current[key].shape:
            skipped.append(f"{key} (shape {tuple(tensor.shape)} -> {tuple(current[key].shape)})")
        else:
            compatible[key] = tensor

    fresh = [k for k in current if k not in compatible]

    current.update(compatible)
    net.load_state_dict(current)

    label = f" from {source_label}" if source_label else ""
    if not skipped and not fresh:
        print(f"Loaded checkpoint{label}: fully compatible architecture.")
        return True

    print(f"Loaded checkpoint{label} with partial architecture match:")
    for s in skipped:
        print(f"  skipped (old checkpoint only): {s}")
    for f in fresh:
        print(f"  left at fresh init (new in this architecture): {f}")
    return False
