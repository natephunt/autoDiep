"""Start a class-mode policy from a pre-classes checkpoint (e.g. run 3).

The class layout keeps every pre-classes input, in the same order, at the
start of each block (rl/br_env.py Layout), and only adds new inputs (class
one-hots, weapon features, 4 more bullet slots, 2 more bullet values). So
the old first-layer weights are copied column by column into the wider
layer and every new input gets weight 0: at the start, a Basic tank plays
exactly like the old policy, and training only has to learn what's new.

    ./venv/bin/python -m rl.br_warmstart checkpoints/br_2026-11-23_11-31-05/latest.pt out.pt
"""

import sys

import torch

from .br_env import LAYOUT, N_EVOLVE, Layout
from .br_policy import BRPolicy

FIRST_LAYERS = ("trunk.0.weight", "value_trunk.0.weight")


def column_map(old, new):
    """(old column indices, new column indices) for the inputs both share."""
    src, dst = [], []
    for (name_o, a, n), (name_n, b, m) in zip(old.blocks(), new.blocks()):
        assert name_o == name_n and n == m, (name_o, name_n)
        src += range(a, a + n)
        dst += range(b, b + n)
    return src, dst


def widen(old_sd, old_layout=None, new_layout=None):
    """State dict for a BRPolicy on new_layout, from one on old_layout."""
    old_layout = old_layout or Layout(False)
    new_layout = new_layout or LAYOUT
    hidden = old_sd["trunk.0.weight"].shape[0]
    assert old_sd["trunk.0.weight"].shape[1] == old_layout.dim, "checkpoint isn't the old layout"
    net = BRPolicy(obs_dim=new_layout.dim, hidden=hidden)
    sd = net.state_dict()
    src, dst = column_map(old_layout, new_layout)
    for k, v in old_sd.items():
        if k in FIRST_LAYERS:
            w = torch.zeros_like(sd[k])
            w[:, dst] = v[:, src]
            sd[k] = w
        else:
            assert sd[k].shape == v.shape, k
            sd[k] = v.clone()
    return sd    # heads the old net lacked (evolve) keep their fresh init


def grow_hidden(sd, hidden, seed=0):
    """Dense BRPolicy state dict with `hidden` units per layer instead of its
    own, computing exactly the same function: new units get small random
    input weights but zero weight into every later layer, so they start
    silent and are free to learn."""
    old = sd["trunk.0.weight"].shape[0]
    if hidden <= old:
        return sd
    g = torch.Generator().manual_seed(seed)
    n = hidden - old
    out = dict(sd)
    for tr in ("trunk", "value_trunk"):
        w0, b0 = sd[f"{tr}.0.weight"], sd[f"{tr}.0.bias"]
        out[f"{tr}.0.weight"] = torch.cat([w0, torch.randn(n, w0.shape[1], generator=g) * w0.std()])
        out[f"{tr}.0.bias"] = torch.cat([b0, torch.zeros(n)])
        w2, b2 = sd[f"{tr}.2.weight"], sd[f"{tr}.2.bias"]
        w2 = torch.cat([w2, torch.zeros(old, n)], 1)                     # old units ignore new ones
        w2 = torch.cat([w2, torch.randn(n, hidden, generator=g) * sd[f"{tr}.2.weight"].std()])
        out[f"{tr}.2.weight"], out[f"{tr}.2.bias"] = w2, torch.cat([b2, torch.zeros(n)])
    for k, v in sd.items():          # heads: zero weight from the new units
        if k.endswith(".weight") and not k.startswith(("trunk", "value_trunk")) and v.dim() == 2 \
                and v.shape[1] == old:
            out[k] = torch.cat([v, torch.zeros(v.shape[0], n)], 1)
    return out


def layout_of(dim):
    """The observation layout a first layer with `dim` inputs was trained on."""
    if dim == Layout(False).dim:
        return Layout(False)
    for nc in range(1, LAYOUT.n_classes + 1):
        if Layout(True, nc).dim == dim:
            return Layout(True, nc)
    raise ValueError(f"no known observation layout has {dim} inputs")


def grow_classes(old_sd, old_layout, new_layout=None):
    """State dict for a dense net on new_layout from one trained when fewer
    classes existed. Every input keeps its weights (class one-hots map by
    class id, since new classes are appended); the new classes' one-hot
    columns and class-choice outputs start at 0, so the network acts exactly
    as before on anything it has seen."""
    new_layout = new_layout or LAYOUT
    assert "x_w2" not in old_sd, "per-class networks can't grow classes yet"
    sd = dict(old_sd)
    for k in FIRST_LAYERS:
        v = old_sd[k]
        w = torch.zeros(v.shape[0], new_layout.dim)
        for (na, a, n), (nb, b, m) in zip(old_layout.class_blocks(), new_layout.class_blocks()):
            assert na == nb and (n == m or na.endswith("_cls")), (na, nb)
            w[:, b:b + n] = v[:, a:a + n]
        sd[k] = w
    if "evolve.weight" in old_sd:
        ew, eb = old_sd["evolve.weight"], old_sd["evolve.bias"]
        n_new = N_EVOLVE - ew.shape[0]
        sd["evolve.weight"] = torch.cat([ew, torch.zeros(n_new, ew.shape[1])])
        sd["evolve.bias"] = torch.cat([eb, torch.zeros(n_new)])
    return sd


def load_or_widen(path):
    """Model state dict from `path`, adapted to the current observation
    layout if it was trained on an older one (pre-classes, or fewer classes)."""
    return adapt(torch.load(path, map_location="cpu", weights_only=False)["model"])


def adapt(sd):
    """`sd` adapted to the current observation layout (unchanged if it fits)."""
    if sd["trunk.0.weight"].shape[1] == LAYOUT.dim:
        return sd
    old = layout_of(sd["trunk.0.weight"].shape[1])
    if not old.classes:
        return widen(sd)          # straight to the current layout
    if old.n_classes != LAYOUT.n_classes:
        sd = grow_classes(sd, old)
    return sd


if __name__ == "__main__":
    src_path, out = sys.argv[1], sys.argv[2]
    sd = load_or_widen(src_path)
    torch.save({"model": sd, "timesteps": 0}, out)
    print(f"{src_path} -> {out} ({LAYOUT.dim} inputs)")
