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

from .br_env import LAYOUT, Layout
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


def load_or_widen(path):
    """Model state dict from `path`, widened if it's a pre-classes net."""
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    if sd["trunk.0.weight"].shape[1] != LAYOUT.dim:
        sd = widen(sd)
    return sd


if __name__ == "__main__":
    src_path, out = sys.argv[1], sys.argv[2]
    sd = load_or_widen(src_path)
    torch.save({"model": sd, "timesteps": 0}, out)
    print(f"{src_path} -> {out} ({LAYOUT.dim} inputs)")
