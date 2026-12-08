"""Trained-policy controller for the playable game (game/game.py): drives
any set of tanks with a BRPolicy checkpoint, deciding every ACTION_REPEAT
frames exactly like training (rl/br_env.py)."""

import os

import numpy as np
import torch

from .br_env import ACTION_REPEAT, action_to_control, build_obs
from .br_policy import BRPolicy, actions_to_array


def latest_br_checkpoint(root="checkpoints"):
    runs = sorted(d for d in os.listdir(root) if d.startswith("br_")
                  and os.path.isfile(os.path.join(root, d, "latest.pt"))) if os.path.isdir(root) else []
    return os.path.join(root, runs[-1], "latest.pt") if runs else None


class PolicyBots:
    def __init__(self, path, deterministic=False):
        sd = torch.load(path, map_location="cpu")["model"]
        self.net = BRPolicy(hidden=sd["trunk.0.weight"].shape[0])
        self.net.load_state_dict(sd)
        self.net.eval()
        # Classes are assigned at random in training (see br_train
        # --evolve-eps), so bots pick them at random here too.
        self.net.evolve_eps = 1.0
        self.deterministic = deterministic

    def reset(self, world, indices):
        self.indices = list(indices)
        self.frame = 0
        self.actions, self.angles = {}, {}

    def controls(self, world, dt):
        alive = [i for i in self.indices if world.tanks[i].alive]
        if self.frame % ACTION_REPEAT == 0 and alive:
            parts = [build_obs(world, world.tanks[i]) for i in alive]
            obs, tm, ta, um, sm = (np.stack([p[k] for p in parts]) for k in range(5))
            a, _, _ = self.net.act(torch.as_tensor(obs), torch.as_tensor(tm), torch.as_tensor(um),
                                   torch.as_tensor(sm), deterministic=self.deterministic)
            arr = actions_to_array(a)
            for j, i in enumerate(alive):
                self.actions[i], self.angles[i] = arr[j], ta[j]
        first = self.frame % ACTION_REPEAT == 0
        self.frame += 1
        return {i: action_to_control(self.actions[i], self.angles[i], first)
                for i in alive if i in self.actions}
