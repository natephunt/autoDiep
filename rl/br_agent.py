"""Trained-policy controller for the playable game (game/game.py): drives
any set of tanks with a BRPolicy checkpoint, deciding every ACTION_REPEAT
frames exactly like training (rl/br_env.py)."""

import os

import numpy as np
import torch

from .br_env import ACTION_REPEAT, action_to_control, build_obs
from .br_policy import BRPolicy, actions_to_array, policy_from_state_dict


def latest_br_checkpoint(root="checkpoints"):
    runs = sorted(d for d in os.listdir(root) if d.startswith("br_")
                  and os.path.isfile(os.path.join(root, d, "latest.pt"))) if os.path.isdir(root) else []
    from game.settings import FFA
    ffa_best = os.path.join(root, "best_ffa.pt")      # best FFA experiment (rl/br_pipeline.py)
    if FFA and os.path.isfile(ffa_best):
        return ffa_best
    from game.settings import BR_RULES
    rules_best = os.path.join(root, f"best_{BR_RULES}.pt")   # e.g. best_v2.pt (v2 rules)
    if not FFA and BR_RULES != "v1" and os.path.isfile(rules_best):
        return rules_best
    overall = os.path.join(root, "best.pt")          # best of all experiments (rl/br_pipeline.py)
    if os.path.isfile(overall):
        return overall
    if not runs:
        return None
    best = os.path.join(root, runs[-1], "best.pt")   # the newest run's best
    return best if os.path.isfile(best) else os.path.join(root, runs[-1], "latest.pt")


class PolicyBots:
    def __init__(self, path, deterministic=False):
        ck = torch.load(path, map_location="cpu")
        sd, ck_play_eps = ck["model"], ck.get("play_evolve_eps", 1.0)
        self.net = policy_from_state_dict(sd)
        self.net.eval()
        # Class picks: random unless the checkpoint's run learned to choose
        # (br_train stores play_evolve_eps in every checkpoint).
        self.net.evolve_eps = ck_play_eps
        self.class_path = ck.get("class_path")   # class specialists evolve along their path
        self.deterministic = deterministic

    def reset(self, world, indices):
        self.indices = list(indices)
        for i in self.indices:
            world.set_class_path(i, self.class_path)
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
