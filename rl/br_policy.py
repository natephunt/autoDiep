"""Policy/value network for the battle royale agent (see rl/br_env.py for
the action and observation layout)."""

import math

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from .br_env import N_EVOLVE, N_TARGETS, N_UPGRADE, OBS_DIM

NEG = -1e9


class BRPolicy(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.value_trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.move_x = nn.Linear(hidden, 3)
        self.move_y = nn.Linear(hidden, 3)
        self.target = nn.Linear(hidden, N_TARGETS)
        self.aim = nn.Linear(hidden, 1)
        self.shoot = nn.Linear(hidden, 2)
        self.upgrade = nn.Linear(hidden, N_UPGRADE)
        self.evolve = nn.Linear(hidden, N_EVOLVE)
        self.value = nn.Linear(hidden, 1)
        # Aim offset std, tanh-bounded to [~0.02, ~0.6] rad (see old network.py).
        self.log_std_min, self.log_std_max = -4.0, -0.5
        frac = (-1.5 - self.log_std_min) / (self.log_std_max - self.log_std_min)
        self.aim_log_std_raw = nn.Parameter(torch.full((1,), math.atanh(frac * 2 - 1)))
        for head in (self.move_x, self.move_y, self.target, self.aim, self.shoot, self.upgrade,
                     self.evolve):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.value.weight, gain=1.0)
        nn.init.zeros_(self.value.bias)
        # Share of class picks made uniformly at random among the offered
        # classes. 1.0 = classes are assigned at random (the evolve head gets
        # no gradient and is ignored). The mixture is the
        # distribution actually sampled, so PPO's log-probs stay exact. Plain
        # attribute, not a buffer, so checkpoints don't change shape.
        self.evolve_eps = 0.0

    def aim_std(self):
        frac = (torch.tanh(self.aim_log_std_raw) + 1) * 0.5
        return (self.log_std_min + frac * (self.log_std_max - self.log_std_min)).exp()

    def _dists(self, obs, tmask, umask):
        """umask = [upgrade mask (N_UPGRADE) | evolve mask (N_EVOLVE)]."""
        z = self.trunk(obs)
        emask, umask = umask[:, N_UPGRADE:], umask[:, :N_UPGRADE]
        d = {
            "move_x": Categorical(logits=self.move_x(z)),
            "move_y": Categorical(logits=self.move_y(z)),
            "target": Categorical(logits=self.target(z).masked_fill(tmask < 0.5, NEG)),
            "aim": Normal(self.aim(z).squeeze(-1), self.aim_std().expand(obs.shape[0])),
            "shoot": Categorical(logits=self.shoot(z)),
            "upgrade": Categorical(logits=self.upgrade(z).masked_fill(umask < 0.5, NEG)),
            "evolve": self._evolve_dist(z, emask),
        }
        return d, self.value(self.value_trunk(obs)).squeeze(-1)

    def _evolve_dist(self, z, emask):
        logits = self.evolve(z).masked_fill(emask < 0.5, NEG)
        if self.evolve_eps <= 0:
            return Categorical(logits=logits)
        # Uniform over the real classes on offer; "stay" (index 0) only
        # when it's the sole option.
        uni = emask.clone()
        choosing = emask.sum(-1) > 1.5
        uni[choosing, 0] = 0
        uni = uni / uni.sum(-1, keepdim=True)
        probs = (1 - self.evolve_eps) * torch.softmax(logits, -1) + self.evolve_eps * uni
        return Categorical(probs=probs)

    @staticmethod
    def _logp_ent(d, a, smask, umask):
        # Shoot only matters when the gun is loaded; upgrade only when there's
        # more than the "none" option. Masking their log-prob/entropy keeps
        # thousands of no-op decisions from drowning out the real ones.
        uon = (umask[:, :N_UPGRADE].sum(-1) > 1.5).float()
        eon = (umask[:, N_UPGRADE:].sum(-1) > 1.5).float()
        logp = (d["move_x"].log_prob(a["move_x"]) + d["move_y"].log_prob(a["move_y"])
                + d["target"].log_prob(a["target"]) + d["aim"].log_prob(a["aim"])
                + d["shoot"].log_prob(a["shoot"]) * smask
                + d["upgrade"].log_prob(a["upgrade"]) * uon
                + d["evolve"].log_prob(a["evolve"]) * eon)
        ent = (d["move_x"].entropy() + d["move_y"].entropy() + d["target"].entropy()
               + d["aim"].entropy() + d["shoot"].entropy() * smask
               + d["upgrade"].entropy() * uon + d["evolve"].entropy() * eon)
        return logp, ent

    @torch.no_grad()
    def act(self, obs, tmask, umask, smask, deterministic=False):
        d, value = self._dists(obs, tmask, umask)
        if deterministic:
            a = {k: (dist.mean if k == "aim" else dist.probs.argmax(-1)) for k, dist in d.items()}
            if self.evolve_eps > 0:  # a random class pick stays random
                a["evolve"] = d["evolve"].sample()
        else:
            a = {k: dist.sample() for k, dist in d.items()}
        logp, _ = self._logp_ent(d, a, smask, umask)
        return a, logp, value

    def evaluate(self, obs, tmask, umask, smask, a):
        d, value = self._dists(obs, tmask, umask)
        logp, ent = self._logp_ent(d, a, smask, umask)
        return logp, ent, value


ACTION_KEYS = ("move_x", "move_y", "target", "aim", "shoot", "upgrade", "evolve")


def actions_to_array(a):
    """dict of (n,) tensors -> (n, 7) float numpy array for the env."""
    return torch.stack([a[k].float() for k in ACTION_KEYS], dim=-1).cpu().numpy()
