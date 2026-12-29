"""Policy/value network for the battle royale agent (see rl/br_env.py for
the action and observation layout)."""

import math

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from .br_env import CLASSES, N_EVOLVE, N_TARGETS, N_UPGRADE, OBS_DIM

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
        # No class head in no-classes mode, so pre-classes checkpoints (and
        # their optimizer state) load as they are.
        self.evolve = nn.Linear(hidden, N_EVOLVE) if CLASSES else None
        self.value = nn.Linear(hidden, 1)
        # Aim offset std, tanh-bounded to [~0.02, ~0.6] rad (see old network.py).
        self.log_std_min, self.log_std_max = -4.0, -0.5
        frac = (-1.5 - self.log_std_min) / (self.log_std_max - self.log_std_min)
        self.aim_log_std_raw = nn.Parameter(torch.full((1,), math.atanh(frac * 2 - 1)))
        for head in (self.move_x, self.move_y, self.target, self.aim, self.shoot, self.upgrade,
                     self.evolve):
            if head is None:
                continue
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
        if self.evolve is None:   # only "stay" is ever on offer
            return Categorical(logits=torch.zeros_like(emask).masked_fill(emask < 0.5, NEG))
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


# ---------------------------------------------------------------------------
# Per-class ("multi-head") network: the first layer is shared (perception is
# the same for every class), then each class has its own second hidden layer
# and its own outputs, for both the policy and the value network. A tank uses
# the expert of the class in its observation (self class one-hot).

HEAD_KEYS = ("move_x", "move_y", "target", "aim", "shoot", "upgrade")
HEAD_SIZES = (3, 3, N_TARGETS, 1, 2, N_UPGRADE)
N_HEAD_OUT = sum(HEAD_SIZES)


class BRPolicyPerClass(BRPolicy):
    def __init__(self, obs_dim=OBS_DIM, hidden=256, n_classes=None):
        super().__init__(obs_dim, hidden)
        from .br_env import N_STATS
        from game.tanks import N_CLASSES
        C = n_classes or N_CLASSES
        self.n_classes, self.cls_at = C, N_STATS + 17   # self class one-hot position
        H = hidden
        # The dense layers the experts replace stay in the module (so a
        # dense checkpoint converts in place) but are unused.
        self.x_w2 = nn.Parameter(torch.zeros(C, H, H))
        self.x_b2 = nn.Parameter(torch.zeros(C, H))
        self.x_wh = nn.Parameter(torch.zeros(C, N_HEAD_OUT, H))
        self.x_bh = nn.Parameter(torch.zeros(C, N_HEAD_OUT))
        self.xv_w2 = nn.Parameter(torch.zeros(C, H, H))
        self.xv_b2 = nn.Parameter(torch.zeros(C, H))
        self.xv_wh = nn.Parameter(torch.zeros(C, 1, H))
        self.xv_bh = nn.Parameter(torch.zeros(C, 1))
        self.x_aim_log_std_raw = nn.Parameter(torch.zeros(C, 1))
        self.copy_dense_into_experts()

    @torch.no_grad()
    def copy_dense_into_experts(self):
        """Every class expert = the dense network's second layer and heads."""
        wh = torch.cat([getattr(self, k).weight for k in HEAD_KEYS])
        bh = torch.cat([getattr(self, k).bias for k in HEAD_KEYS])
        for c in range(self.n_classes):
            self.x_w2[c] = self.trunk[2].weight
            self.x_b2[c] = self.trunk[2].bias
            self.x_wh[c] = wh
            self.x_bh[c] = bh
            self.xv_w2[c] = self.value_trunk[2].weight
            self.xv_b2[c] = self.value_trunk[2].bias
            self.xv_wh[c] = self.value.weight
            self.xv_bh[c] = self.value.bias
            self.x_aim_log_std_raw[c] = self.aim_log_std_raw

    def aim_std(self, cls=None):
        raw = self.x_aim_log_std_raw[:, 0] if cls is None else self.x_aim_log_std_raw[cls, 0]
        frac = (torch.tanh(raw) + 1) * 0.5
        std = (self.log_std_min + frac * (self.log_std_max - self.log_std_min)).exp()
        return std.mean().reshape(1) if cls is None else std

    def _expert(self, z1, cls, w2, b2, wh, bh):
        rows = torch.arange(z1.shape[0])
        z = torch.tanh(torch.einsum("bh,cgh->bcg", z1, w2) + b2)[rows, cls]
        return z, (torch.einsum("bh,coh->bco", z, wh) + bh)[rows, cls]

    def _dists(self, obs, tmask, umask):
        cls = obs[:, self.cls_at:self.cls_at + self.n_classes].argmax(-1)
        z1 = torch.tanh(self.trunk[0](obs))
        z, out = self._expert(z1, cls, self.x_w2, self.x_b2, self.x_wh, self.x_bh)
        parts = dict(zip(HEAD_KEYS, out.split(HEAD_SIZES, dim=-1)))
        emask, umask = umask[:, N_UPGRADE:], umask[:, :N_UPGRADE]
        d = {
            "move_x": Categorical(logits=parts["move_x"]),
            "move_y": Categorical(logits=parts["move_y"]),
            "target": Categorical(logits=parts["target"].masked_fill(tmask < 0.5, NEG)),
            "aim": Normal(parts["aim"].squeeze(-1), self.aim_std(cls)),
            "shoot": Categorical(logits=parts["shoot"]),
            "upgrade": Categorical(logits=parts["upgrade"].masked_fill(umask < 0.5, NEG)),
            "evolve": self._evolve_dist(z, emask),
        }
        v1 = torch.tanh(self.value_trunk[0](obs))
        _, value = self._expert(v1, cls, self.xv_w2, self.xv_b2, self.xv_wh, self.xv_bh)
        return d, value.squeeze(-1)


def policy_from_state_dict(sd):
    """The right network class and size for a saved model state dict."""
    if "x_w2" not in sd:          # older observation layouts (fewer classes) still load
        from .br_warmstart import adapt
        sd = adapt(sd)
    hidden, obs_dim = sd["trunk.0.weight"].shape
    cls = BRPolicyPerClass if "x_w2" in sd else BRPolicy
    net = cls(obs_dim=obs_dim, hidden=hidden)
    net.load_state_dict(sd)
    return net
