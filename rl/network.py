"""Actor-critic network for the PPO tank agent.

Action space (all heads share one trunk):
  move_x   Categorical(3)  -> {-1, 0, +1}   strafe left/none/right
  move_y   Categorical(3)  -> {-1, 0, +1}   forward/none/back
  (move_x, move_y) together give all 8 directions + "stand still",
  i.e. up/down/left/right and every diagonal combo.

  aim      Gaussian(1)     -> angle offset (radians) from the env's lead-aim direction.
  shoot    Categorical(2)  -> {0, 1}        hold trigger or not

"""

import math

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, hidden=128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.move_x_head = nn.Linear(hidden, 3)
        self.move_y_head = nn.Linear(hidden, 3)
        # Aim is a single angle OFFSET (radians) from the analytic lead-aim
        # direction the env computes (rl/env.py lead_direction). Zero offset
        # = perfect intercept against a target holding its velocity, so the
        # untrained policy already aims well and learning only has to model
        # how the opponent will deviate. A scalar angle has no wrap-around
        # problem here because offsets stay small (|offset| << pi).
        self.aim_mean_head = nn.Linear(hidden, 1)
        # Bounded log-std via tanh squashing (a hard clamp has zero gradient
        # at the edge and can stick there). std in [~0.02, ~0.6] rad.
        self.aim_log_std_min = -4.0
        self.aim_log_std_max = -0.5
        init_log_std = -1.5  # ~0.22 rad (~13 deg) exploration at start
        init_frac = (init_log_std - self.aim_log_std_min) / (self.aim_log_std_max - self.aim_log_std_min)
        init_raw = math.atanh(init_frac * 2.0 - 1.0)
        self.aim_log_std_raw = nn.Parameter(torch.full((1,), init_raw))
        self.shoot_head = nn.Linear(hidden, 2)
        self.value_head = nn.Linear(hidden, 1)

        for head in (self.move_x_head, self.move_y_head, self.shoot_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.aim_mean_head.weight, gain=0.01)
        nn.init.zeros_(self.aim_mean_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def aim_std(self):
        """Current effective aim std (post tanh-squashing), for logging."""
        frac = (torch.tanh(self.aim_log_std_raw) + 1.0) * 0.5  # -> (0, 1)
        log_std = self.aim_log_std_min + frac * (self.aim_log_std_max - self.aim_log_std_min)
        return log_std.exp()

    def _distributions(self, obs):
        z = self.trunk(obs)
        move_x_dist = Categorical(logits=self.move_x_head(z))
        move_y_dist = Categorical(logits=self.move_y_head(z))
        aim_mean = self.aim_mean_head(z)
        aim_std = self.aim_std().expand_as(aim_mean)
        aim_dist = Normal(aim_mean, aim_std)
        shoot_dist = Categorical(logits=self.shoot_head(z))
        value = self.value_head(z).squeeze(-1)
        return move_x_dist, move_y_dist, aim_dist, shoot_dist, value

    def act(self, obs, deterministic=False, shoot_mask=None):
        """Sample an action. Returns (action_dict, log_prob, value) with tensors
        of shape (batch,) / (batch, 2). `shoot_mask` - see evaluate()."""
        move_x_dist, move_y_dist, aim_dist, shoot_dist, value = self._distributions(obs)

        if deterministic:
            move_x = move_x_dist.probs.argmax(dim=-1)
            move_y = move_y_dist.probs.argmax(dim=-1)
            aim = aim_dist.mean
            shoot = shoot_dist.probs.argmax(dim=-1)
        else:
            move_x = move_x_dist.sample()
            move_y = move_y_dist.sample()
            aim = aim_dist.sample()
            shoot = shoot_dist.sample()

        shoot_log_prob = shoot_dist.log_prob(shoot)
        if shoot_mask is not None:
            shoot_log_prob = shoot_log_prob * shoot_mask
        log_prob = (
            move_x_dist.log_prob(move_x)
            + move_y_dist.log_prob(move_y)
            + aim_dist.log_prob(aim).sum(-1)
            + shoot_log_prob
        )

        action = {"move_x": move_x, "move_y": move_y, "aim": aim, "shoot": shoot}
        return action, log_prob, value

    def evaluate(self, obs, action, shoot_mask=None):
        """Compute log_prob / entropy / value for a batch of previously-taken actions.

        `shoot_mask`: 1.0 where the tank could actually fire that frame
        (Tank.can_shoot() was True before the action was applied), 0.0
        otherwise - e.g. mid-reload, where every possible "shoot" sample is a
        no-op (Tank.shoot() itself no-ops on cooldown; see game/entities.py).
        With RELOAD_TIME=0.5s at 60Hz, that's ~30 frames per reload window
        where the shoot decision has literally zero consequence, but without
        this mask they still get treated as 30 independent, equally-weighted
        training examples for the shoot head. Since almost any per-frame
        P(shoot) above roughly 10-20% already fires in ~99%+ of reload
        windows (the many idle frames give it that many chances), the real
        reward-driven gradient on this head saturates and goes flat there -
        at which point the entropy bonus (which has an opinion everywhere:
        it always wants p=0.5) is the only remaining force acting on it, and
        with nothing to counterbalance it because the real signal is diluted
        30-to-1, entropy quietly erodes a decisive policy over time. Zeroing
        both the log_prob and entropy contribution on the ~29 don't-care
        frames per cycle concentrates 100% of the shoot head's gradient onto
        the ~1 frame per cycle where the decision is actually real.
        """
        move_x_dist, move_y_dist, aim_dist, shoot_dist, value = self._distributions(obs)

        shoot_log_prob = shoot_dist.log_prob(action["shoot"])
        shoot_entropy = shoot_dist.entropy()
        if shoot_mask is not None:
            shoot_log_prob = shoot_log_prob * shoot_mask
            shoot_entropy = shoot_entropy * shoot_mask

        log_prob = (
            move_x_dist.log_prob(action["move_x"])
            + move_y_dist.log_prob(action["move_y"])
            + aim_dist.log_prob(action["aim"]).sum(-1)
            + shoot_log_prob
        )
        entropy = (
            move_x_dist.entropy()
            + move_y_dist.entropy()
            + aim_dist.entropy().sum(-1)
            + shoot_entropy
        )
        return log_prob, entropy, value

    def value_only(self, obs):
        z = self.trunk(obs)
        return self.value_head(z).squeeze(-1)
