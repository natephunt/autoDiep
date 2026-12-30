"""Actor-critic network for the PPO tank agent.

Action space (all heads share one trunk):
  move_x   Categorical(3)  -> {-1, 0, +1}   strafe left/none/right
  move_y   Categorical(3)  -> {-1, 0, +1}   forward/none/back
  (move_x, move_y) together give all 8 directions + "stand still",
  i.e. up/down/left/right and every diagonal combo.

  aim      Gaussian(2)     -> (dx, dy), a raw (unnormalized) heading vector.
  shoot    Categorical(2)  -> {0, 1}        hold trigger or not

Why the aim head outputs a 2D vector instead of a single angle:
  A raw angle (or angle/omega scalar) is a *circular* quantity: 359 degrees
  and 1 degree are neighbors, but as real numbers fed to a Gaussian policy
  they are ~358 apart. Right at that wrap-around boundary the policy would
  need to represent a bimodal target (mass near both 0 and 2*pi) with a
  unimodal Gaussian, which it can't do smoothly - gradients fight each other
  and training stalls/oscillates near the seam. Predicting (dx, dy) instead
  (equivalent to predicting cos(theta), sin(theta)) removes the seam
  entirely: the target direction moves continuously around a circle in R^2,
  Euclidean closeness in (dx, dy) matches angular closeness everywhere, and
  atan2(dy, dx) recovers the heading with no discontinuity. This is the
  standard fix used for heading/orientation regression in robotics and pose
  estimation, and it composes naturally with our observation encoding,
  which already expresses the enemy and bullets as relative (dx, dy)
  vectors rather than angles.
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
        self.aim_mean_head = nn.Linear(hidden, 2)
        # Direct skip from the enemy's relative (dx, dy) - obs[:, 0:2] - straight
        # to the aim output. aim_mean_head's gain=0.01 init makes the trunk-driven
        # part of the mean ~0 at the start of training (deliberately, so the
        # *policy* head doesn't inject noise before it's learned anything), which
        # otherwise leaves atan2() to resolve a ~(0, 0) vector - i.e. an angle
        # decided by whatever microscopic, input-independent numerical bias falls
        # out of the random weights, not by where the enemy actually is (this is
        # exactly what produces a "faces the same fixed direction no matter what"
        # bug). The skip guarantees the untrained network already points roughly
        # at the enemy, and can still be tuned by gradient descent afterward
        # since its weights are ordinary trainable parameters, not frozen.
        self.aim_skip = nn.Linear(2, 2, bias=False)
        # Categorical entropy is bounded above (max ln(n_options)), so the
        # entropy bonus's pull on move_x/move_y/shoot has a natural ceiling.
        # A Gaussian's differential entropy - 0.5*ln(2*pi*e*sigma^2) - has no
        # such ceiling: it grows without bound as sigma grows. Over a long
        # enough run the entropy bonus has nothing to stop it from inflating
        # log_std indefinitely (observed directly: std reached 4-7 after a
        # ~20M-step run, versus ~1-2.5 after every previous ~3M-step run), at
        # which point the sampled aim vector is dominated by noise even
        # though the mean direction is still fine - explains good deterministic
        # play alongside terrible actual (stochastic) accuracy.
        #
        # aim_log_std_raw is an UNCONSTRAINED parameter squashed through tanh
        # into (aim_log_std_min, aim_log_std_max) - deliberately not a hard
        # torch.clamp, whose gradient is exactly zero at (not just beyond) the
        # boundary: entropy pressure pushing the raw value to exactly the
        # clamp edge would permanently stick it there, unable to ever come
        # back down even if reward signal later wanted to. tanh's gradient
        # never truly hits zero for any realistic (finite, un-diverged) raw
        # value, so it can't get permanently stuck the same way.
        self.aim_log_std_min = -3.0   # std >= ~0.05
        self.aim_log_std_max = 1.2    # std <= ~3.32
        # Solve for the raw value that reproduces the original design's
        # starting std (exp(-0.5) =~ 0.61) under the tanh squashing below.
        init_log_std = -0.5
        init_frac = (init_log_std - self.aim_log_std_min) / (self.aim_log_std_max - self.aim_log_std_min)
        init_raw = math.atanh(init_frac * 2.0 - 1.0)
        self.aim_log_std_raw = nn.Parameter(torch.full((2,), init_raw))
        self.shoot_head = nn.Linear(hidden, 2)
        self.value_head = nn.Linear(hidden, 1)

        for head in (self.move_x_head, self.move_y_head, self.shoot_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.aim_mean_head.weight, gain=0.01)
        nn.init.zeros_(self.aim_mean_head.bias)
        with torch.no_grad():
            self.aim_skip.weight.copy_(torch.eye(2) * 5.0)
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
        aim_mean = self.aim_mean_head(z) + self.aim_skip(obs[..., :2])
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
