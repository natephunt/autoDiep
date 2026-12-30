"""Causal transformer that plays by imitation: from the last CONTEXT decisions
(state + previous action) it predicts which keys are held and where the mouse
points.

Action vector: [w, a, s, d, shoot, aim_x, aim_y]. The keys are 0/1, and
(aim_x, aim_y) is the unit vector from the tank to the mouse.
The state is rl/br_env.py's build_obs (everything relative to the tank).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from game.settings import BR_TANK_COUNT, GAME_MODE
from rl.br_env import K_SHAPES, K_TANKS, LAYOUT, N_STATS, N_TARGETS, OBS_DIM

ALIVE = N_STATS + 14     # state index: share of tanks still alive
CONTEXT = 30        # decisions, 4 frames each: 2 s of memory
N_KEYS = 5          # w a s d shoot
N_MOVE = 4          # w a s d
ACT_DIM = N_KEYS + 2
DATA_DIR = f"rlTransformer/data/{GAME_MODE}"            # battle royale and FFA scale the state
CHECKPOINT = f"checkpoints/transformer_{GAME_MODE}.pt"  # differently, so they never share files


class ActionTransformer(nn.Module):
    context, keep = CONTEXT, None

    def __init__(self, d_model=128, layers=3, heads=4):
        super().__init__()
        self.embed = nn.Linear(OBS_DIM + ACT_DIM, d_model)
        self.pos = nn.Parameter(torch.randn(CONTEXT, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout=0.1,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model),
                                            enable_nested_tensor=False)
        self.keys = nn.Linear(d_model, N_KEYS)
        self.aim = nn.Linear(d_model, 2)

    def forward(self, obs, prev_act):
        """(B, T, OBS_DIM), (B, T, ACT_DIM) -> key logits (B, T, 5), unit aim (B, T, 2)."""
        T = obs.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=obs.device)
        z = self.embed(torch.cat([obs, prev_act], -1)) + self.pos[:T]
        z = self.blocks(z, mask=mask, is_causal=True)
        return self.keys(z), F.normalize(self.aim(z), dim=-1)


class BlendedNet(nn.Module):
    """`base` aims and shoots; movement is a mix of base's and of `legs`,
    which learned a human's movement. share: 0 = all base, 1 = all human."""

    def __init__(self, base, legs, share):
        super().__init__()
        self.base, self.legs, self.share = base, legs, share
        self.context, self.keep = base.context, base.keep

    def forward(self, obs, prev_act):
        keys, aim = self.base(obs, prev_act)
        legs, _ = self.legs(obs, prev_act)
        move = torch.lerp(keys[..., :N_MOVE], legs[..., :N_MOVE], self.share)
        return torch.cat([move, keys[..., N_MOVE:]], -1), aim


class TargetNet(nn.Module):
    """Aims by choosing: the aim is a mixture with one component per visible
    tank (its lead angle), per visible shape, and per fixed direction, each
    with a learned small offset and spread. So being torn between two targets
    means picking one, not shooting between them. Moves in one of 9 directions.
    Of its previous action it only sees the aim: shown its last keys, it learns
    to repeat them.

    keep: when its memory is full (context decisions), it drops all but the last
    `keep` and fills up again, so PPO can train on exactly the windows it played
    with. None: drop one at a time (the first checkpoints, trained that way)."""
    DIRECTIONS = 24

    def __init__(self, d_model=128, layers=3, heads=4, context=CONTEXT, keep=None):
        super().__init__()
        self.config = dict(d_model=d_model, layers=layers, heads=heads, context=context, keep=keep)     # for checkpoints
        self.context, self.keep = context, keep
        self.embed = nn.Linear(OBS_DIM + 2, d_model)
        self.pos = nn.Parameter(torch.randn(context, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout=0.1,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model),
                                            enable_nested_tensor=False)
        self.n_aims = N_TARGETS + self.DIRECTIONS
        self.head = nn.Linear(d_model, 9 + 1 + 3 * self.n_aims)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("directions", torch.arange(self.DIRECTIONS) * 2 * math.pi / self.DIRECTIONS)

    def forward(self, obs, prev_act):
        """-> dict of move logits (9), trigger logit, and the aim mixture's log weights, angles, log spreads."""
        T = obs.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=obs.device)
        z = self.embed(torch.cat([obs, prev_act[..., N_KEYS:]], -1)) + self.pos[:T]
        z = self.head(self.blocks(z, mask=mask, is_causal=True))
        move, shoot, pick, offset, spread = z.split((9, 1, *[self.n_aims] * 3), -1)
        L = LAYOUT
        tanks = obs[..., L.tank0:L.shape0].unflatten(-1, (K_TANKS, L.tank_dim))
        shapes = obs[..., L.shape0:L.bullet0].unflatten(-1, (K_SHAPES, L.shape_dim))
        center = torch.cat([torch.atan2(tanks[..., 9], tanks[..., 8]),
                            torch.atan2(shapes[..., 2], shapes[..., 1]),
                            self.directions.expand(*obs.shape[:2], -1)], -1)
        there = torch.cat([tanks[..., 0], shapes[..., 0], torch.ones_like(center[..., N_TARGETS:])], -1) > 0
        return dict(move=torch.log_softmax(move, -1), shoot=shoot[..., 0],
                    pick=torch.log_softmax(pick.masked_fill(~there, -1e9), -1),
                    angle=center + 0.25 * torch.tanh(offset),
                    log_std=-2.5 + 1.5 * torch.tanh(spread))        # 0.018 to 0.37 rad

    @staticmethod
    def log_prob(out, act, smask=1.0):
        """(move and trigger, aim) log probabilities of action vectors."""
        w, a, s, d, shoot = act[..., :N_KEYS].unbind(-1)
        move = ((d - a + 1) * 3 + s - w + 1).long()
        keys = out["move"].gather(-1, move[..., None])[..., 0] - smask * F.binary_cross_entropy_with_logits(
            out["shoot"], shoot, reduction="none")
        off = torch.atan2(act[..., 6], act[..., 5])[..., None] - out["angle"]
        off = torch.remainder(off + math.pi, 2 * math.pi) - math.pi
        aim = out["pick"] - 0.5 * (off / out["log_std"].exp()) ** 2 - out["log_std"] - 0.919
        return keys, torch.logsumexp(aim, -1)

    @staticmethod
    def entropy(out):
        pick = out["pick"].exp()
        return (-(out["move"].exp() * out["move"]).sum(-1) - (pick * out["pick"]).sum(-1)
                + (pick * out["log_std"]).sum(-1))

    @staticmethod
    def sample(out, deterministic=False, temperature=1.0):
        """Action vectors for outputs of any batch shape. temperature scales
        the randomness; 1 = the probabilities as learned (what PPO needs)."""
        choose = (lambda lp: lp.argmax(-1)) if deterministic else (
            lambda lp: (lp / temperature - torch.log(-torch.log(torch.rand_like(lp).clamp(1e-9, 1 - 1e-7)))).argmax(-1))
        move, k = choose(out["move"]), choose(out["pick"])[..., None]
        p = torch.sigmoid(out["shoot"] / temperature)
        shoot = p > (0.5 if deterministic else torch.rand_like(p))
        angle = out["angle"].gather(-1, k)[..., 0]
        if not deterministic:
            angle = angle + temperature * out["log_std"].gather(-1, k)[..., 0].exp() * torch.randn_like(angle)
        x, y = move // 3 - 1, move % 3 - 1
        return torch.stack([y < 0, x < 0, y > 0, x > 0, shoot, angle.cos(), angle.sin()], -1).float()


class ClosingNet(TargetNet):
    """Plays as `base` until only `at` tanks are left, then as `closer`."""

    def __init__(self, base, closer, at):
        nn.Module.__init__(self)
        self.base, self.closer, self.at = base, closer, at
        self.config, self.context, self.keep = base.config, base.context, base.keep

    def forward(self, obs, prev):
        late = obs[..., ALIVE] * BR_TANK_COUNT < self.at + 0.5
        a, b = self.base(obs, prev), self.closer(obs, prev)
        return {k: torch.where(late.view(*late.shape, *[1] * (a[k].dim() - late.dim())), b[k], a[k]) for k in a}


def load_net(path):
    """The network in a checkpoint from rlTransformer/train.py, ready to play."""
    ck = torch.load(path, map_location="cpu")
    if "target_net" in ck:
        net = TargetNet(**ck.get("config", {}))
        net.load_state_dict(ck["target_net"])
        if "closer" in ck:      # made by rlTransformer/combine.py
            closer = TargetNet(**ck["config"])
            closer.load_state_dict(ck["closer"])
            net = ClosingNet(net, closer, ck["close_at"])
        return net.eval()
    net = ActionTransformer()
    net.load_state_dict(ck["model"])
    if "legs" in ck:
        legs = ActionTransformer()
        legs.load_state_dict(ck["legs"])
        net = BlendedNet(net, legs, ck["share"])
    return net.eval()


def action_vector(move_x, move_y, shoot, angle):
    """Move signs (y points down, like the screen), trigger, aim angle -> action vector."""
    return [float(move_y < 0), float(move_x < 0), float(move_y > 0), float(move_x > 0),
            float(shoot), math.cos(angle), math.sin(angle)]
