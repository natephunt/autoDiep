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

from game.settings import GAME_MODE
from rl.br_env import OBS_DIM

CONTEXT = 30        # decisions, 4 frames each: 2 s of memory
N_KEYS = 5          # w a s d shoot
ACT_DIM = N_KEYS + 2
DATA_DIR = f"rlTransformer/data/{GAME_MODE}"            # battle royale and FFA scale the state
CHECKPOINT = f"checkpoints/transformer_{GAME_MODE}.pt"  # differently, so they never share files


class ActionTransformer(nn.Module):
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


def action_vector(move_x, move_y, shoot, angle):
    """Move signs (y points down, like the screen), trigger, aim angle -> action vector."""
    return [float(move_y < 0), float(move_x < 0), float(move_y > 0), float(move_x > 0),
            float(shoot), math.cos(angle), math.sin(angle)]
