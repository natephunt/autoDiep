"""Held-out evaluation against the scripted EnemyTank.

During self-play, aggregate win_rate/damage stats over many episodes are
tautologically ~50%/symmetric (one seat's win is the mirror seat's loss), so
they can't tell you whether the policy is actually improving. Periodically
playing deterministic (no exploration noise) games against the original
fixed scripted opponent gives an external, non-symmetric scoreboard instead.
"""

import numpy as np
import torch

from .env import DuelEnv


@torch.no_grad()
def evaluate_vs_scripted(net, device, episodes=20, include_extra_obs=True, seed=100_000):
    net.eval()
    wins = 0
    returns = []
    for i in range(episodes):
        env = DuelEnv(include_extra_obs=include_extra_obs, seed=seed + i)
        obs = env.reset()
        done = False
        info = {}
        while not done:
            obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
            action, _, _ = net.act(obs_t, deterministic=True)
            act = {
                "move_x": int(action["move_x"][0].item()),
                "move_y": int(action["move_y"][0].item()),
                "aim": action["aim"][0].cpu().numpy(),
                "shoot": bool(action["shoot"][0].item()),
            }
            obs, _, done, info = env.step(act)
        wins += int(info["episode"]["won"])
        returns.append(info["episode"]["return"])
    net.train()
    win_rate = wins / episodes
    avg_return = float(np.mean(returns))
    return win_rate, avg_return
