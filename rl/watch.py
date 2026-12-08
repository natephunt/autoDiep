#!/usr/bin/env python3
"""Visualize a trained checkpoint playing the 1v1 sandbox in a pygame window.

    ./venv/bin/python -m rl.watch --checkpoint checkpoints/2026-09-23_14-32-05
"""

import argparse
import time

import pygame
import torch

from game import settings as s

from .checkpoint_utils import load_checkpoint, load_flexible
from .env import ACTION_REPEAT, ARENA_HEIGHT, ARENA_WIDTH, DuelEnv
from .network import ActorCritic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints",
                         help="a .pt file, or a run folder (uses its latest.pt)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--stochastic", action="store_true",
                         help="sample actions instead of taking the greedy/mean action")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt, resolved_path = load_checkpoint(args.checkpoint, device)
    core_obs_only = ckpt.get("core_obs_only", False)

    env = DuelEnv(include_extra_obs=not core_obs_only)
    net = ActorCritic(ckpt["obs_dim"])
    load_flexible(net, ckpt["model"], source_label=resolved_path)
    net.to(device)
    net.eval()

    pygame.init()
    screen = pygame.display.set_mode((int(ARENA_WIDTH), int(ARENA_HEIGHT)))
    pygame.display.set_caption("PPO sandbox - agent (blue) vs scripted enemy (red)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 20)
    cam = pygame.Vector2(0, 0)

    obs = env.reset()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
        with torch.no_grad():
            action, _, _ = net.act(obs_t, deterministic=not args.stochastic)
        act = {
            "move_x": int(action["move_x"][0].item()),
            "move_y": int(action["move_y"][0].item()),
            "aim": action["aim"][0].cpu().numpy(),
            "shoot": bool(action["shoot"][0].item()),
        }
        obs, reward, done, info = env.step(act)

        screen.fill(s.BG_COLOR)
        for b in env.bullets:
            b.draw(screen, cam)
        env.enemy.draw(screen, cam)
        if env.agent.alive:
            env.agent.draw(screen, cam)

        hud = font.render(
            f"agent hp {int(env.agent.hp):3d}   enemy hp {int(env.enemy.hp):3d}   "
            f"episode return {env.episode_return:6.2f}",
            True, s.WHITE,
        )
        screen.blit(hud, (10, 10))
        pygame.display.flip()
        clock.tick(60 // ACTION_REPEAT)  # each env.step() is ACTION_REPEAT frames

        if done:
            pygame.display.flip()
            time.sleep(0.5)
            obs = env.reset()

    pygame.quit()


if __name__ == "__main__":
    main()
