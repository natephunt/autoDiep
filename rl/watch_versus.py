#!/usr/bin/env python3
"""Watch two independently-trained networks (blue vs. red, from
--separate-networks) fight each other in the sandbox arena.

    # most recent --separate-networks run under checkpoints/:
    ./venv/bin/python -m rl.watch_versus

    # a specific run folder's blue.pt / red.pt:
    ./venv/bin/python -m rl.watch_versus --run checkpoints/2026-09-23_14-45-14

    # or pick specific snapshots (e.g. comparing two different points in
    # training, even from different runs):
    ./venv/bin/python -m rl.watch_versus \\
        --blue checkpoints/2026-09-23_14-45-14/step_3985408_blue.pt \\
        --red checkpoints/2026-09-23_14-45-14/step_4149248_red.pt
"""

import argparse
import time

import pygame
import torch

from game import settings as s

from .checkpoint_utils import load_flexible, resolve_checkpoint_path
from .env import ACTION_REPEAT, ARENA_HEIGHT, ARENA_WIDTH, SelfPlayEnv
from .network import ActorCritic


def _load(path, device):
    ckpt = torch.load(path, map_location=device)
    net = ActorCritic(ckpt["obs_dim"])
    load_flexible(net, ckpt["model"], source_label=path)
    net.to(device)
    net.eval()
    return net, ckpt.get("core_obs_only", False)


def _act(net, obs, device, deterministic):
    obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
    with torch.no_grad():
        action, _, _ = net.act(obs_t, deterministic=deterministic)
    return {
        "move_x": int(action["move_x"][0].item()),
        "move_y": int(action["move_y"][0].item()),
        "aim": action["aim"][0].cpu().numpy(),
        "shoot": bool(action["shoot"][0].item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, default="checkpoints",
                         help="run folder or checkpoints root holding blue.pt/red.pt "
                              "(default: auto-picks the most recent --separate-networks run)")
    parser.add_argument("--blue", type=str, default=None, help="explicit blue checkpoint path")
    parser.add_argument("--red", type=str, default=None, help="explicit red checkpoint path")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--stochastic", action="store_true",
                         help="sample actions instead of taking the greedy/mean action")
    args = parser.parse_args()

    blue_path = args.blue or resolve_checkpoint_path(args.run, name="blue")
    red_path = args.red or resolve_checkpoint_path(args.run, name="red")

    device = torch.device(args.device)
    net_blue, core_obs_blue = _load(blue_path, device)
    net_red, core_obs_red = _load(red_path, device)
    if core_obs_blue != core_obs_red:
        print("Warning: blue and red were trained with different observation "
              "sizes (--core-obs-only mismatch) - this will likely misbehave.")
    include_extra_obs = not core_obs_blue

    print(f"blue: {blue_path}")
    print(f"red:  {red_path}")

    env = SelfPlayEnv(include_extra_obs=include_extra_obs)

    pygame.init()
    screen = pygame.display.set_mode((int(ARENA_WIDTH), int(ARENA_HEIGHT)))
    pygame.display.set_caption("blue vs. red")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 20)
    cam = pygame.Vector2(0, 0)

    obs_a, obs_b = env.reset()
    blue_wins = red_wins = draws = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        action_a = _act(net_blue, obs_a, device, not args.stochastic)
        action_b = _act(net_red, obs_b, device, not args.stochastic)
        obs_a, obs_b, reward_a, reward_b, done, info = env.step(action_a, action_b)

        screen.fill(s.BG_COLOR)
        for b in env.bullets:
            b.draw(screen, cam)
        if env.a.alive:
            env.a.draw(screen, cam)
        if env.b.alive:
            env.b.draw(screen, cam)

        hud = font.render(
            f"blue hp {int(env.a.hp):3d}   red hp {int(env.b.hp):3d}   "
            f"blue {blue_wins}  red {red_wins}  draws {draws}",
            True, s.WHITE,
        )
        screen.blit(hud, (10, 10))
        pygame.display.flip()
        clock.tick(60 // ACTION_REPEAT)  # each env.step() is ACTION_REPEAT frames

        if done:
            if info["episode_a"]["won"]:
                blue_wins += 1
            elif info["episode_b"]["won"]:
                red_wins += 1
            else:
                draws += 1
            pygame.display.flip()
            time.sleep(0.5)
            obs_a, obs_b = env.reset()

    pygame.quit()


if __name__ == "__main__":
    main()
