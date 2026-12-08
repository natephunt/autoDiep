#!/usr/bin/env python3
"""Let a trained PPO checkpoint control the Player tank in the real game window.

The policy was trained 1v1 in a small arena with no shapes, so it doesn't
know shapes exist and will only ever "see" the nearest enemy tank - expect
imperfect (but generally sensible: dodge, chase, shoot) play in the full
game rather than expert play.

    ./venv/bin/python -m rl.play_full_game --checkpoint checkpoints/2026-09-23_14-32-05
"""

import argparse

import pygame
import torch

from game import settings as s
from game.game import Game

from .checkpoint_utils import load_checkpoint, load_flexible
from .env import ACTION_REPEAT, RLTank, _build_obs
from .network import ActorCritic


class AIGame(Game):
    """Same game/rendering as Game, but the player tank is driven by a policy
    network instead of keyboard/mouse."""

    def __init__(self, net, device, core_obs_only):
        self.net = net
        self.device = device
        self.core_obs_only = core_obs_only
        super().__init__()

    def _make_player(self):
        pos = pygame.Vector2(s.WORLD_WIDTH / 2, s.WORLD_HEIGHT / 2)
        return RLTank(pos, arena_size=None)

    def _nearest_enemy(self):
        best, best_dist = None, float("inf")
        for enemy in self.enemies:
            if not enemy.alive:
                continue
            d = self.player.pos.distance_to(enemy.pos)
            if d < best_dist:
                best_dist, best = d, enemy
        return best

    def _ai_obs(self):
        # Same observation builder as training, so the policy sees identical
        # features (incl. the lead-aim direction its aim offset is relative to).
        return _build_obs(self.player, self._nearest_enemy(), self.bullets,
                          include_extra_obs=not self.core_obs_only)

    def _update(self, dt):
        # Decide once every ACTION_REPEAT frames and hold the action in
        # between, exactly like training (rl/env.py ACTION_REPEAT).
        self._frame_i = getattr(self, "_frame_i", 0)
        if self._frame_i % ACTION_REPEAT == 0:
            obs = torch.as_tensor(self._ai_obs()[None], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                action, _, _ = self.net.act(obs, deterministic=True)
            self._action = (int(action["move_x"][0].item()), int(action["move_y"][0].item()),
                            action["aim"][0].cpu().numpy(), bool(action["shoot"][0].item()))
        self._frame_i += 1
        move_x, move_y, aim, shoot = self._action

        bullet = self.player.apply_action(move_x, move_y, aim, shoot, dt)
        if bullet:
            self.bullets.append(bullet)
        self.player.update_physics(dt)

        for enemy in self.enemies:
            enemy_bullet = enemy.update_ai(dt, [self.player])
            enemy.update_physics(dt)
            if enemy_bullet:
                self.bullets.append(enemy_bullet)

        for shape in self.shapes:
            shape.update(dt)
        for bullet in self.bullets:
            bullet.update(dt)

        self._handle_collisions(dt)
        self._cleanup_and_respawn(dt)
        self._update_camera(dt)

        if not self.player.alive:
            self.game_over = True
            self.respawn_timer = 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints",
                         help="a .pt file, or a run folder (uses its latest.pt)")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt, resolved_path = load_checkpoint(args.checkpoint, device)
    net = ActorCritic(ckpt["obs_dim"])
    load_flexible(net, ckpt["model"], source_label=resolved_path)
    net.to(device)
    net.eval()

    game = AIGame(net, device, ckpt.get("core_obs_only", False))
    game.run()


if __name__ == "__main__":
    main()
