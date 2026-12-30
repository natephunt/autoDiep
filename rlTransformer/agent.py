"""Plays with a trained transformer, in the game (TransformerBots) and in evaluation."""

import math
from collections import deque

import numpy as np
import torch

import pygame

from game.settings import MAX_LEVEL, STAT_MAX, xp_for_level
from rl.br_env import ACTION_REPEAT, N_STATS, OBS_DIM, action_to_control, build_obs

from .model import ACT_DIM, N_KEYS, TargetNet, load_net

CLASS_PATH = ("Twin", "Triple Shot", "Triplet")    # every transformer tank evolves along this
# Stat points in the order they're spent (indices into settings.STAT_NAMES).
# Battle royale gives 19 points, FFA 33.
DAMAGE, PENETRATION, RELOAD, BULLET_SPEED, MOVE_SPEED = 5, 4, 6, 3, 7
BUILD = ([DAMAGE, PENETRATION] * 5 + [DAMAGE] * 2 + [RELOAD] * 7     # battle royale ends here
         + [PENETRATION] * 2 + [BULLET_SPEED] * 7 + [MOVE_SPEED] * 5)


# Within this many px of the zone's edge (or outside), the move is always toward
# the center. Bots that only learned about the zone could be pushed out of it by
# shooting in their direction: a third or more of their deaths were out there.
ZONE_GUARD = 120.0


# How random TargetNet bots play (1 = as they learned). Much less is much
# stronger: 0.1 placed 4.8 in 5 v 5 against the same bot at 1.
TEMPERATURE = 0.1


def zone_guard(obs):
    """(x, y) move signs toward the center if `obs` is too close to the edge, else None."""
    dx, dy, radius, _, beyond = obs[N_STATS + 9:N_STATS + 14]       # rl/br_env.py build_obs
    if radius == 0 or beyond * 500 < -ZONE_GUARD:                   # radius 0: FFA has no zone
        return None
    far = max(math.hypot(dx, dy), 1e-6)
    return [int(v / far > 0.38) - int(v / far < -0.38) for v in (dx, dy)]     # nearest of 8 directions


def next_stat(stats):
    """The next stat BUILD puts a point in, given the points already spent."""
    spent = [0] * N_STATS
    for st in BUILD:
        spent[st] += 1
        if spent[st] > stats[st]:
            return st
    return None


def stage_duel(world, a, b):
    """Turn a fresh battle royale into its final 1v1: tanks a and b at the top
    level with BUILD spent, the rest out, the zone closing."""
    rng = world.rng
    world.time = rng.uniform(60, 110)
    others = [t for t in world.tanks if t.idx not in (a, b)]
    for place, t in enumerate(others, 3):
        t.alive, world.placement[t.idx] = False, place
    room = world.zone_radius - ZONE_GUARD - 30
    angle = rng.uniform(-math.pi, math.pi)
    for i, side in ((a, 1), (b, -1)):       # opposite sides of the zone's center
        t = world.tanks[i]
        world.set_class_path(i, CLASS_PATH)
        t.add_xp(xp_for_level(MAX_LEVEL) - t.xp)
        world.set_class_path(i, CLASS_PATH)     # evolve now
        while t.stat_points and (st := next_stat(t.stats)) is not None:
            t.upgrade(st)
        t.hp = t.max_hp
        spot = world.zone_center + pygame.Vector2(side * min(room, rng.uniform(200, 450)), 0).rotate_rad(angle)
        t.pos.update(*(min(max(v, 60), world.size - 60) for v in spot))


class TransformerAgent:
    def __init__(self, path, deterministic=False):
        self.net = load_net(path)
        self.deterministic, self.temperature = deterministic, TEMPERATURE
        self.rng = np.random.default_rng(0)
        self.reset()

    def reset(self):
        self.hist, self.prev = {}, {}

    @torch.no_grad()
    def act(self, ids, obs, angles, umask):
        """One decision for tanks `ids` (rows of the other arguments, from
        build_obs) -> rows for br_env.action_to_control. A tank missing from
        `ids` is dead: its history is dropped."""
        self.hist = {i: self.hist.get(i, deque(maxlen=self.net.context)) for i in ids}
        self.prev = {i: self.prev.get(i, np.zeros(ACT_DIM, np.float32)) for i in ids}
        x = np.zeros((len(ids), self.net.context, OBS_DIM + ACT_DIM), np.float32)
        for j, i in enumerate(ids):
            if self.net.keep and len(self.hist[i]) == self.net.context:
                while len(self.hist[i]) > self.net.keep:
                    self.hist[i].popleft()
            self.hist[i].append(np.concatenate([obs[j], self.prev[i]]))
            x[j, :len(self.hist[i])] = self.hist[i]     # causal: the padding after it is never seen
        last = [len(self.hist[i]) - 1 for i in ids]
        result = self.net(*torch.as_tensor(x).split((OBS_DIM, ACT_DIM), -1))
        rows = range(len(ids))
        if isinstance(self.net, TargetNet):
            acts = self.net.sample({k: v[rows, last] for k, v in result.items()}, self.deterministic, self.temperature).numpy()
        else:
            logits, aim = result
            probs, aim = torch.sigmoid(logits[rows, last]).numpy(), aim[rows, last].numpy()
            keys = probs > (0.5 if self.deterministic else self.rng.random(probs.shape))
            acts = np.concatenate([keys, aim], 1).astype(np.float32)
        out = np.zeros((len(ids), 7), np.float32)
        for j, i in enumerate(ids):
            self.prev[i] = acts[j]
            out[j] = env_action(self.prev[i], angles[j], umask[j], obs[j])
        return out


def env_action(act, angles, umask, obs):
    """Action vector -> br_env action row. Stat points and classes aren't part
    of what the transformer learns: it follows BUILD, and the world evolves
    it along CLASS_PATH."""
    w, a, s, d, shoot = act[:N_KEYS]
    x, y = zone_guard(obs) or (d - a, s - w)
    st = next_stat(np.round(obs[:N_STATS] * STAT_MAX))
    upgrade = st + 1 if st is not None and umask[st + 1] else 0
    # The env aims relative to a target slot; slot 0 plus the difference is our angle.
    return 1 + x, 1 + y, 0, math.atan2(act[6], act[5]) - angles[0], shoot, upgrade, 0


class TransformerBots:
    """Controller for game/game.py, same interface as rl/br_agent.PolicyBots."""

    def __init__(self, path, deterministic=False):
        self.agent = TransformerAgent(path, deterministic)

    def reset(self, world, indices):
        self.indices = list(indices)
        for i in self.indices:
            world.set_class_path(i, CLASS_PATH)
        self.agent.reset()
        self.frame = 0
        self.actions = {}       # tank -> (action row, target angles)

    def controls(self, world, dt):
        alive = [i for i in self.indices if world.tanks[i].alive]
        first = self.frame % ACTION_REPEAT == 0
        self.frame += 1
        if first and alive:
            obs, _, angles, umask, _ = zip(*(build_obs(world, world.tanks[i]) for i in alive))
            self.actions = dict(zip(alive, zip(self.agent.act(alive, obs, angles, umask), angles)))
        return {i: action_to_control(*self.actions[i], first) for i in alive if i in self.actions}
