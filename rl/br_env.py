"""Battle royale RL environment on top of game/world.py.

Every tank in a match is an agent slot. One shared policy drives all of
them (parameter-sharing self-play); some slots can instead be driven by the
scripted bot (for evaluation). Decisions happen every ACTION_REPEAT frames.

Action per agent:
  move_x, move_y  Categorical(3) each    -> 8 directions + stand still
  target          Categorical(N_TARGETS) -> which visible tank/shape to aim at
                                            (masked to slots that exist)
  aim             Gaussian(1)            -> angle offset from the lead-aim
                                            direction to that target
  shoot           Categorical(2)         -> masked when reloading
  upgrade         Categorical(9)         -> 0 = none, 1..8 = stat; masked to
                                            stats that can be upgraded now
  evolve          Categorical(N_EVOLVE)  -> 0 = stay, 1.. = class id + 1; masked
                                            to the classes on offer right now
The upgrade and evolve masks travel together as one array ("umask", width
N_UPGRADE + N_EVOLVE) so the training plumbing only carries one mask.

Observation: own state, then the K nearest visible tanks / shapes / enemy
bullets, all relative to the agent. "Visible" = on the agent's screen
(world.visible: a 1280x720 box around it), exactly what a human sees.
"""

import math
import multiprocessing as mp

import numpy as np
import pygame

from game import settings as s
from game.bots import ScriptedBot
from game.tanks import CLASS_NAMES, N_CLASSES
from game.world import Control, World, lead_angle, visible

DT = 1.0 / s.FPS
ACTION_REPEAT = 4
K_TANKS, K_SHAPES, K_BULLETS = 5, 8, 12
N_TARGETS = K_TANKS + K_SHAPES
N_STATS = len(s.STAT_NAMES)
N_UPGRADE = N_STATS + 1
N_EVOLVE = N_CLASSES + 1
MOVE_DELTA = (-1.0, 0.0, 1.0)

SELF_DIM = N_STATS + 17 + N_CLASSES
TANK_DIM, SHAPE_DIM, BULLET_DIM = 12 + N_CLASSES, 9, 7
OBS_DIM = SELF_DIM + K_TANKS * TANK_DIM + K_SHAPES * SHAPE_DIM + K_BULLETS * BULLET_DIM

POS = 1.0 / 600.0
VEL = 1.0 / 260.0     # ~base tank top speed, px/s
BVEL = 1.0 / 500.0    # ~bullet speed, px/s
SHAPE_KINDS = ("square", "triangle", "pentagon")

# Rewards (per agent). Leveling is rewarded directly through xp, fighting
# through damage, and the battle royale goal through placement: every other
# tank you outlive is worth SURVIVE_BONUS, winning adds WIN_BONUS.
XP_REWARD = 0.02   # raised 5x: at 0.004 the first run never learned to farm (level ~5 vs bots ~20)
DEAL_REWARD = 0.02
TAKE_PENALTY = 0.015
KILL_REWARD = 1.0
SURVIVE_BONUS = 0.4
WIN_BONUS = 4.0
DEATH_PENALTY = 2.0


def build_obs(world, tank):
    """Returns (obs, target_mask, target_angles, upgrade_mask, can_shoot)."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    size = world.size
    to_zone = world.zone_center - tank.pos
    zr = world.zone_radius
    alive = sum(t.alive for t in world.tanks)
    o = 0
    for st in tank.stats:
        obs[o] = st / s.STAT_MAX; o += 1
    obs[o:o + 17] = (
        min(tank.stat_points, 10) / 10.0, tank.level / s.MAX_LEVEL,
        tank.hp / tank.max_hp, tank.max_hp / 300.0,
        tank.velocity.x * VEL, tank.velocity.y * VEL,
        tank.reload_timer / s.RELOAD_TIME,
        tank.pos.x / size * 2 - 1, tank.pos.y / size * 2 - 1,
        to_zone.x / 1000.0, to_zone.y / 1000.0, zr / 1000.0,
        max(0.0, to_zone.length() - zr) / 500.0,
        (to_zone.length() - zr) / 500.0,
        alive / world.n_tanks, world.time / s.BR_MATCH_TIME,
        min(tank.time_since_hit, 5.0) / 5.0,
    )
    o += 17
    obs[o + CLASS_NAMES.index(tank.cls.name)] = 1.0
    o += N_CLASSES

    target_mask = np.zeros(N_TARGETS, dtype=np.float32)
    target_angles = np.zeros(N_TARGETS, dtype=np.float32)

    enemies = _nearest(tank, [t for t in world.tanks if t.alive and t is not tank], K_TANKS)
    for k, (d2, e) in enumerate(enemies):
        rel = e.pos - tank.pos
        ang = lead_angle(tank, e.pos, e.velocity, e.radius)
        base = o + k * TANK_DIM
        obs[base:base + TANK_DIM] = (
            1.0, rel.x * POS, rel.y * POS, e.velocity.x * VEL, e.velocity.y * VEL,
            e.hp / e.max_hp, e.max_hp / 300.0, e.level / s.MAX_LEVEL,
            math.cos(ang), math.sin(ang), math.sqrt(d2) * POS,
            sum(e.stats) / (N_STATS * s.STAT_MAX),
        ) + tuple(float(n == e.cls.name) for n in CLASS_NAMES)
        target_mask[k] = 1.0
        target_angles[k] = ang
    o += K_TANKS * TANK_DIM

    shapes = _nearest(tank, [sh for sh in world.shapes if sh.alive], K_SHAPES)
    for k, (d2, sh) in enumerate(shapes):
        rel = sh.pos - tank.pos
        base = o + k * SHAPE_DIM
        kind = SHAPE_KINDS.index(sh.kind)
        obs[base:base + SHAPE_DIM] = (
            1.0, rel.x * POS, rel.y * POS,
            kind == 0, kind == 1, kind == 2,
            sh.hp / sh.max_hp, math.sqrt(d2) * POS, sh.radius / 30.0,
        )
        target_mask[K_TANKS + k] = 1.0
        target_angles[K_TANKS + k] = lead_angle(tank, sh.pos, sh.velocity, sh.radius)
    o += K_SHAPES * SHAPE_DIM

    bullets = _nearest(tank, [b for b in world.bullets if b.alive and b.owner is not tank],
                       K_BULLETS)
    for k, (_, b) in enumerate(bullets):
        rel = b.pos - tank.pos
        base = o + k * BULLET_DIM
        obs[base:base + BULLET_DIM] = (1.0, rel.x * POS, rel.y * POS,
                                       b.velocity.x * BVEL, b.velocity.y * BVEL,
                                       b.damage / 60.0, b.hp / 50.0)

    if not target_mask.any():
        target_mask[0] = 1.0           # nothing in view: slot 0 = keep facing
        target_angles[0] = tank.angle

    upgrade_mask = np.zeros(N_UPGRADE + N_EVOLVE, dtype=np.float32)
    upgrade_mask[0] = 1.0
    for st in range(N_STATS):
        upgrade_mask[st + 1] = float(tank.can_upgrade(st))
    upgrade_mask[N_UPGRADE] = 1.0
    for name in tank.class_options():
        upgrade_mask[N_UPGRADE + 1 + CLASS_NAMES.index(name)] = 1.0
    can_shoot = float(tank.reload_timer <= (ACTION_REPEAT - 1) * DT + 1e-9)
    return obs, target_mask, target_angles, upgrade_mask, can_shoot


def _nearest(tank, things, k):
    scored = [(tank.pos.distance_squared_to(t.pos), t) for t in things if visible(tank, t)]
    scored.sort(key=lambda x: x[0])
    return scored[:k]


def action_to_control(action, target_angles, first_frame):
    """Policy action -> world Control. Upgrade only applies on the first
    frame of the repeated action so one decision spends at most one point."""
    mx, my, target, aim, shoot, upgrade, evolve = action
    target, upgrade, evolve = int(target), int(upgrade), int(evolve)
    return Control(
        move=(MOVE_DELTA[int(mx)], MOVE_DELTA[int(my)]),
        angle=float(target_angles[target]) + float(aim),
        shoot=bool(shoot),
        upgrade=(upgrade - 1) if (first_frame and upgrade > 0) else None,
        evolve=CLASS_NAMES[evolve - 1] if (first_frame and evolve > 0) else None,
    )


class BRMatch:
    """One world. `scripted` = set of tank indices driven by ScriptedBot
    instead of the policy (their slots are reported as never valid)."""

    def __init__(self, seed, scripted=()):
        self.world = World(seed=seed)
        self.scripted = set(scripted)
        self.seed = seed
        self._new_match()

    def _new_match(self):
        self.world.reset()
        self.bots = {i: ScriptedBot(seed=self.seed * 100 + i) for i in self.scripted}
        n = self.world.n_tanks
        self.returns = [0.0] * n
        self.shots = [0] * n

    def observe(self):
        n = self.world.n_tanks
        obs = np.zeros((n, OBS_DIM), dtype=np.float32)
        tmask = np.zeros((n, N_TARGETS), dtype=np.float32)
        umask = np.zeros((n, N_UPGRADE + N_EVOLVE), dtype=np.float32)
        smask = np.zeros(n, dtype=np.float32)
        valid = np.zeros(n, dtype=np.float32)
        self.angles = np.zeros((n, N_TARGETS), dtype=np.float32)
        for i, t in enumerate(self.world.tanks):
            if not t.alive:
                tmask[i, 0] = umask[i, 0] = umask[i, N_UPGRADE] = 1.0  # keep distributions well-defined
                continue
            obs[i], tmask[i], self.angles[i], umask[i], smask[i] = build_obs(self.world, t)
            valid[i] = float(i not in self.scripted)
        return obs, tmask, umask, smask, valid

    def step(self, actions):
        """actions: (n, 7) int/float array for every slot (dead/scripted
        rows ignored). Returns rewards, dones, finished-episode stats."""
        w = self.world
        n = w.n_tanks
        rewards = np.zeros(n, dtype=np.float32)
        alive_before = [t.alive for t in w.tanks]
        for f in range(ACTION_REPEAT):
            controls = []
            for i, t in enumerate(w.tanks):
                if not t.alive:
                    controls.append(None)
                elif i in self.scripted:
                    controls.append(self.bots[i].control(w, t, DT))
                else:
                    controls.append(action_to_control(actions[i], self.angles[i], f == 0))
            alive_at_frame = [t.alive for t in w.tanks]
            w.step(controls, DT)
            n_dead_now = sum(alive_at_frame) - sum(t.alive for t in w.tanks)
            for i in range(n):
                if not alive_at_frame[i]:
                    continue
                r = (w.xp_gained[i] * XP_REWARD + w.dealt[i] * DEAL_REWARD
                     - w.taken[i] * TAKE_PENALTY + w.kills[i] * KILL_REWARD)
                if w.died[i]:
                    r -= DEATH_PENALTY
                elif w.tanks[i].alive:
                    r += SURVIVE_BONUS * n_dead_now
                rewards[i] += r
            if w.done:
                break
        if w.done:
            for i, t in enumerate(w.tanks):
                if t.alive and w.placement[i] == 1 and sum(x.alive for x in w.tanks) == 1:
                    rewards[i] += WIN_BONUS

        dones = np.zeros(n, dtype=np.float32)
        for i, t in enumerate(w.tanks):
            if alive_before[i] and (not t.alive or w.done):
                dones[i] = 1.0
            if alive_before[i]:
                self.returns[i] += rewards[i]

        episodes = []
        if w.done:
            for i, t in enumerate(w.tanks):
                episodes.append({
                    "scripted": i in self.scripted, "placement": w.placement[i],
                    "won": w.placement[i] == 1, "level": t.level, "kills": t.kills,
                    "return": self.returns[i], "length": w.time, "stats": list(t.stats),
                    "cls": t.cls.name,
                })
            self._new_match()
        return rewards, dones, episodes


def _worker(conn, seeds, scripted):
    matches = [BRMatch(seed, scripted) for seed in seeds]
    while True:
        cmd, data = conn.recv()
        if cmd == "observe":
            parts = [m.observe() for m in matches]
            conn.send(tuple(np.concatenate(x) for x in zip(*parts)))
        elif cmd == "step":
            n = matches[0].world.n_tanks
            out_r, out_d, eps = [], [], []
            for j, m in enumerate(matches):
                r, d, e = m.step(data[j * n:(j + 1) * n])
                out_r.append(r); out_d.append(d); eps.extend(e)
            conn.send((np.concatenate(out_r), np.concatenate(out_d), eps))
        elif cmd == "close":
            conn.close()
            return


class VecBR:
    """n_workers processes x matches_per_worker matches x 10 slots."""

    def __init__(self, n_workers, matches_per_worker, seed=0, scripted=()):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(n_workers):
            seeds = [seed + w * matches_per_worker + j for j in range(matches_per_worker)]
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, seeds, tuple(scripted)), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.per_worker = matches_per_worker * s.BR_TANK_COUNT
        self.n = n_workers * self.per_worker

    def observe(self):
        for c in self.conns:
            c.send(("observe", None))
        parts = [c.recv() for c in self.conns]
        return tuple(np.concatenate(x) for x in zip(*parts))

    def step(self, actions):
        for k, c in enumerate(self.conns):
            c.send(("step", actions[k * self.per_worker:(k + 1) * self.per_worker]))
        parts = [c.recv() for c in self.conns]
        rewards = np.concatenate([p[0] for p in parts])
        dones = np.concatenate([p[1] for p in parts])
        episodes = [e for p in parts for e in p[2]]
        return rewards, dones, episodes

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)
