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
K_TANKS, K_SHAPES = 5, 8
N_TARGETS = K_TANKS + K_SHAPES
N_STATS = len(s.STAT_NAMES)
N_UPGRADE = N_STATS + 1
N_EVOLVE = N_CLASSES + 1
MOVE_DELTA = (-1.0, 0.0, 1.0)
N_WEAPON = 6          # weapon_features() length
CLASSES = s.CLASSES_ENABLED   # False: pre-classes observation layout


class Layout:
    """Where each observation block lives. classes=False is the pre-classes
    layout (run br_2026-11-23_11-31-05); classes=True adds class one-hots and
    weapon features for self and enemies, 4 more bullet slots and 2 more
    values per bullet. Each block starts with the pre-classes fields in the
    same order, so old weights map over (see rl/br_warmstart.py)."""

    def __init__(self, classes):
        self.classes = classes
        nc, nw = (N_CLASSES, N_WEAPON) if classes else (0, 0)
        self.k_bullets = 12 if classes else 8
        self.self_dim = N_STATS + 17 + nc + nw
        self.tank_dim = 12 + nc + nw
        self.shape_dim = 9
        self.bullet_dim = 7 if classes else 5
        self.tank0 = self.self_dim
        self.shape0 = self.tank0 + K_TANKS * self.tank_dim
        self.bullet0 = self.shape0 + K_SHAPES * self.shape_dim
        self.dim = self.bullet0 + self.k_bullets * self.bullet_dim

    def blocks(self):
        """[(name, start, length of the pre-classes part)] for warm starts."""
        out = [("self", 0, N_STATS + 17)]
        out += [(f"tank{k}", self.tank0 + k * self.tank_dim, 12) for k in range(K_TANKS)]
        out += [("shapes", self.shape0, K_SHAPES * self.shape_dim)]
        out += [(f"bullet{k}", self.bullet0 + k * self.bullet_dim, 5) for k in range(8)]
        return out


LAYOUT = Layout(CLASSES)
K_BULLETS = LAYOUT.k_bullets
OBS_DIM = LAYOUT.dim

POS = 1.0 / 600.0
VEL = 1.0 / 260.0     # ~base tank top speed, px/s
BVEL = 1.0 / 500.0    # ~bullet speed, px/s
SHAPE_KINDS = ("square", "triangle", "pentagon")

# Rewards (per agent).
#  - xp: leveling (farming shapes, kills)
#  - dealt: damage to enemy tanks, per enemy health bar (so hurting a big
#    tank and a small one are worth the same per fraction of their health)
#  - health: Phi = HEALTH_C * sqrt(hp / max_hp), rewarded as the change
#    Phi(after) - Phi(before) each decision. sqrt is steep near 0, so a hit
#    at low health costs much more than the same hit at full health, and
#    regenerating pays it back. Dying drops Phi to 0.
#  - placement: SURVIVE_BONUS per tank you outlive, plus PLACE_BONUS when
#    your final place is decided (1st/2nd/3rd), DEATH_PENALTY on death.
XP_REWARD = 0.02
DEAL_BAR_REWARD = 2.0      # per full enemy health bar of damage
HEALTH_C = 4.0             # health curve scale (high: taking damage is costly)
KILL_REWARD = 1.0
SURVIVE_BONUS = 0.4
PLACE_BONUS = {1: 8.0, 2: 6.0, 3: 4.0}
DEATH_PENALTY = 2.0
KILL_LEVEL_BONUS = 0.0     # extra kill reward per level of the victim (FFA)
DEATH_LEVEL_PENALTY = 0.0  # extra death penalty per level you had (FFA)
# Zone margin: like the health curve, a potential rewarded as its change
# each decision: Phi_zone = -ZONE_MARGIN_C * how far into the last
# ZONE_MARGIN_PX before the zone edge you are (saturating at the edge and
# outside). Hanging around the edge costs, moving back in pays it back, so
# being pushed out takes a lot more. 0 = off. (No refund on death.)
ZONE_MARGIN_C = 0.0
ZONE_MARGIN_PX = 250.0

# Free-for-all (settings.FFA): no placement. Killing and dying dominate, and
# both scale with level: a high-level kill is worth more, and the higher you
# are the more a death costs - so a strong tank has a lot to protect and a
# weak one little to lose. xp still matters (levels make you stronger) but is
# worth 5x less directly. Each life is one episode.
if s.FFA:
    XP_REWARD = 0.004
    DEAL_BAR_REWARD = 3.0
    KILL_REWARD = 4.0
    KILL_LEVEL_BONUS = 0.5
    DEATH_PENALTY = 2.0
    DEATH_LEVEL_PENALTY = 0.5
    SURVIVE_BONUS = 0.0
    PLACE_BONUS = {}

# Experiments can override any reward constant above without editing this
# file: AUTODIEP_REWARDS='{"XP_REWARD": 0.01, "PLACE_BONUS": {"1": 12}}'.
# Read at import, so training workers inherit it (rl/br_pipeline.py sets it).
import json as _json
import os as _os
for _k, _v in _json.loads(_os.environ.get("AUTODIEP_REWARDS", "{}")).items():
    assert _k in globals(), f"unknown reward constant {_k}"
    globals()[_k] = ({int(a): float(b) for a, b in _v.items()} if isinstance(_v, dict) else _v)


def zone_potential(world, tank):
    if ZONE_MARGIN_C <= 0 or world.ffa or not tank.alive:
        return 0.0
    inside = world.zone_radius - tank.pos.distance_to(world.zone_center)
    return -ZONE_MARGIN_C * min(1.0, max(0.0, (ZONE_MARGIN_PX - inside) / ZONE_MARGIN_PX))


def health_potential(tank):
    if not tank.alive or tank.max_hp <= 0:
        return 0.0
    return HEALTH_C * math.sqrt(max(0.0, tank.hp) / tank.max_hp)


def weapon_features(t):
    """What the tank's guns do, so aiming / range skills carry over between
    classes: bullet speed, shots per second, spread, bullet damage
    multiplier, view range, and whether it has a rear-facing barrel."""
    c = t.cls
    b0 = c.barrels[0]
    rate = sum(1.0 / (t.reload_time * bd.reload) for bd in c.barrels)
    rear = any(abs(math.remainder(bd.angle, 2 * math.pi)) > math.pi / 2 for bd in c.barrels)
    return (t.bullet_accel / 40.0, rate / 4.0, b0.bullet.scatter / 3.0,
            b0.bullet.damage, 1.0 / c.field_factor - 1.0, float(rear))


def build_obs(world, tank, layout=None):
    """Returns (obs, target_mask, target_angles, upgrade_mask, can_shoot)."""
    L = layout or LAYOUT
    obs = np.zeros(L.dim, dtype=np.float32)
    size = world.size
    to_zone = world.zone_center - tank.pos
    zr = world.zone_radius
    alive = sum(t.alive for t in world.tanks)
    o = 0
    for st in tank.stats:
        obs[o] = st / s.STAT_MAX; o += 1
    if world.ffa:   # no zone, no match clock: those inputs stay 0
        zone = (0.0, 0.0, 0.0, 0.0, 0.0)
        clock = 0.0
    else:
        zone = (to_zone.x / 1000.0, to_zone.y / 1000.0, zr / 1000.0,
                max(0.0, to_zone.length() - zr) / 500.0, (to_zone.length() - zr) / 500.0)
        clock = world.time / s.BR_MATCH_TIME
    obs[o:o + 17] = (
        min(tank.stat_points, 10) / 10.0, tank.level / s.MAX_LEVEL,
        tank.hp / tank.max_hp, tank.max_hp / 300.0,
        tank.velocity.x * VEL, tank.velocity.y * VEL,
        tank.reload_timer / s.RELOAD_TIME,
        tank.pos.x / size * 2 - 1, tank.pos.y / size * 2 - 1,
        *zone,
        alive / world.n_tanks, clock,
        min(tank.time_since_hit, 5.0) / 5.0,
    )
    o += 17
    if L.classes:
        obs[o + CLASS_NAMES.index(tank.cls.name)] = 1.0
        o += N_CLASSES
        obs[o:o + N_WEAPON] = weapon_features(tank)

    target_mask = np.zeros(N_TARGETS, dtype=np.float32)
    target_angles = np.zeros(N_TARGETS, dtype=np.float32)

    enemies = _nearest(tank, [t for t in world.tanks if t.alive and t is not tank], K_TANKS)
    for k, (d2, e) in enumerate(enemies):
        rel = e.pos - tank.pos
        ang = lead_angle(tank, e.pos, e.velocity, e.radius)
        base = L.tank0 + k * L.tank_dim
        obs[base:base + 12] = (
            1.0, rel.x * POS, rel.y * POS, e.velocity.x * VEL, e.velocity.y * VEL,
            e.hp / e.max_hp, e.max_hp / 300.0, e.level / s.MAX_LEVEL,
            math.cos(ang), math.sin(ang), math.sqrt(d2) * POS,
            sum(e.stats) / (N_STATS * s.STAT_MAX),
        )
        if L.classes:
            obs[base + 12 + CLASS_NAMES.index(e.cls.name)] = 1.0
            obs[base + 12 + N_CLASSES:base + L.tank_dim] = weapon_features(e)
        target_mask[k] = 1.0
        target_angles[k] = ang

    shapes = _nearest(tank, [sh for sh in world.shapes if sh.alive], K_SHAPES)
    for k, (d2, sh) in enumerate(shapes):
        rel = sh.pos - tank.pos
        base = L.shape0 + k * L.shape_dim
        kind = SHAPE_KINDS.index(sh.kind)
        obs[base:base + L.shape_dim] = (
            1.0, rel.x * POS, rel.y * POS,
            kind == 0, kind == 1, kind == 2,
            sh.hp / sh.max_hp, math.sqrt(d2) * POS, sh.radius / 30.0,
        )
        target_mask[K_TANKS + k] = 1.0
        target_angles[K_TANKS + k] = lead_angle(tank, sh.pos, sh.velocity, sh.radius)

    bullets = _nearest(tank, [b for b in world.bullets if b.alive and b.owner is not tank],
                       L.k_bullets)
    for k, (_, b) in enumerate(bullets):
        rel = b.pos - tank.pos
        base = L.bullet0 + k * L.bullet_dim
        obs[base:base + L.bullet_dim] = (1.0, rel.x * POS, rel.y * POS,
                                         b.velocity.x * BVEL, b.velocity.y * BVEL,
                                         b.damage / 60.0, b.hp / 50.0)[:L.bullet_dim]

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

    def __init__(self, seed, scripted=(), herders=0):
        self.world = World(seed=seed)
        self.scripted = set(scripted)
        self.herders = set(sorted(self.scripted)[:herders])   # these scripted bots herd
        self.seed = seed
        self._new_match()

    def _new_match(self):
        self.world.reset()
        self.bots = {i: ScriptedBot(seed=self.seed * 100 + i, herd=i in self.herders)
                     for i in self.scripted}
        n = self.world.n_tanks
        self.returns = [0.0] * n
        self.shots = [0] * n
        self.placed = [False] * n   # placement bonus paid
        self.life_start = [0.0] * n  # FFA: when each slot's current life began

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
        died_now = [False] * n
        for i, t in enumerate(w.tanks):     # FFA: a respawned tank starts a new life
            if w.ffa and t.alive and self.life_start[i] is None:
                self.life_start[i], self.returns[i] = w.time, 0.0
        alive_before = [t.alive for t in w.tanks]
        phi_before = [health_potential(t) for t in w.tanks]
        zphi_before = [zone_potential(w, t) for t in w.tanks]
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
                r = (w.xp_gained[i] * XP_REWARD + w.dealt_frac[i] * DEAL_BAR_REWARD
                     + w.kills[i] * KILL_REWARD + w.kill_levels[i] * KILL_LEVEL_BONUS)
                if w.died[i]:
                    r -= DEATH_PENALTY + DEATH_LEVEL_PENALTY * w.tanks[i].level
                    if w.ffa:
                        died_now[i] = True
                elif w.tanks[i].alive:
                    r += SURVIVE_BONUS * n_dead_now
                if w.placement[i] is not None and not self.placed[i]:
                    self.placed[i] = True       # final place decided (death or match end)
                    r += PLACE_BONUS.get(w.placement[i], 0.0)
                rewards[i] += r
            if w.done:
                break
        for i, t in enumerate(w.tanks):
            if alive_before[i]:
                rewards[i] += health_potential(t) - phi_before[i]
                if t.alive and not w.done:      # (w.done: world already reset for the next match)
                    rewards[i] += zone_potential(w, t) - zphi_before[i]

        dones = np.zeros(n, dtype=np.float32)
        for i, t in enumerate(w.tanks):
            if alive_before[i] and (not t.alive or w.done):
                dones[i] = 1.0
            if alive_before[i]:
                self.returns[i] += rewards[i]

        episodes = []
        if w.ffa:
            # One episode per life: ends at death, or when the world resets.
            for i, t in enumerate(w.tanks):
                if died_now[i] or (w.done and alive_before[i] and t.alive):
                    episodes.append({
                        "slot": i, "seed": self.seed, "scripted": i in self.scripted,
                        "placement": None, "won": False, "died": died_now[i],
                        "level": t.level, "kills": t.kills, "return": self.returns[i],
                        "length": w.time - (self.life_start[i] or 0.0), "stats": list(t.stats),
                        "cls": t.cls.name,
                    })
                    self.life_start[i] = None
            if w.done:
                self._new_match()
            return rewards, dones, episodes
        if w.done:
            for i, t in enumerate(w.tanks):
                episodes.append({
                    "slot": i, "seed": self.seed, "scripted": i in self.scripted, "placement": w.placement[i],
                    "won": w.placement[i] == 1, "level": t.level, "kills": t.kills,
                    "return": self.returns[i], "length": w.time, "stats": list(t.stats),
                    "cls": t.cls.name,
                })
            self._new_match()
        return rewards, dones, episodes


def _worker(conn, seeds, scripted, herders=0):
    matches = [BRMatch(seed, sc, herders) for seed, sc in zip(seeds, scripted)]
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
    """n_workers processes x matches_per_worker matches x 10 slots.

    scripted: tank slots driven by ScriptedBot, either one tuple for every
    match or a list with one tuple per match (match m = worker m //
    matches_per_worker)."""

    def __init__(self, n_workers, matches_per_worker, seed=0, scripted=(), herders=0):
        n_matches = n_workers * matches_per_worker
        scripted = list(scripted)
        if not (len(scripted) == n_matches and all(isinstance(x, (tuple, list, range)) for x in scripted)):
            scripted = [tuple(scripted)] * n_matches
        self.scripted = [tuple(x) for x in scripted]
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(n_workers):
            seeds = [seed + w * matches_per_worker + j for j in range(matches_per_worker)]
            a, b = ctx.Pipe()
            mine = self.scripted[w * matches_per_worker:(w + 1) * matches_per_worker]
            p = ctx.Process(target=_worker, args=(b, seeds, mine, herders), daemon=True)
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
