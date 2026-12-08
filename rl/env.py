"""Headless 1v1 training sandbox.

Two environments live here: DuelEnv (phase 1 - the RL agent vs. a single
scripted enemy tank) and SelfPlayEnv (phase 2 - two policy-controlled tanks
fighting each other). SelfPlayEnv itself is agnostic to whether both seats
share one network or use two independent ones - VecSelfPlayEnv concatenates
both seats into one batch for the shared-weight case, VecTwoPlayerEnv keeps
them separate for two independently-trained networks (blue/red). Selectable
from rl/train.py via --self-play (add --separate-networks for the latter).

Reuses the exact same physics/entities as the real game (game/entities.py) so
a policy trained here transfers directly onto the full game's Player tank.
No pygame display is created - Vector2 math doesn't need one - so this runs
fast, in a pure Python loop, with no rendering overhead.

Observation (per the spec): the enemy's relative position + velocity, and the
relative position + velocity of the 5 closest enemy bullets:

    [enemy_dx, enemy_dy, enemy_vx, enemy_vy,
     bullet1_dx, bullet1_dy, bullet1_vx, bullet1_vy,
     ... (5 bullets, zero-padded if fewer exist) ...]        -> 24 values

All positions are expressed *relative to the agent* (not absolute world
coordinates) so the policy generalizes across the arena instead of
memorizing positions, and are scaled down to roughly unit magnitude for the
network. Set `include_extra_obs=False` to get exactly the 24 values called
for in the spec; by default 6 extra values are appended (own HP fraction,
enemy HP fraction, own vx, vy, own position relative to the arena) because
without any self-state the agent cannot tell it's about to die/win, and -
this turned out not to be hypothetical - genuinely cannot tell it's
cornered against a wall: velocity alone doesn't reveal it (Tank.update_physics
clamps *position* at a wall but never zeros *velocity*, so a tank jammed
against a wall while still holding "forward" reads identically to one
actually accelerating in open space). A trained agent spent ~76% of its time
pinned against a wall with no way to perceive that fact; own-position is
what actually lets it learn to back off, paired with WALL_PENALTY below.
"""

import math

import numpy as np
import pygame

from game import settings as s
from game.entities import EnemyTank, Tank

ARENA_WIDTH = 900.0
ARENA_HEIGHT = 900.0
MAX_EPISODE_STEPS = 1200  # 20s at 60hz
DT = 1.0 / 60.0

MOVE_DELTA = (-1.0, 0.0, 1.0)

# The policy decides once every ACTION_REPEAT physics frames (60Hz / 4 = 15Hz).
# Sampling a fresh stochastic action every single frame made stochastic play
# visibly jittery next to the smooth argmax (deterministic) play, and with
# gamma=0.99 at 60Hz the agent could only "see" ~1.7s ahead - too short to
# learn anything tactical. At 15Hz the same gamma covers ~6.7s.
ACTION_REPEAT = 4

NUM_BULLETS_OBSERVED = 5
CORE_OBS_DIM = 4 + NUM_BULLETS_OBSERVED * 4  # 24
# hp, enemy hp, own vel (2), own pos (2), lead-aim dir (2), distance, reload
EXTRA_OBS_DIM = 10
FULL_OBS_DIM = CORE_OBS_DIM + EXTRA_OBS_DIM  # 34
# Indices of the lead-aim unit vector inside the full observation; the
# network's aim head outputs an angle offset relative to it.
LEAD_OBS_SLICE = slice(CORE_OBS_DIM + 6, CORE_OBS_DIM + 8)

POS_SCALE = 1.0 / 400.0
VEL_SCALE = 1.0 / s.TANK_MAX_SPEED

# Reward shaping. Winning/dealing damage is worth MORE than the penalty for
# losing/taking damage (not symmetric zero-sum) so that trading blows on
# fair-ish terms has positive expected value on average - without this edge,
# an opponent exactly as good as you (as in self-play) makes standing off
# and never engaging just as good an expected outcome as fighting. Cut
# again this round (0.05/2.5 -> 0.035/1.75, a further 30% off): with
# BULLET_DAMAGE doubled to 20 (see game/settings.py - also half the fire
# rate, RELOAD_TIME 0.25->0.5), a single hit now nets the dealer +2.4 but
# only costs the receiver -0.7.
DAMAGE_REWARD_SCALE = 0.12
DAMAGE_PENALTY_SCALE = 0.035
WIN_BONUS = 6.0
LOSE_PENALTY = 1.75

# A draw (timeout, nobody died) is worse than losing outright would be
# tolerable but not as bad as an actual loss - 70% of LOSE_PENALTY, charged
# once at episode end. Stacks with the per-step STALL_PENALTY below (which
# already taxes every timeout step-by-step); this adds a lump-sum cost
# specifically for reaching that outcome, since tanks were still spending a
# lot of time sitting at walls despite the per-step stall/wall penalties.
DRAW_PENALTY = 0.70 * LOSE_PENALTY

# Charged every step regardless of outcome, so a full-length timeout (no
# engagement at all) nets -4.8 - worse than most single-hit trades - instead
# of the free 0.0 it used to be. This is what actually makes "just avoid the
# identical mirror opponent" a losing strategy rather than a safe one.
STALL_PENALTY = 0.004

# Ramps linearly from 0 at WALL_MARGIN px away from a wall up to
# WALL_PENALTY right at the wall, charged every step - small enough not to
# scare the policy away from ever approaching the arena edge (sometimes the
# right tactical call), but enough to bias it away from *sitting* there
# indefinitely now that it can actually perceive the wall (see obs above).
# Doubled twice now (0.0015 -> 0.003 -> 0.006): confirmed via direct
# measurement that the previous value WAS being applied (near-wall steps
# averaged measurably more negative reward than open-field steps), it just
# wasn't strong enough - tanks still spent the large majority of their time
# at a wall.
WALL_MARGIN = 60.0
WALL_PENALTY = 0.006


def _wall_penalty(tank):
    width, height = tank._bounds()
    dist = min(
        tank.pos.x - tank.radius, (width - tank.radius) - tank.pos.x,
        tank.pos.y - tank.radius, (height - tank.radius) - tank.pos.y,
    )
    closeness = max(0.0, 1.0 - max(dist, 0.0) / WALL_MARGIN)
    return WALL_PENALTY * closeness


class RLTank(Tank):
    """A Tank driven by discrete/continuous PPO actions instead of keyboard/mouse.

    Colors default to the player's blue so DuelEnv/play_full_game look the
    same as before; SelfPlayEnv overrides them (blue for seat a, red for seat
    b) purely so a --separate-networks match is visually distinguishable when
    watched - the color has no effect on physics or policy behavior."""

    def __init__(self, pos, arena_size, color=None, barrel_color=None, bullet_color=None):
        super().__init__(pos, color or s.PLAYER_COLOR, barrel_color or s.PLAYER_BARREL_COLOR,
                          bullet_color or s.BULLET_PLAYER_COLOR, arena_size=arena_size)

    lead_angle = 0.0  # set by _build_obs each time this tank's obs is built

    def apply_action(self, move_x_idx, move_y_idx, aim_offset, shoot, dt=DT):
        """One physics frame of an action. `aim_offset` is an angle (radians,
        array-like of length 1) relative to the lead-aim direction from the
        most recent observation."""
        direction = pygame.Vector2(MOVE_DELTA[move_x_idx], MOVE_DELTA[move_y_idx])
        self.apply_thrust(direction, dt)
        self.angle = self.lead_angle + float(aim_offset[0])
        return self.shoot() if shoot else None

    def can_shoot_within(self, frames):
        """True if the reload finishes during the next `frames` frames, i.e.
        a shoot decision held for that long actually fires."""
        return self.reload_timer <= (frames - 1) * DT + 1e-9


def lead_direction(shooter, target):
    """Unit vector the shooter should fire along to hit `target` if it keeps
    its current velocity (bullets inherit 30% of the shooter's velocity, see
    Tank.shoot). Falls back to aiming straight at the target."""
    r = target.pos - shooter.pos
    v = target.velocity - shooter.velocity * 0.3
    a = v.dot(v) - s.BULLET_SPEED ** 2
    b = 2 * r.dot(v)
    c = r.dot(r)
    disc = b * b - 4 * a * c
    t = 0.0
    if disc >= 0 and abs(a) > 1e-9:
        roots = [(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)]
        positive = [x for x in roots if x > 0]
        t = min(positive) if positive else 0.0
    aim = r + v * t
    if aim.length_squared() < 1e-9:
        return pygame.Vector2(1, 0)
    return aim.normalize()


def _build_obs(viewer, other, bullets, include_extra_obs):
    """`viewer`'s own observation: `other`'s relative position/velocity plus
    `other`'s 5 closest bullets, everything expressed relative to `viewer`.
    Free function (not a method) so both DuelEnv (agent's view of the
    scripted enemy) and SelfPlayEnv (each side's view of the other) can
    share it - self-play just calls this twice with the roles swapped."""
    present = other is not None and other.alive
    rel = (other.pos - viewer.pos) if present else pygame.Vector2(0, 0)
    other_vel = other.velocity if present else pygame.Vector2(0, 0)
    core = [
        rel.x * POS_SCALE, rel.y * POS_SCALE,
        other_vel.x * VEL_SCALE, other_vel.y * VEL_SCALE,
    ]

    lead = lead_direction(viewer, other) if present else pygame.Vector2(
        math.cos(viewer.angle), math.sin(viewer.angle))
    viewer.lead_angle = math.atan2(lead.y, lead.x)

    # Every bullet the viewer didn't fire is a threat (1v1: the other tank's;
    # full game: any enemy's).
    other_bullets = [b for b in bullets if b.owner is not viewer and b.alive]
    other_bullets.sort(key=lambda b: viewer.pos.distance_to(b.pos))
    for b in other_bullets[:NUM_BULLETS_OBSERVED]:
        brel = b.pos - viewer.pos
        core.extend([
            brel.x * POS_SCALE, brel.y * POS_SCALE,
            b.velocity.x * VEL_SCALE, b.velocity.y * VEL_SCALE,
        ])
    missing = NUM_BULLETS_OBSERVED - len(other_bullets[:NUM_BULLETS_OBSERVED])
    core.extend([0.0] * (missing * 4))

    if not include_extra_obs:
        return np.asarray(core, dtype=np.float32)

    width, height = viewer._bounds()
    extra = [
        viewer.hp / viewer.max_hp,
        (other.hp / other.max_hp) if present else 0.0,
        viewer.velocity.x * VEL_SCALE,
        viewer.velocity.y * VEL_SCALE,
        (viewer.pos.x / width) * 2.0 - 1.0,   # own position relative to the
        (viewer.pos.y / height) * 2.0 - 1.0,  # arena: -1/+1 = at a wall, 0 = center
        lead.x, lead.y,
        rel.length() * POS_SCALE,
        viewer.reload_timer / s.RELOAD_TIME,  # 0 = ready to fire
    ]
    return np.asarray(core + extra, dtype=np.float32)


def _resolve_bullet_collisions(tanks, bullets):
    """Returns {tank: hits_landed_by_that_tank_this_step}."""
    hits = {t: 0 for t in tanks}
    for bullet in bullets:
        if not bullet.alive:
            continue
        for tank in tanks:
            if tank is bullet.owner or not tank.alive:
                continue
            if bullet.pos.distance_to(tank.pos) <= bullet.radius + tank.radius:
                tank.take_damage(bullet.damage)
                bullet.alive = False
                if bullet.owner in hits:
                    hits[bullet.owner] += 1
                break
    return hits


def _resolve_circle_overlap(a, b, damage_per_second, dt):
    if not a.alive or not b.alive:
        return
    delta = a.pos - b.pos
    dist = delta.length()
    min_dist = a.radius + b.radius
    if dist >= min_dist:
        return
    if dist < 1e-6:
        delta = pygame.Vector2(1, 0)
        dist = 1.0
    overlap = min_dist - dist
    normal = delta / dist
    push = normal * (overlap / 2)
    a.pos += push
    b.pos -= push
    a.take_damage(damage_per_second * dt)
    b.take_damage(damage_per_second * dt)


class DuelEnv:
    """A single agent-vs-scripted-enemy episode. Mimics the standard
    reset()/step() gym API without depending on gym."""

    def __init__(self, include_extra_obs=True, seed=None):
        self.include_extra_obs = include_extra_obs
        self.obs_dim = FULL_OBS_DIM if include_extra_obs else CORE_OBS_DIM
        self.arena_size = (ARENA_WIDTH, ARENA_HEIGHT)
        self.rng = np.random.default_rng(seed)
        self.agent = None
        self.enemy = None
        self.bullets = []
        self.steps = 0
        self.episode_return = 0.0
        self.reset()

    # ---------- gym-like API ----------

    def reset(self):
        margin = 120.0
        agent_pos = self._rand_pos(margin)
        enemy_pos = self._rand_pos(margin)
        while agent_pos.distance_to(enemy_pos) < 250.0:
            enemy_pos = self._rand_pos(margin)

        self.agent = RLTank(agent_pos, self.arena_size)
        self.enemy = EnemyTank(enemy_pos, arena_size=self.arena_size)
        self.bullets = []
        self.steps = 0
        self.episode_return = 0.0
        self.episode_damage_dealt = 0.0
        self.episode_damage_taken = 0.0
        self.shots_fired = 0
        self.shots_hit = 0
        return self._get_obs()

    def step(self, action):
        reward = 0.0
        done = won = False
        for _ in range(ACTION_REPEAT):
            r, done, won = self._frame(action)
            reward += r
            if done:
                break
        self.episode_return += reward
        info = {}
        if done:
            info["episode"] = {
                "return": self.episode_return,
                "length": self.steps,
                "won": won,
                "damage_dealt": self.episode_damage_dealt,
                "damage_taken": self.episode_damage_taken,
                "shots_fired": self.shots_fired,
                "shots_hit": self.shots_hit,
                "accuracy": self.shots_hit / self.shots_fired if self.shots_fired else 0.0,
            }
        return self._get_obs(), reward, done, info

    def _frame(self, action):
        hp_agent_before = self.agent.hp
        hp_enemy_before = self.enemy.hp

        bullet = self.agent.apply_action(
            action["move_x"], action["move_y"], action["aim"], action["shoot"]
        )
        if bullet:
            self.bullets.append(bullet)
            self.shots_fired += 1
        self.agent.update_physics(DT)

        enemy_bullet = self.enemy.update_ai(DT, [self.agent])
        if enemy_bullet:
            self.bullets.append(enemy_bullet)
        self.enemy.update_physics(DT)

        for b in self.bullets:
            b.update(DT)

        agent_hits, _ = self._handle_collisions()
        self.shots_hit += agent_hits
        self.bullets = [b for b in self.bullets if b.alive]

        self.steps += 1

        damage_dealt = max(0.0, hp_enemy_before - self.enemy.hp)
        damage_taken = max(0.0, hp_agent_before - self.agent.hp)
        self.episode_damage_dealt += damage_dealt
        self.episode_damage_taken += damage_taken
        reward = (damage_dealt * DAMAGE_REWARD_SCALE - damage_taken * DAMAGE_PENALTY_SCALE
                  - STALL_PENALTY - _wall_penalty(self.agent))

        if not self.enemy.alive:
            return reward + WIN_BONUS, True, True
        if not self.agent.alive:
            return reward - LOSE_PENALTY, True, False
        if self.steps >= MAX_EPISODE_STEPS:
            return reward - DRAW_PENALTY, True, False  # truncation/draw
        return reward, False, False

    # ---------- internals ----------

    def _rand_pos(self, margin):
        return pygame.Vector2(
            self.rng.uniform(margin, ARENA_WIDTH - margin),
            self.rng.uniform(margin, ARENA_HEIGHT - margin),
        )

    def _handle_collisions(self):
        """Returns (agent_hits, enemy_hits): bullet hits landed by each side this step."""
        hits = _resolve_bullet_collisions([self.agent, self.enemy], self.bullets)
        _resolve_circle_overlap(self.agent, self.enemy, s.TANK_BODY_DAMAGE, DT)
        return hits[self.agent], hits[self.enemy]

    def _get_obs(self):
        return _build_obs(self.agent, self.enemy, self.bullets, self.include_extra_obs)

    def agent_can_shoot(self):
        """Whether the agent's shoot decision is actually live this decision
        (reload completes within the next ACTION_REPEAT frames) rather than a
        guaranteed no-op mid-cooldown. Peeked
        BEFORE step() so PPO can mask the shoot head's log_prob/entropy
        consistently at both action-selection and update time - see
        ActorCritic.evaluate()."""
        return self.agent.can_shoot_within(ACTION_REPEAT)


class SelfPlayEnv:
    """Two independently policy-controlled RLTanks (`a` and `b`) fight each
    other, instead of one RLTank vs. the scripted EnemyTank. Both seats'
    observations and rewards come back from every step() call; feeding both
    to the SAME network (shared weights) is what makes this "self-play" -
    whatever either seat learns is immediately the other seat's knowledge
    too, since they're literally the same parameters. Reward shaping mirrors
    DuelEnv exactly (damage dealt/taken, win/lose bonus), computed
    symmetrically for each seat from its own point of view.

    Note: because the two seats are drawn from the same policy, aggregate
    win_rate/damage stats across many self-play episodes are tautologically
    ~50%/symmetric (one seat's win is the other's loss) - see rl/eval.py for
    the actual progress signal to watch during self-play.
    """

    def __init__(self, include_extra_obs=True, seed=None):
        self.include_extra_obs = include_extra_obs
        self.obs_dim = FULL_OBS_DIM if include_extra_obs else CORE_OBS_DIM
        self.arena_size = (ARENA_WIDTH, ARENA_HEIGHT)
        self.rng = np.random.default_rng(seed)
        self.a = None
        self.b = None
        self.bullets = []
        self.steps = 0
        self.return_a = 0.0
        self.return_b = 0.0
        self.reset()

    def reset(self):
        margin = 120.0
        pos_a = self._rand_pos(margin)
        pos_b = self._rand_pos(margin)
        while pos_a.distance_to(pos_b) < 250.0:
            pos_b = self._rand_pos(margin)

        self.a = RLTank(pos_a, self.arena_size)
        self.b = RLTank(pos_b, self.arena_size, color=s.ENEMY_COLOR,
                         barrel_color=s.ENEMY_BARREL_COLOR, bullet_color=s.BULLET_ENEMY_COLOR)
        self.bullets = []
        self.steps = 0
        self.return_a = 0.0
        self.return_b = 0.0
        self.dmg_dealt_a = self.dmg_taken_a = 0.0
        self.dmg_dealt_b = self.dmg_taken_b = 0.0
        self.shots_fired_a = self.shots_hit_a = 0
        self.shots_fired_b = self.shots_hit_b = 0
        return self._obs_a(), self._obs_b()

    def step(self, action_a, action_b):
        reward_a = reward_b = 0.0
        done = won_a = won_b = False
        for _ in range(ACTION_REPEAT):
            ra, rb, done, won_a, won_b = self._frame(action_a, action_b)
            reward_a += ra
            reward_b += rb
            if done:
                break

        self.return_a += reward_a
        self.return_b += reward_b

        info = {}
        if done:
            info["episode_a"] = {
                "return": self.return_a, "length": self.steps, "won": won_a,
                "damage_dealt": self.dmg_dealt_a, "damage_taken": self.dmg_taken_a,
                "shots_fired": self.shots_fired_a, "shots_hit": self.shots_hit_a,
                "accuracy": self.shots_hit_a / self.shots_fired_a if self.shots_fired_a else 0.0,
            }
            info["episode_b"] = {
                "return": self.return_b, "length": self.steps, "won": won_b,
                "damage_dealt": self.dmg_dealt_b, "damage_taken": self.dmg_taken_b,
                "shots_fired": self.shots_fired_b, "shots_hit": self.shots_hit_b,
                "accuracy": self.shots_hit_b / self.shots_fired_b if self.shots_fired_b else 0.0,
            }

        return self._obs_a(), self._obs_b(), reward_a, reward_b, done, info

    def _frame(self, action_a, action_b):
        hp_a0, hp_b0 = self.a.hp, self.b.hp

        bullet_a = self.a.apply_action(
            action_a["move_x"], action_a["move_y"], action_a["aim"], action_a["shoot"]
        )
        if bullet_a:
            self.bullets.append(bullet_a)
            self.shots_fired_a += 1
        bullet_b = self.b.apply_action(
            action_b["move_x"], action_b["move_y"], action_b["aim"], action_b["shoot"]
        )
        if bullet_b:
            self.bullets.append(bullet_b)
            self.shots_fired_b += 1

        self.a.update_physics(DT)
        self.b.update_physics(DT)
        for bullet in self.bullets:
            bullet.update(DT)

        hits = _resolve_bullet_collisions([self.a, self.b], self.bullets)
        _resolve_circle_overlap(self.a, self.b, s.TANK_BODY_DAMAGE, DT)
        self.shots_hit_a += hits[self.a]
        self.shots_hit_b += hits[self.b]
        self.bullets = [bl for bl in self.bullets if bl.alive]

        self.steps += 1

        # Only two tanks exist, so a's damage dealt is exactly b's damage
        # taken (and vice versa) - no separate bookkeeping needed.
        dealt_a = max(0.0, hp_b0 - self.b.hp)
        dealt_b = max(0.0, hp_a0 - self.a.hp)
        self.dmg_dealt_a += dealt_a
        self.dmg_taken_a += dealt_b
        self.dmg_dealt_b += dealt_b
        self.dmg_taken_b += dealt_a

        reward_a = (dealt_a * DAMAGE_REWARD_SCALE - dealt_b * DAMAGE_PENALTY_SCALE
                    - STALL_PENALTY - _wall_penalty(self.a))
        reward_b = (dealt_b * DAMAGE_REWARD_SCALE - dealt_a * DAMAGE_PENALTY_SCALE
                    - STALL_PENALTY - _wall_penalty(self.b))

        done = False
        won_a = won_b = False
        if not self.b.alive:
            reward_a += WIN_BONUS
            reward_b -= LOSE_PENALTY
            done, won_a = True, True
        elif not self.a.alive:
            reward_b += WIN_BONUS
            reward_a -= LOSE_PENALTY
            done, won_b = True, True
        elif self.steps >= MAX_EPISODE_STEPS:
            reward_a -= DRAW_PENALTY
            reward_b -= DRAW_PENALTY
            done = True  # truncation/draw
        return reward_a, reward_b, done, won_a, won_b

    def _rand_pos(self, margin):
        return pygame.Vector2(
            self.rng.uniform(margin, ARENA_WIDTH - margin),
            self.rng.uniform(margin, ARENA_HEIGHT - margin),
        )

    def _obs_a(self):
        return _build_obs(self.a, self.b, self.bullets, self.include_extra_obs)

    def _obs_b(self):
        return _build_obs(self.b, self.a, self.bullets, self.include_extra_obs)

    def can_shoot_a(self):
        return self.a.can_shoot_within(ACTION_REPEAT)

    def can_shoot_b(self):
        return self.b.can_shoot_within(ACTION_REPEAT)


class VecSelfPlayEnv:
    """Wraps n_envs SelfPlayEnv instances as 2*n_envs "virtual" single-agent
    parallel environments: seat A of every env, then seat B of every env.
    Both seats are driven by the same shared policy, so from PPO's point of
    view this is just ordinary on-policy rollout collection with twice as
    many parallel environments - exposes the identical (n_envs, obs_dim,
    reset(), step(actions), drain_episode_stats()) surface as VecDuelEnv, so
    rl/ppo.py needs no changes to support self-play."""

    def __init__(self, n_envs, include_extra_obs=True, seed=0):
        self.envs = [SelfPlayEnv(include_extra_obs=include_extra_obs, seed=seed + i)
                     for i in range(n_envs)]
        self.obs_dim = self.envs[0].obs_dim
        self.pair_count = n_envs
        self.n_envs = 2 * n_envs
        self.completed_episodes = []

    def reset(self):
        n = self.pair_count
        obs_a = np.zeros((n, self.obs_dim), dtype=np.float32)
        obs_b = np.zeros((n, self.obs_dim), dtype=np.float32)
        for i, env in enumerate(self.envs):
            obs_a[i], obs_b[i] = env.reset()
        return np.concatenate([obs_a, obs_b], axis=0)

    def can_shoot_mask(self):
        """Matches the (2*n_envs,) obs layout: seat A's masks, then seat B's."""
        a = np.array([env.can_shoot_a() for env in self.envs], dtype=np.float32)
        b = np.array([env.can_shoot_b() for env in self.envs], dtype=np.float32)
        return np.concatenate([a, b])

    def step(self, actions):
        n = self.pair_count
        actions_a = {k: v[:n] for k, v in actions.items()}
        actions_b = {k: v[n:] for k, v in actions.items()}

        obs_a = np.zeros((n, self.obs_dim), dtype=np.float32)
        obs_b = np.zeros((n, self.obs_dim), dtype=np.float32)
        rewards = np.zeros(2 * n, dtype=np.float32)
        dones = np.zeros(2 * n, dtype=np.bool_)

        for i, env in enumerate(self.envs):
            action_a = {k: v[i] for k, v in actions_a.items()}
            action_b = {k: v[i] for k, v in actions_b.items()}
            oa, ob, ra, rb, done, info = env.step(action_a, action_b)
            if done:
                self.completed_episodes.append(info["episode_a"])
                self.completed_episodes.append(info["episode_b"])
                oa, ob = env.reset()
            obs_a[i], obs_b[i] = oa, ob
            rewards[i], rewards[n + i] = ra, rb
            dones[i] = dones[n + i] = done

        return np.concatenate([obs_a, obs_b], axis=0), rewards, dones

    def drain_episode_stats(self):
        stats = self.completed_episodes
        self.completed_episodes = []
        return stats


class VecTwoPlayerEnv:
    """Like VecSelfPlayEnv, but for two INDEPENDENT networks (e.g. --self-play
    --separate-networks): keeps seat A's and seat B's observations/rewards in
    separate arrays instead of concatenating them into one shared batch,
    since they're no longer going through the same forward pass. n_envs is
    the number of simultaneous matches (pairs), not doubled."""

    def __init__(self, n_envs, include_extra_obs=True, seed=0):
        self.envs = [SelfPlayEnv(include_extra_obs=include_extra_obs, seed=seed + i)
                     for i in range(n_envs)]
        self.obs_dim = self.envs[0].obs_dim
        self.n_envs = n_envs
        self.completed_episodes_a = []
        self.completed_episodes_b = []

    def reset(self):
        obs_a = np.zeros((self.n_envs, self.obs_dim), dtype=np.float32)
        obs_b = np.zeros((self.n_envs, self.obs_dim), dtype=np.float32)
        for i, env in enumerate(self.envs):
            obs_a[i], obs_b[i] = env.reset()
        return obs_a, obs_b

    def can_shoot_mask_a(self):
        return np.array([env.can_shoot_a() for env in self.envs], dtype=np.float32)

    def can_shoot_mask_b(self):
        return np.array([env.can_shoot_b() for env in self.envs], dtype=np.float32)

    def step(self, actions_a, actions_b):
        obs_a = np.zeros((self.n_envs, self.obs_dim), dtype=np.float32)
        obs_b = np.zeros((self.n_envs, self.obs_dim), dtype=np.float32)
        rewards_a = np.zeros(self.n_envs, dtype=np.float32)
        rewards_b = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=np.bool_)

        for i, env in enumerate(self.envs):
            action_a = {k: v[i] for k, v in actions_a.items()}
            action_b = {k: v[i] for k, v in actions_b.items()}
            oa, ob, ra, rb, done, info = env.step(action_a, action_b)
            if done:
                self.completed_episodes_a.append(info["episode_a"])
                self.completed_episodes_b.append(info["episode_b"])
                oa, ob = env.reset()
            obs_a[i], obs_b[i] = oa, ob
            rewards_a[i], rewards_b[i] = ra, rb
            dones[i] = done

        return obs_a, obs_b, rewards_a, rewards_b, dones

    def drain_episode_stats(self):
        stats_a, stats_b = self.completed_episodes_a, self.completed_episodes_b
        self.completed_episodes_a, self.completed_episodes_b = [], []
        return stats_a, stats_b
