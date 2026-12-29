"""Battle royale simulation shared by the playable game and RL training.

One match: N tanks, no respawns, shapes that respawn and give xp, a safe
zone that shrinks over time and damages anyone outside it. The game window
(game/game.py) and the training env (rl/br_env.py) both drive this exact
class, so a policy trained here sees identical rules when you play it.

Each tank is controlled by a `Control` per frame: move direction, aim angle,
trigger, and an optional stat upgrade.
"""

import math
import random

import numpy as np
import pygame

from . import settings as s
from .entities import Bullet, Drone, Shape, Tank, bullet_travel, ticks


class Control:
    __slots__ = ("move", "angle", "shoot", "upgrade", "evolve", "aim")

    def __init__(self, move=(0, 0), angle=None, shoot=False, upgrade=None, evolve=None, aim=None):
        self.move = move          # (dx, dy), any length; normalized by apply_thrust
        self.angle = angle        # radians, or None to keep the current one
        self.shoot = shoot
        self.upgrade = upgrade    # stat index 0..7, or None
        self.evolve = evolve      # class name to upgrade into, or None
        self.aim = aim            # world point drones go to (the mouse); None = pick from angle


_LEAD_SCAN = (0.1, 0.25, 0.45, 0.7, 1.0, 1.4, 1.9, 2.4, 3.0)


def lead_angle(shooter, target_pos, target_vel, target_radius=None):
    """Angle to fire at so a bullet meets a target holding its velocity.
    Bullets don't inherit the shooter's velocity and slow down over their
    flight (entities.bullet_travel), so find the first time the bullet's
    reach covers the target's distance: coarse scan to bracket it, then a
    few false-position steps. Targets it can't catch (diep tanks can outrun a
    slowed bullet) get aimed at the point of closest approach."""
    rx, ry = target_pos.x - shooter.pos.x, target_pos.y - shooter.pos.y
    vx, vy = target_vel.x, target_vel.y
    accel = shooter.bullet_accel
    if target_radius is None:
        target_radius = s.TANK_RADIUS

    # Count a hit as soon as the bullet gets within half the target's radius.
    reach = shooter.radius + shooter.bullet_radius * 1.5 + target_radius * 0.5

    def gap(t):  # > 0 once the bullet could have reached the target
        return bullet_travel(accel, t)[0] + reach - math.hypot(rx + vx * t, ry + vy * t)

    lo, glo = 0.0, gap(0.0)
    t = 0.0
    if glo < 0:
        best_t, best_g = 0.0, glo
        for hi in _LEAD_SCAN:
            ghi = gap(hi)
            if ghi >= 0:
                for _ in range(5):
                    t = hi - ghi * (hi - lo) / (ghi - glo)
                    g = gap(t)
                    if g < 0:
                        lo, glo = t, g
                    else:
                        hi, ghi = t, g
                break
            if ghi > best_g:
                best_t, best_g = hi, ghi
            lo, glo = hi, ghi
        else:
            t = best_t  # can't catch it: aim at the closest approach
    return math.atan2(ry + vy * t, rx + vx * t)


def visible(viewer, thing):
    """True if any part of `thing` is on `viewer`'s screen (a box centred
    on the viewer, Tank.view_half: screen size, larger for Sniper and at
    higher levels). Nothing off screen is shown to bots or the RL policy."""
    hw, hh = viewer.view_half
    return (abs(thing.pos.x - viewer.pos.x) <= hw + thing.radius
            and abs(thing.pos.y - viewer.pos.y) <= hh + thing.radius)


def respawn_level(level):
    """diepcustom: you come back as a Basic at min(level - 1, floor(sqrt(level)
    * 3.2796)), at least 1 (level 45 -> 22, 30 -> 17, 15 -> 12)."""
    return max(1, min(level - 1, math.floor(math.sqrt(level) * 3.2796)))


class World:
    """Battle royale by default; free-for-all when settings.FFA (no zone,
    respawns, bigger map). time_limit: FFA match length in seconds (None =
    endless, for the playable game)."""

    def __init__(self, n_tanks=s.BR_TANK_COUNT, size=None, seed=None, time_limit=s.FFA_MATCH_TIME):
        self.n_tanks = n_tanks
        self.ffa = s.FFA
        self.size = size or (s.FFA_WORLD_SIZE if self.ffa else s.BR_WORLD_SIZE)
        self.time_limit = time_limit
        self.rng = random.Random(seed)
        self.class_paths = {}    # slot -> class names that tank always evolves along (bots)
        self.reset()

    def set_class_path(self, slot, path):
        """Tank `slot` evolves along `path` (e.g. Twin, Triple Shot, Triplet)
        on its own as soon as it can, now and after every respawn; its
        controller's class picks are ignored. None = picks are its own."""
        if path:
            self.class_paths[slot] = tuple(path)
        else:
            self.class_paths.pop(slot, None)
        self.tanks[slot].class_path = self.class_paths.get(slot)
        self._follow_path(self.tanks[slot])

    def _spawn_setup(self, t):
        """Per-life setup shared by reset and respawn: the slot's class path,
        and (training, settings.FFA_SPAWN_LEVEL_SHARE) sometimes a head start
        at a random level so high-level play gets practised."""
        t.class_path = self.class_paths.get(t.idx)
        if self.ffa and s.FFA_SPAWN_LEVEL_SHARE > 0 and self.rng.random() < s.FFA_SPAWN_LEVEL_SHARE:
            t.add_xp(max(0.0, s.xp_for_level(self.rng.randint(2, s.MAX_LEVEL)) - t.xp))
        self._follow_path(t)

    @staticmethod
    def _follow_path(t):
        while t.class_path:
            nxt = next((n for n in t.class_options() if n in t.class_path), None)
            if nxt is None:
                return
            t.evolve(nxt)

    # ---------- setup ----------

    def reset(self):
        size = self.size
        self.time = 0.0
        self.done = False
        self.bullets = []
        self.tanks = []
        for i, pos in enumerate(self._spawn_points()):
            t = Tank(pos, s.ENEMY_COLOR, s.ENEMY_BARREL_COLOR, s.BULLET_ENEMY_COLOR,
                     arena_size=(size, size))
            t.idx = i
            t.angle = self.rng.uniform(-math.pi, math.pi)
            t.last_attacker = None
            t.rng = random.Random(self.rng.random())
            self.tanks.append(t)
            self._spawn_setup(t)
        self.shapes = []
        for kind, count in (s.FFA_SHAPE_COUNT if self.ffa else s.BR_SHAPE_COUNT).items():
            for _ in range(count):
                self._spawn_shape(kind)
        self.shape_respawns = []  # [seconds_left, kind]
        off = size * 0.2
        self.zone_center = pygame.Vector2(size / 2 + self.rng.uniform(-off, off),
                                          size / 2 + self.rng.uniform(-off, off))
        corners = [pygame.Vector2(x, y) for x in (0, size) for y in (0, size)]
        self.zone_start_radius = max(self.zone_center.distance_to(c) for c in corners)
        self.placement = [None] * self.n_tanks  # 1 = winner (battle royale only)
        self.respawn_at = [None] * self.n_tanks  # FFA: time a dead tank comes back
        self.deaths = [0] * self.n_tanks         # FFA: per slot, this match
        self._clear_frame_stats()

    def _spawn_points(self):
        margin, min_dist = 150, 350
        pts = []
        while len(pts) < self.n_tanks:
            p = pygame.Vector2(self.rng.uniform(margin, self.size - margin),
                               self.rng.uniform(margin, self.size - margin))
            if all(p.distance_to(q) >= min_dist for q in pts) or self.rng.random() < 0.01:
                pts.append(p)
        return pts

    def _spawn_shape(self, kind):
        pos = (self.rng.uniform(60, self.size - 60), self.rng.uniform(60, self.size - 60))
        shape = Shape(pos, kind)
        shape.arena_size = (self.size, self.size)
        shape.last_attacker = None
        self.shapes.append(shape)

    def _clear_frame_stats(self):
        n = self.n_tanks
        self.dealt = [0.0] * n   # damage dealt to other tanks this frame
        self.taken = [0.0] * n   # damage taken from any source this frame
        self.dealt_frac = [0.0] * n  # damage dealt, in victims' health bars
        self.xp_gained = [0.0] * n
        self.kills = [0] * n
        self.kill_levels = [0] * n   # sum of the levels of the tanks killed this frame
        self.died = [False] * n

    # ---------- queries ----------

    @property
    def zone_radius(self):
        if self.ffa:
            return 1e9      # no zone
        t = (self.time - s.ZONE_SHRINK_START) / (s.ZONE_SHRINK_END - s.ZONE_SHRINK_START)
        t = min(1.0, max(0.0, t))
        return self.zone_start_radius + (s.ZONE_FINAL_RADIUS - self.zone_start_radius) * t

    def alive_tanks(self):
        return [t for t in self.tanks if t.alive]

    # ---------- simulation ----------

    def step(self, controls, dt):
        """Advance one frame. `controls[i]` drives tank i (ignored if dead).
        Per-frame results are left in self.dealt/taken/xp_gained/kills/died."""
        if self.done:
            return
        self._clear_frame_stats()

        for tank, c in zip(self.tanks, controls):
            if not tank.alive:
                continue
            if c is None:
                tank.fire(False, dt)
                continue
            if tank.class_path:
                self._follow_path(tank)
            elif c.evolve is not None:
                tank.evolve(c.evolve)
            if c.upgrade is not None:
                tank.upgrade(c.upgrade)
            tank.apply_thrust(pygame.Vector2(c.move), dt)
            if c.angle is not None:
                tank.angle = c.angle
            if tank.cls.max_drones:
                tank.drone_goal = (pygame.Vector2(c.aim) if c.aim is not None else
                                   self._drone_goal(tank)) if c.shoot else None
                tank.drone_prey = [] if c.shoot else self._drone_prey(tank)
            self.bullets.extend(tank.fire(c.shoot, dt))

        for tank in self.tanks:
            if tank.alive:
                tank.update_physics(dt)
        for shape in self.shapes:
            shape.update(dt)
        for bullet in self.bullets:
            bullet.update(dt)

        self._zone_damage(dt)
        self._collisions(dt)
        self._resolve_deaths()

        self.bullets = [b for b in self.bullets if b.alive]
        self._respawn_shapes(dt)
        self.time += dt

        if self.ffa:
            self._respawn_tanks()
            if self.time_limit is not None and self.time >= self.time_limit:
                self.done = True
            return
        alive = sum(t.alive for t in self.tanks)
        if alive <= 1 or self.time >= s.BR_MATCH_TIME:
            survivors = [t for t in self.tanks if t.alive]
            if s.BR_RULES == "v2":
                # Time cap: rank survivors by health instead of a shared win.
                survivors.sort(key=lambda t: -t.hp / t.max_hp)
                for k, t in enumerate(survivors):
                    self.placement[t.idx] = k + 1
            else:
                for t in survivors:
                    self.placement[t.idx] = 1
            self.done = True

    def _drone_prey(self, tank):
        """diepcustom drone AI: living tanks and shapes within 900 diep units
        of the drones' owner (each drone then goes for the nearest)."""
        r2 = Drone.AI_RANGE ** 2
        return [e for group in (self.tanks, self.shapes) for e in group
                if e.alive and e is not tank and e.pos.distance_squared_to(tank.pos) <= r2]

    def _drone_goal(self, tank, cone=math.radians(25), default=400.0):
        """Where an aim-only controller (bots, the RL policy) sends its drones:
        the nearest visible tank, else shape, within `cone` of the aim
        direction; failing both, `default` px straight ahead."""
        d = pygame.Vector2(math.cos(tank.angle), math.sin(tank.angle))
        for group in ([t for t in self.tanks if t.alive and t is not tank], self.shapes):
            best, best_d = None, float("inf")
            for e in group:
                if not e.alive or not visible(tank, e):
                    continue
                to = e.pos - tank.pos
                dist = to.length()
                if dist < 1 or d.angle_to(to) is None:
                    continue
                if abs(math.radians((d.angle_to(to) + 180) % 360 - 180)) <= cone and dist < best_d:
                    best, best_d = e, dist
            if best is not None:
                return pygame.Vector2(best.pos)
        return tank.pos + d * default

    def _hurt_tank(self, victim, amount, attacker):
        if not victim.alive:
            return
        actual = min(amount, victim.hp)
        victim.take_damage(amount)
        self.taken[victim.idx] += actual
        if attacker is not None and attacker is not victim:
            victim.last_attacker = attacker
            self.dealt[attacker.idx] += actual
            self.dealt_frac[attacker.idx] += actual / victim.max_hp

    def _hurt_shape(self, shape, amount, attacker):
        if not shape.alive:
            return
        shape.take_damage(amount)
        shape.last_attacker = attacker
        if not shape.alive and attacker is not None and attacker.alive:
            xp = s.BR_SHAPE_XP[shape.kind]
            attacker.add_xp(xp)
            self.xp_gained[attacker.idx] += xp

    def _respawn_tanks(self):
        """FFA: bring dead tanks back as fresh level-1 Basics. The Tank object
        is re-initialised in place, so the game's player / bot references
        stay valid."""
        for t in self.tanks:
            if t.alive:
                continue
            if self.respawn_at[t.idx] is None:
                self.respawn_at[t.idx] = self.time + s.FFA_RESPAWN_DELAY
            elif self.time >= self.respawn_at[t.idx]:
                self.respawn_at[t.idx] = None
                colors = (t.color, t.barrel_color, t.bullet_color)
                idx, rng, level = t.idx, t.rng, t.level
                Tank.__init__(t, self._respawn_point(), *colors, arena_size=(self.size, self.size))
                t.idx, t.rng = idx, rng
                t.add_xp(s.xp_for_level(respawn_level(level)))
                self.placement[idx] = None   # (deaths are detected via placement)
                t.angle = self.rng.uniform(-math.pi, math.pi)
                t.last_attacker = None
                self._spawn_setup(t)

    def _respawn_point(self):
        """Of 40 random spots, the one farthest from any living tank."""
        live = [t.pos for t in self.tanks if t.alive]
        best, best_d = None, -1.0
        for _ in range(40):
            p = pygame.Vector2(self.rng.uniform(150, self.size - 150),
                               self.rng.uniform(150, self.size - 150))
            d = min((p.distance_to(q) for q in live), default=1e9)
            if d > best_d:
                best, best_d = p, d
            if d >= s.FFA_SPAWN_CLEARANCE and self.rng.random() < 0.5:
                break
        return best

    def _zone_damage(self, dt):
        if self.ffa:
            return
        r2 = self.zone_radius ** 2
        for t in self.tanks:
            if t.alive and t.pos.distance_squared_to(self.zone_center) > r2:
                dps = s.ZONE_DPS
                if s.BR_RULES == "v2":
                    dps = max(dps, s.ZONE_DPS_FRAC * t.max_hp)
                self._hurt_tank(t, dps * dt, None)

    def _collisions(self, dt):
        """diep collisions: every overlapping pair trades damage and pushes
        apart, every frame they overlap (see settings "diep.io physics").

        Positions don't move during this pass (only velocity and hp do), so
        the overlapping pairs are found up front with one numpy distance
        check, then resolved in the same order as the plain nested loops
        (tank rows: later tanks, shapes; bullet rows: tanks, later bullets,
        shapes). _contact re-checks the exact overlap and alive state, so the
        result is identical to checking every pair."""
        k = ticks(dt)
        tanks = [t for t in self.tanks if t.alive]
        bullets = [b for b in self.bullets if b.alive]
        shapes = [sh for sh in self.shapes if sh.alive]
        ents = tanks + bullets + shapes
        nt, nb = len(tanks), len(bullets)
        n = len(ents)
        if n < 2:
            return
        x = np.fromiter((e.pos.x for e in ents), float, n)
        y = np.fromiter((e.pos.y for e in ents), float, n)
        r = np.fromiter((e.radius for e in ents), float, n)
        own = np.fromiter((e.idx for e in tanks), int, nt)
        own = np.concatenate([own, np.fromiter((b.owner.idx for b in bullets), int, nb),
                              np.full(n - nt - nb, -1)])
        rows = nt + nb                     # shapes never start a pair
        dx = x[:rows, None] - x[None, :]
        dy = y[:rows, None] - y[None, :]
        rr = (r[:rows, None] + r[None, :]) * 1.0001 + 1e-6   # conservative
        cand = dx * dx + dy * dy < rr * rr
        cand &= own[:rows, None] != own[None, :]            # not own bullets
        idx = np.arange(n)
        # Same-kind pairs once (later column); tank rows skip bullet columns
        # (those pairs belong to the bullet's row).
        is_t, is_b = idx < nt, (idx >= nt) & (idx < rows)
        cand[:nt] &= (is_t & (idx > idx[:nt, None])) | ~(is_t | is_b)
        cand[nt:] &= ~is_b | (idx > idx[nt:rows, None])
        mult_t = (s.MULT_TANK_TANK, s.MULT_TANK_BULLET, s.MULT_TANK_SHAPE)
        mult_b = (s.MULT_TANK_BULLET, s.MULT_BULLET_BULLET, s.MULT_BULLET_SHAPE)
        hit = self._contact
        for i, j in zip(*np.nonzero(cand)):
            kind = 0 if j < nt else (1 if j < rows else 2)
            a, b = ents[i], ents[j]
            mult = (mult_t if i < nt else mult_b)[kind]
            if i >= nt and kind == 1 and (isinstance(a, Drone) or isinstance(b, Drone)):
                mult = s.MULT_DRONE_BULLET
            hit(a, b, mult, k)

    def _collisions_reference(self, dt):
        """Plain all-pairs version of _collisions (kept for tests)."""
        k = ticks(dt)
        tanks = [t for t in self.tanks if t.alive]
        shapes = self.shapes
        bullets = self.bullets
        hit = self._contact
        for i, a in enumerate(tanks):
            for b in tanks[i + 1:]:
                hit(a, b, s.MULT_TANK_TANK, k)
            for sh in shapes:
                hit(a, sh, s.MULT_TANK_SHAPE, k)
        for i, bl in enumerate(bullets):
            for t in tanks:
                if t is not bl.owner:
                    hit(bl, t, s.MULT_TANK_BULLET, k)
            for other in bullets[i + 1:]:
                if other.owner is not bl.owner:
                    drone = isinstance(bl, Drone) or isinstance(other, Drone)
                    hit(bl, other, s.MULT_DRONE_BULLET if drone else s.MULT_BULLET_BULLET, k)
            for sh in shapes:
                hit(bl, sh, s.MULT_BULLET_SHAPE, k)

    def _contact(self, a, b, mult, k):
        if not (a.alive and b.alive):
            return
        dx, dy = a.pos.x - b.pos.x, a.pos.y - b.pos.y
        rr = a.radius + b.radius
        if dx > rr or dx < -rr or dy > rr or dy < -rr:
            return
        d2 = dx * dx + dy * dy
        if d2 >= rr * rr:
            return
        if d2 < 1e-9:
            nx, ny = 1.0, 0.0
        else:
            dist = math.sqrt(d2)
            nx, ny = dx / dist, dy / dist
        # Knockback: each is pushed away by the other's push factor.
        imp = s.VU * k
        ka, kb = a.absorb * b.push * imp, b.absorb * a.push * imp
        a.velocity.x += nx * ka; a.velocity.y += ny * ka
        b.velocity.x -= nx * kb; b.velocity.y -= ny * kb
        # Damage, scaled together so neither side overkills.
        da, db = a.damage * mult * k, b.damage * mult * k   # a->b, b->a
        f = 1.0
        if db > a.hp:
            f = a.hp / db
        if da > b.hp:
            f = min(f, b.hp / da)
        self._hurt(b, da * f, a)
        self._hurt(a, db * f, b)

    @staticmethod
    def _credit(source):
        """The tank responsible for damage from `source` (None for shapes)."""
        if isinstance(source, Tank):
            return source
        if isinstance(source, Bullet):
            return source.owner
        return None

    def _hurt(self, victim, amount, source):
        if isinstance(victim, Tank):
            self._hurt_tank(victim, amount, self._credit(source))
        elif isinstance(victim, Shape):
            self._hurt_shape(victim, amount, self._credit(source))
        else:
            victim.take_damage(amount)

    def _resolve_deaths(self):
        newly_dead = [t for t in self.tanks if not t.alive and self.placement[t.idx] is None]
        if not newly_dead:
            return
        # Everyone who dies on the same frame shares the same placement.
        place = sum(t.alive for t in self.tanks) + 1
        for t in newly_dead:
            self.placement[t.idx] = place
            self.died[t.idx] = True
            self.deaths[t.idx] += 1
            killer = t.last_attacker
            if killer is not None and killer.alive:
                self.kill_levels[killer.idx] += t.level
                # FFA (diep): the killer gets the score of the victim's level;
                # battle royale: a share of the victim's xp.
                xp = (s.xp_for_level(t.level) if self.ffa else
                      t.xp * s.KILL_XP_SHARE + s.KILL_XP_BASE)
                killer.add_xp(xp)
                killer.kills += 1
                self.xp_gained[killer.idx] += xp
                self.kills[killer.idx] += 1

    def _respawn_shapes(self, dt):
        for shape in self.shapes:
            if not shape.alive:
                self.shape_respawns.append([s.SHAPE_RESPAWN_DELAY, shape.kind])
        self.shapes = [sh for sh in self.shapes if sh.alive]
        for entry in self.shape_respawns:
            entry[0] -= dt
        for _, kind in [e for e in self.shape_respawns if e[0] <= 0]:
            self._spawn_shape(kind)
        self.shape_respawns = [e for e in self.shape_respawns if e[0] > 0]
