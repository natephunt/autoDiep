import math
import random

import pygame

from . import settings as s
from .tanks import TANKS, TIER_LEVELS, BarrelDef

NO_GUN = BarrelDef()   # stands in for the main barrel of gunless classes (Smasher)


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


class Entity:
    """Base class for anything that lives in the world and can be destroyed."""

    def __init__(self, pos, radius, color, hp):
        self.pos = pygame.Vector2(pos)
        self.radius = radius
        self.color = color
        self.hp = hp
        self.max_hp = hp
        self.alive = True

    def take_damage(self, amount):
        if not self.alive:
            return
        self.hp -= amount
        if self.hp <= 0:
            self.hp = 0
            self.alive = False

    def draw_health_bar(self, surf, cam_offset):
        if self.hp >= self.max_hp:
            return
        w = self.radius * 2
        x = self.pos.x - cam_offset.x - self.radius
        y = self.pos.y - cam_offset.y - self.radius - 12
        pygame.draw.rect(surf, s.HEALTH_BG, (x, y, w, 6))
        frac = clamp(self.hp / self.max_hp, 0.0, 1.0)
        pygame.draw.rect(surf, s.HEALTH_FG, (x, y, w * frac, 6))


def ticks(dt):
    """Frame time in diep server ticks."""
    return dt * s.TPS


class Bullet(Entity):
    """diep bullet: launched fast, then thrusts along its firing heading every
    tick while friction slows it toward a lower cruise speed. Its health is
    the owner's Bullet Penetration, so it can stay in contact for several
    ticks (getting knocked back and pushing in again) and hit repeatedly."""

    def __init__(self, pos, heading, owner, bdef, radius, color, arena_size=None, jitter=0.5):
        st = owner.stats
        hp = (2 + 1.5 * st[4]) * bdef.health * s.HP_SCALE
        super().__init__(pos, radius, color, hp)
        self.heading = pygame.Vector2(heading)
        self.accel = (20 + 3 * st[3]) * bdef.speed
        # diep launch speed: accel + 30 - rand * scatter (traps: accel / 2 + 30;
        # drones: a third of the bullet's)
        launch = (self.accel / 2 if bdef.trap else self.accel) + 30 - jitter * bdef.scatter
        if bdef.drone:
            launch /= 3
        self.velocity = self.heading * (launch * s.VU)
        self.damage = (7 + 3 * st[5]) * bdef.damage * s.HP_SCALE      # per tick of contact
        # diep pushFactor / absorbtionFactor (drones push a flat 4)
        self.push = 4.0 if bdef.drone else (7 / 3 + st[5]) * bdef.damage * bdef.absorb
        self.absorb = bdef.absorb
        self.owner = owner
        self.age = 0.0
        self.life = s.DIEP_BULLET_LIFE * bdef.life
        self.arena_size = arena_size
        self.trap = bdef.trap

    def update(self, dt):
        k = ticks(dt)
        if not self.trap:
            self.velocity += self.heading * (0.1 * self.accel * s.VU * k)
        self.pos += self.velocity * dt
        self.velocity *= s.FRICTION ** k
        self.age += dt
        if self.age >= self.life:
            self.alive = False
        width, height = self.arena_size or (s.WORLD_WIDTH, s.WORLD_HEIGHT)
        if not (-50 <= self.pos.x <= width + 50 and -50 <= self.pos.y <= height + 50):
            self.alive = False

    def draw(self, surf, cam_offset):
        p = self.pos - cam_offset
        if self.trap:     # three-pointed star
            a0 = math.atan2(self.heading.y, self.heading.x)
            pts = []
            for i in range(6):
                r = self.radius * (1.3 if i % 2 == 0 else 0.5)
                a = a0 + i * math.pi / 3
                pts.append((p.x + r * math.cos(a), p.y + r * math.sin(a)))
            pygame.draw.polygon(surf, self.color, pts)
            pygame.draw.polygon(surf, s.BLACK, pts, 1)
            return
        pygame.draw.circle(surf, self.color, p, self.radius)
        pygame.draw.circle(surf, s.BLACK, p, self.radius, 1)


class Drone(Bullet):
    """Overseer drone (diepcustom Drone.ts): lives until killed (or its
    owner dies), thrusts toward its owner's drone_goal while the owner holds
    fire. Otherwise its AI goes for the nearest tank or shape within 900
    diep units of the owner (the world lists them in owner.drone_prey), and
    with nothing there it circles the owner. Takes full damage from bullets
    (diep damage multiplier 1, not a bullet's 0.25)."""

    ORBIT = 3.0          # orbit radius, in owner radii
    AI_RANGE = 900 * s.UNIT

    def __init__(self, *a, barrel=0, **k):
        super().__init__(*a, **k)
        self.home = self.owner.drones     # a respawned owner gets a new list
        self.barrel = barrel              # spawner index (each holds drone_count)
        self.phase = self.owner.rng.uniform(0, 2 * math.pi)

    def update(self, dt):
        o = self.owner
        if not o.alive or o.drones is not self.home:
            self.alive = False
            return
        k = ticks(dt)
        self.age += dt
        goal = o.drone_goal
        if goal is None and o.drone_prey:
            goal = min(o.drone_prey, key=lambda e: e.pos.distance_squared_to(self.pos)).pos
        if goal is None:
            a = self.phase + self.age * 1.2
            goal = o.pos + pygame.Vector2(math.cos(a), math.sin(a)) * (o.radius * self.ORBIT)
        to = goal - self.pos
        if to.length_squared() > 1:
            self.heading = to.normalize()
        self.velocity += self.heading * (0.1 * self.accel * s.VU * k)
        self.pos += self.velocity * dt
        self.velocity *= s.FRICTION ** k
        width, height = self.arena_size or (s.WORLD_WIDTH, s.WORLD_HEIGHT)
        self.pos.x = clamp(self.pos.x, 0, width)
        self.pos.y = clamp(self.pos.y, 0, height)

    def draw(self, surf, cam_offset):
        p = self.pos - cam_offset
        d = self.heading
        side = pygame.Vector2(-d.y, d.x)
        r = self.radius * 1.2
        pts = [p + d * r, p - d * r * 0.6 + side * r * 0.85, p - d * r * 0.6 - side * r * 0.85]
        pygame.draw.polygon(surf, self.color, pts)
        pygame.draw.polygon(surf, s.BLACK, pts, 1)


def bullet_travel(accel, t):
    """Distance (px) a bullet with this accel covers t seconds after launch,
    and its speed then (continuous form of Bullet.update, average launch)."""
    c = -math.log(s.FRICTION) * s.TPS
    v0 = (accel + 29.5) * s.VU
    vss = 0.1 * accel * s.VU * s.TPS / c
    e = math.exp(-c * t)
    return vss * t + (v0 - vss) * (1 - e) / c, vss + (v0 - vss) * e


class Shape(Entity):
    """Passive destructible obstacle (square / triangle / pentagon). Gets
    knocked around by collisions like everything else."""

    def __init__(self, pos, kind):
        radius, hp, dmg, push, absorb = s.DIEP_SHAPES[kind]
        sides = {"square": 4, "triangle": 3, "pentagon": 5}[kind]
        color = {
            "square": s.SQUARE_COLOR,
            "triangle": s.TRIANGLE_COLOR,
            "pentagon": s.PENTAGON_COLOR,
        }[kind]
        super().__init__(pos, radius, color, hp)
        self.kind = kind
        self.sides = sides
        self.damage, self.push, self.absorb = dmg, push, absorb
        self.velocity = pygame.Vector2(0, 0)
        self.angle = random.uniform(0, 360)
        self.spin = random.uniform(-40, 40)
        self.arena_size = None

    def update(self, dt):
        self.angle = (self.angle + self.spin * dt) % 360
        if self.velocity.x or self.velocity.y:
            self.pos += self.velocity * dt
            self.velocity *= s.FRICTION ** ticks(dt)
            if self.velocity.length_squared() < 1.0:
                self.velocity.update(0, 0)
            if self.arena_size:
                w, h = self.arena_size
                self.pos.x = clamp(self.pos.x, self.radius, w - self.radius)
                self.pos.y = clamp(self.pos.y, self.radius, h - self.radius)

    def points(self):
        pts = []
        for i in range(self.sides):
            a = math.radians(self.angle + i * 360 / self.sides)
            pts.append((self.pos.x + math.cos(a) * self.radius,
                         self.pos.y + math.sin(a) * self.radius))
        return pts

    def draw(self, surf, cam_offset):
        pts = [(x - cam_offset.x, y - cam_offset.y) for x, y in self.points()]
        pygame.draw.polygon(surf, self.color, pts)
        pygame.draw.polygon(surf, s.BLACK, pts, 2)
        self.draw_health_bar(surf, cam_offset)


class Tank(Entity):
    """Base class for all tanks. Carries level/xp/stat upgrades; every stat
    that matters in combat is a property derived from `self.stats`, using
    diep's own formulas (see settings "diep.io physics")."""

    def __init__(self, pos, color, barrel_color, bullet_color, arena_size=None):
        super().__init__(pos, s.TANK_RADIUS, color, 50 * s.HP_SCALE)
        self.barrel_color = barrel_color
        self.bullet_color = bullet_color
        self.velocity = pygame.Vector2(0, 0)
        self.push, self.absorb = s.DEFAULT_PUSH, s.DEFAULT_ABSORB
        self.angle = 0.0  # radians, facing/aim direction
        self.time_since_hit = 999.0
        self.score = 0
        self.xp = 0.0
        self.level = 1
        self.stat_points = 0
        self.stats = [0] * len(s.STAT_NAMES)
        self.kills = 0
        self.rng = random
        self.drones = []         # this life's drones (Overseer)
        self.drone_goal = None   # where drones head; set by the world each frame
        self.drone_prey = []     # drone AI targets near this tank; set by the world each frame
        self.class_path = None   # bots: classes to evolve along on their own (World.set_class_path)
        self.set_class("Basic")
        # (width, height) of the playable area this tank is confined to.
        # None means "use the main game's full WORLD_WIDTH/HEIGHT".
        self.arena_size = arena_size

    # ---------- leveling ----------

    def add_xp(self, amount):
        self.xp += amount
        self.score = int(self.xp)
        while self.level < s.MAX_LEVEL and self.xp >= s.xp_for_level(self.level + 1):
            self.level += 1
            self.stat_points += s.stat_point_at(self.level)
            self._refresh_max_hp()

    # ---------- classes ----------

    def set_class(self, name):
        self.cls = TANKS[name]
        # Per-barrel shoot cycle (diep ShootCycle, in seconds): a barrel
        # fires when pos >= period * (1 + delay), then resets to
        # period * delay; with the trigger released pos rests at period.
        self.barrel_pos = [None] * len(self.cls.barrels)

    def class_options(self):
        """Classes this tank can evolve into right now."""
        if not s.CLASSES_ENABLED:
            return []
        return [n for n in self.cls.upgrades if self.level >= TIER_LEVELS[TANKS[n].tier]]

    def evolve(self, name):
        if name in self.class_options():
            self.set_class(name)
            return True
        return False

    @property
    def scale(self):  # diep grows tanks 1% per level
        return 1.01 ** (self.level - 1)

    @property
    def view_half(self):
        """Half width/height of what this tank sees, px. diep: FOV =
        0.55 * field_factor / 1.01^((level-1)/2), view ~ 1/FOV."""
        k = 1.01 ** ((self.level - 1) / 2) / self.cls.field_factor
        return s.VIEW_HALF_W * k, s.VIEW_HALF_H * k

    def can_upgrade(self, stat):
        return self.stat_points > 0 and self.stats[stat] < self.stat_cap(stat)

    def stat_cap(self, stat):
        caps = self.cls.stat_max
        return s.STAT_MAX if caps is None else caps[stat]

    def upgrade(self, stat):
        if not self.can_upgrade(stat):
            return False
        self.stats[stat] += 1
        self.stat_points -= 1
        self._refresh_max_hp()
        return True

    def _refresh_max_hp(self):
        frac = self.hp / self.max_hp
        self.max_hp = (50 + 2 * (self.level - 1) + 20 * self.stats[1]) * s.HP_SCALE
        self.hp = frac * self.max_hp
        self.radius = s.TANK_RADIUS * self.scale

    # ---------- derived stats (diep formulas) ----------

    @property
    def regen_per_tick(self):
        return (self.max_hp * 4 * self.stats[0] + self.max_hp) / 25000

    @property
    def damage(self):  # body damage per tick of contact (before the multiplier)
        return (5 + self.stats[2]) * s.HP_SCALE

    @property
    def main_barrel(self):
        return self.cls.barrels[0] if self.cls.barrels else NO_GUN

    @property
    def bullet_accel(self):  # main barrel, diep units/tick; cruise ~0.95x this
        return (20 + 3 * self.stats[3]) * self.main_barrel.bullet.speed

    @property
    def bullet_radius(self):  # main barrel, px
        b = self.main_barrel
        return b.width / 2 * b.bullet.size_ratio * s.UNIT * self.scale

    @property
    def bullet_speed(self):  # cruise speed, px/s (for reference / normalizing)
        return bullet_travel(self.bullet_accel, 99)[1]

    @property
    def reload_time(self):
        return s.RELOAD_TIME * 0.914 ** self.stats[6]

    @property
    def move_speed(self):  # diep units/tick of thrust; higher levels are slower
        return 2.55 * 1.07 ** self.stats[7] / 1.015 ** (self.level - 1)

    @property
    def max_speed(self):  # top speed, px/s
        k = ticks(1 / s.FPS)
        return self.move_speed * s.VU * k / (1 - s.FRICTION ** k)

    # ---------- physics ----------

    def _bounds(self):
        return self.arena_size or (s.WORLD_WIDTH, s.WORLD_HEIGHT)

    def apply_thrust(self, direction, dt):
        if direction.length_squared() > 0:
            self.velocity += direction.normalize() * (self.move_speed * s.VU * ticks(dt))

    def update_physics(self, dt):
        width, height = self._bounds()
        k = ticks(dt)
        self.pos += self.velocity * dt
        self.velocity *= s.FRICTION ** k
        self.pos.x = clamp(self.pos.x, self.radius, width - self.radius)
        self.pos.y = clamp(self.pos.y, self.radius, height - self.radius)

        self.time_since_hit += dt
        if self.hp < self.max_hp:
            regen = self.regen_per_tick
            if self.time_since_hit >= s.REGEN_BOOST_DELAY:
                regen += self.max_hp / 250
            self.hp = min(self.max_hp, self.hp + regen * k)

    def take_damage(self, amount):
        super().take_damage(amount)
        self.time_since_hit = 0.0

    @property
    def reload_timer(self):
        """Seconds until the next barrel would fire if the trigger is held."""
        period = self.reload_time
        best = float("inf")
        for bd, pos in zip(self.cls.barrels, self.barrel_pos):
            r = period * bd.reload
            pos = r if pos is None else pos
            best = min(best, max(0.0, r * (1 + bd.delay) - pos))
        return best

    def can_shoot(self):
        return self.reload_timer <= 0.0

    def fire(self, trigger, dt):
        """Advance every barrel's shoot cycle by one frame; returns the
        bullets fired. Call every frame, trigger held or not."""
        out = []
        period = self.reload_time
        if self.cls.max_drones:
            self.drones[:] = [d for d in self.drones if d.alive]   # in place: drones hold this list
        for i, bd in enumerate(self.cls.barrels):
            r = period * bd.reload
            pos = r if self.barrel_pos[i] is None else self.barrel_pos[i]
            if bd.bullet.drone:            # spawners run by themselves, up to drone_count each
                if sum(d.barrel == i for d in self.drones) >= bd.drone_count:
                    self.barrel_pos[i] = min(pos + dt, r)
                    continue
                if pos >= r * (1 + bd.delay):
                    d = self._shoot_barrel(bd, i)
                    self.drones.append(d)
                    out.append(d)
                    pos = r * bd.delay
                self.barrel_pos[i] = pos + dt
                continue
            if pos >= r and not trigger:
                pos = r
            elif pos >= r * (1 + bd.delay):
                out.append(self._shoot_barrel(bd))
                pos = r * bd.delay
            self.barrel_pos[i] = pos + dt
        return out

    def _shoot_barrel(self, bd, index=0):
        rng = self.rng
        scatter = math.radians(bd.bullet.scatter * 10 * (rng.random() - 0.5))
        ang = self.angle + bd.angle + scatter
        direction = pygame.Vector2(math.cos(ang), math.sin(ang))
        side = pygame.Vector2(-direction.y, direction.x)
        k = s.UNIT * self.scale
        tip = self.pos + direction * (bd.length * k) + side * (bd.offset * k)
        self.velocity -= direction * (bd.recoil * 2 * s.VU)
        extra = {"barrel": index} if bd.bullet.drone else {}
        cls = Drone if bd.bullet.drone else Bullet
        return cls(tip, direction, self, bd.bullet, bd.width / 2 * bd.bullet.size_ratio * k,
                   self.bullet_color, arena_size=self.arena_size, jitter=rng.random(), **extra)

    def shoot(self):
        """Legacy single-shot helper (old 1v1 code): fire if ready."""
        bullets = self.fire(True, 0.0)
        return bullets[0] if bullets else None

    def draw(self, surf, cam_offset):
        p = self.pos - cam_offset
        k = s.UNIT * self.scale
        if not self.cls.barrels:     # Smasher: spiked hexagon base
            pts = [(p.x + self.radius * 1.15 * math.cos(self.angle + i * math.pi / 3),
                    p.y + self.radius * 1.15 * math.sin(self.angle + i * math.pi / 3)) for i in range(6)]
            pygame.draw.polygon(surf, (85, 85, 85), pts)
            pygame.draw.polygon(surf, s.BLACK, pts, 2)
        for bd in self.cls.barrels:
            ang = self.angle + bd.angle
            d = pygame.Vector2(math.cos(ang), math.sin(ang))
            side = pygame.Vector2(-d.y, d.x)
            base = p + side * (bd.offset * k)
            tip = base + d * (bd.length * k)
            w0 = bd.width * k / 2
            w1 = w0 * (1.6 if bd.trapezoid else 1.0)
            poly = [base + side * w0, base - side * w0, tip - side * w1, tip + side * w1]
            pygame.draw.polygon(surf, self.barrel_color, poly)
            pygame.draw.polygon(surf, s.BLACK, poly, 2)
            if bd.launcher:           # trap launcher: flares out past the barrel
                tip2 = tip + d * (24 * k)
                poly = [tip + side * w0, tip - side * w0, tip2 - side * w0 * 1.6, tip2 + side * w0 * 1.6]
                pygame.draw.polygon(surf, self.barrel_color, poly)
                pygame.draw.polygon(surf, s.BLACK, poly, 2)

        pygame.draw.circle(surf, self.color, p, self.radius)
        pygame.draw.circle(surf, s.BLACK, p, self.radius, 2)
        self.draw_health_bar(surf, cam_offset)


class Player(Tank):
    def __init__(self, pos, arena_size=None):
        super().__init__(pos, s.PLAYER_COLOR, s.PLAYER_BARREL_COLOR, s.BULLET_PLAYER_COLOR,
                          arena_size=arena_size)

    def handle_input(self, keys, mouse_world_pos, dt):
        direction = pygame.Vector2(0, 0)
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            direction.y -= 1
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            direction.y += 1
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            direction.x -= 1
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            direction.x += 1
        self.apply_thrust(direction, dt)

        aim = mouse_world_pos - self.pos
        if aim.length_squared() > 0:
            self.angle = math.atan2(aim.y, aim.x)


class EnemyTank(Tank):
    """Simple AI: wander around a home point, chase + shoot targets in sight range."""

    def __init__(self, pos, arena_size=None):
        super().__init__(pos, s.ENEMY_COLOR, s.ENEMY_BARREL_COLOR, s.BULLET_ENEMY_COLOR,
                          arena_size=arena_size)
        self.home = pygame.Vector2(pos)
        self.wander_target = pygame.Vector2(pos)
        self.wander_timer = 0.0

    def pick_wander_target(self):
        width, height = self._bounds()
        angle = random.uniform(0, 2 * math.pi)
        dist = random.uniform(0, s.ENEMY_WANDER_RADIUS)
        offset = pygame.Vector2(math.cos(angle), math.sin(angle)) * dist
        target = self.home + offset
        target.x = clamp(target.x, self.radius, width - self.radius)
        target.y = clamp(target.y, self.radius, height - self.radius)
        self.wander_target = target
        self.wander_timer = random.uniform(2.0, 4.0)

    def update_ai(self, dt, targets):
        target = None
        best_dist = s.ENEMY_SIGHT_RANGE
        for t in targets:
            if not t.alive:
                continue
            d = self.pos.distance_to(t.pos)
            if d < best_dist:
                best_dist = d
                target = t

        new_bullet = None
        if target is not None:
            to_target = target.pos - self.pos
            self.angle = math.atan2(to_target.y, to_target.x)
            if best_dist > s.ENEMY_SHOOT_RANGE * 0.6:
                direction = to_target
            else:
                direction = pygame.Vector2(0, 0)
            self.apply_thrust(direction, dt)
            if best_dist <= s.ENEMY_SHOOT_RANGE:
                new_bullet = self.shoot()
        else:
            self.wander_timer -= dt
            if self.wander_timer <= 0 or self.pos.distance_to(self.wander_target) < 10:
                self.pick_wander_target()
            to_wander = self.wander_target - self.pos
            if to_wander.length_squared() > 1:
                self.angle = math.atan2(to_wander.y, to_wander.x)
            self.apply_thrust(to_wander, dt)

        return new_bullet
