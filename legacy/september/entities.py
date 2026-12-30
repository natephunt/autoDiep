import math
import random

import pygame

from . import settings as s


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


class Bullet(Entity):
    def __init__(self, pos, velocity, damage, owner, color, arena_size=None):
        super().__init__(pos, s.BULLET_RADIUS, color, 1)
        self.velocity = pygame.Vector2(velocity)
        self.damage = damage
        self.owner = owner
        self.age = 0.0
        self.arena_size = arena_size

    def update(self, dt):
        self.pos += self.velocity * dt
        self.age += dt
        if self.age >= s.BULLET_LIFETIME:
            self.alive = False
        width, height = self.arena_size or (s.WORLD_WIDTH, s.WORLD_HEIGHT)
        if not (0 <= self.pos.x <= width and 0 <= self.pos.y <= height):
            self.alive = False

    def draw(self, surf, cam_offset):
        p = self.pos - cam_offset
        pygame.draw.circle(surf, self.color, p, self.radius)
        pygame.draw.circle(surf, s.BLACK, p, self.radius, 1)


class Shape(Entity):
    """Passive destructible obstacle (square / triangle / pentagon)."""

    def __init__(self, pos, kind):
        radius, hp, score_value, sides = s.SHAPE_STATS[kind]
        color = {
            "square": s.SQUARE_COLOR,
            "triangle": s.TRIANGLE_COLOR,
            "pentagon": s.PENTAGON_COLOR,
        }[kind]
        super().__init__(pos, radius, color, hp)
        self.kind = kind
        self.sides = sides
        self.score_value = score_value
        self.angle = random.uniform(0, 360)
        self.spin = random.uniform(-40, 40)

    def update(self, dt):
        self.angle = (self.angle + self.spin * dt) % 360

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
    """Base class for player and enemy tanks."""

    def __init__(self, pos, color, barrel_color, bullet_color, arena_size=None):
        super().__init__(pos, s.TANK_RADIUS, color, s.TANK_MAX_HP)
        self.barrel_color = barrel_color
        self.bullet_color = bullet_color
        self.velocity = pygame.Vector2(0, 0)
        self.angle = 0.0  # radians, facing/aim direction
        self.reload_timer = 0.0
        self.time_since_hit = 999.0
        self.score = 0
        # (width, height) of the playable area this tank is confined to.
        # None means "use the main game's full WORLD_WIDTH/HEIGHT" - lets the
        # small RL training arena and the full game share the same physics.
        self.arena_size = arena_size

    def _bounds(self):
        return self.arena_size or (s.WORLD_WIDTH, s.WORLD_HEIGHT)

    def apply_thrust(self, direction, dt):
        if direction.length_squared() > 0:
            direction = direction.normalize()
            self.velocity += direction * s.TANK_ACCEL * dt
        speed = self.velocity.length()
        if speed > s.TANK_MAX_SPEED:
            self.velocity.scale_to_length(s.TANK_MAX_SPEED)

    def update_physics(self, dt):
        width, height = self._bounds()
        self.pos += self.velocity * dt
        self.velocity -= self.velocity * min(s.TANK_FRICTION * dt, 1.0)
        self.pos.x = clamp(self.pos.x, self.radius, width - self.radius)
        self.pos.y = clamp(self.pos.y, self.radius, height - self.radius)

        self.reload_timer = max(0.0, self.reload_timer - dt)
        self.time_since_hit += dt
        if self.time_since_hit >= s.TANK_REGEN_DELAY and self.hp < self.max_hp:
            self.hp = min(self.max_hp, self.hp + s.TANK_REGEN_RATE * dt)

    def take_damage(self, amount):
        super().take_damage(amount)
        self.time_since_hit = 0.0

    def can_shoot(self):
        return self.reload_timer <= 0.0

    def shoot(self):
        """Return a new Bullet fired from the barrel tip, or None if reloading."""
        if not self.can_shoot():
            return None
        self.reload_timer = s.RELOAD_TIME
        direction = pygame.Vector2(math.cos(self.angle), math.sin(self.angle))
        tip = self.pos + direction * (self.radius + s.BULLET_RADIUS + 4)
        velocity = direction * s.BULLET_SPEED + self.velocity * 0.3
        self.velocity -= direction * (s.RECOIL_FORCE)
        return Bullet(tip, velocity, s.BULLET_DAMAGE, self, self.bullet_color, arena_size=self.arena_size)

    def draw(self, surf, cam_offset):
        p = self.pos - cam_offset
        direction = pygame.Vector2(math.cos(self.angle), math.sin(self.angle))
        barrel_len = self.radius + 20
        barrel_width = 14
        barrel_end = p + direction * barrel_len
        perp = pygame.Vector2(-direction.y, direction.x) * (barrel_width / 2)
        poly = [p + perp, p - perp, barrel_end - perp, barrel_end + perp]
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
