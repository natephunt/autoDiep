"""Hand-written battle royale bot: farms shapes, fights tanks it can see,
stays inside the zone, spends stat points on a fixed build and picks a
random class when it can upgrade. Used as the
fallback opponent in the game and as the fixed yardstick in RL evaluation."""

import math
import random

import pygame

from . import settings as s
from .world import Control, lead_angle, visible

# Glass-cannon-ish build order; stats already at STAT_MAX are skipped.
BUILD = [5, 6, 4, 3, 7, 1, 0, 2]


class ScriptedBot:
    """herd=True: a training opponent that tries to push its target out of
    the zone, the way a human can. It fights normally until its target is
    within 400 px of the zone edge, then closes in from the zone-centre side
    and alternates real shots with near misses just inside the target, so
    dodging away carries the target outward. Not used in evaluation."""

    def __init__(self, seed=None, herd=False):
        self.rng = random.Random(seed)
        self.strafe = 1
        self.strafe_timer = 0.0
        self.herd = herd
        self.shot_flip = False

    def control(self, world, tank, dt):
        self.strafe_timer -= dt
        if self.strafe_timer <= 0:
            self.strafe = self.rng.choice((-1, 1))
            self.strafe_timer = self.rng.uniform(0.8, 2.0)

        options = tank.class_options()
        evolve = self.rng.choice(options) if options else None  # random class
        upgrade = None
        if tank.stat_points > 0:
            upgrade = next((st for st in BUILD if tank.can_upgrade(st)), None)

        enemy = _nearest(tank, [t for t in world.tanks if t.alive and t is not tank])
        move = pygame.Vector2(0, 0)
        angle, shoot = None, False
        if enemy is not None:
            angle = lead_angle(tank, enemy.pos, enemy.velocity, enemy.radius)
            to = enemy.pos - tank.pos
            d = to.length()
            inward = world.zone_center - enemy.pos
            to_edge = world.zone_radius - inward.length()      # target's distance inside the edge
            if self.herd and to_edge < 400 and inward.length_squared() > 1:
                inward = inward.normalize()
                # Close in from the zone-centre side of the target (so moving
                # away from us means moving out)...
                move += enemy.pos + inward * 260 - tank.pos
                # ...and alternate real shots with near misses on its inner
                # side, close enough that it dodges outward.
                self.shot_flip = not self.shot_flip
                if self.shot_flip:
                    aim = enemy.pos + inward * enemy.radius * 1.2
                    angle = lead_angle(tank, aim, enemy.velocity, enemy.radius)
            else:
                if d > 450:
                    move += to
                elif d < 250:
                    move -= to
                move += pygame.Vector2(-to.y, to.x) * self.strafe
            shoot = True
        else:
            shape = _nearest(tank, [sh for sh in world.shapes if sh.alive])
            if shape is not None:
                angle = lead_angle(tank, shape.pos, shape.velocity, shape.radius)
                to = shape.pos - tank.pos
                if to.length() > 220:
                    move += to
                shoot = True

        # Zone overrides everything once we're near its edge.
        to_center = world.zone_center - tank.pos
        if to_center.length() > world.zone_radius - 120:
            move = to_center.normalize() * 2 + (move.normalize() if move.length_squared() else move)

        return Control(move=(move.x, move.y), angle=angle, shoot=shoot, upgrade=upgrade,
                       evolve=evolve)


def _nearest(tank, things):
    """Nearest thing on the tank's screen (bots can't see off screen either)."""
    best, best_d = None, float("inf")
    for t in things:
        if not visible(tank, t):
            continue
        d = tank.pos.distance_squared_to(t.pos)
        if d < best_d:
            best, best_d = t, d
    return best
