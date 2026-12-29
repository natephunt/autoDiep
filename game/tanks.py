"""Tank classes as data, ported from diepcustom's TankDefinitions.json.

A class is a body (view range) plus a list of barrels. Each barrel has a
position on the tank, a reload multiplier and phase delay, recoil, and the
bullet it fires (multipliers on the stat-derived bullet health / damage /
speed / lifetime, and a scatter rate: shots spread uniformly within
+-5 * scatter degrees). Sizes are diep units (tank radius 50); entities.py
converts them with settings.UNIT.

Upgrade tiers are at diep's levels 15/30/45 in free-for-all, compressed to
7/14/20 in the battle royale (MAX_LEVEL 20). Tiers 2-3 are in (bullet
classes, Trapper, Smasher, Overseer), plus four tier-4 bullet classes:
Triplet, Ranger, Streamliner, Annihilator. Every number matches diepcustom's
TankDefinitions.json (checked field by field on 2026-11-26). New classes
are appended to TANKS so older class ids keep their meaning (warm starts
map the old one-hot columns over by position).
"""

import math
from dataclasses import dataclass, field

from .settings import FFA


@dataclass(frozen=True)
class BulletDef:
    health: float = 1.0
    damage: float = 1.0
    speed: float = 1.0
    scatter: float = 1.0
    life: float = 1.0
    size_ratio: float = 1.0
    trap: bool = False       # no thrust after launch: slows to a stop and sits there
    drone: bool = False      # steered: goes where its owner aims, circles it otherwise
    absorb: float = 1.0      # diep absorbtionFactor: how much knockback it takes (and gives)


@dataclass(frozen=True)
class BarrelDef:
    angle: float = 0.0       # radians, relative to where the tank aims
    offset: float = 0.0      # sideways offset (diep units)
    length: float = 95.0     # from tank centre to muzzle (diep units)
    width: float = 42.0      # bullet radius = width / 2 * size_ratio
    delay: float = 0.0       # firing phase, fraction of the reload period
    reload: float = 1.0
    recoil: float = 1.0
    trapezoid: bool = False  # drawn flaring toward the muzzle (Machine Gun)
    launcher: bool = False   # trap launcher drawn on the muzzle (Trapper)
    drone_count: int = 0     # drone spawners: most drones alive from this barrel
    bullet: BulletDef = BulletDef()


@dataclass(frozen=True)
class TankDef:
    name: str
    tier: int
    barrels: tuple
    field_factor: float = 1.0   # < 1 sees farther (diep FOV = 0.55 * field_factor)
    upgrades: tuple = field(default_factory=tuple)
    stat_max: tuple = None      # per-stat caps (settings.STAT_NAMES order); None = STAT_MAX each
    max_drones: int = 0         # drone classes: total of the barrels' drone_count


TIER_LEVELS = {2: 15, 3: 30, 4: 45} if FFA else {2: 7, 3: 14, 4: 20}

TANKS = {
    "Basic": TankDef("Basic", 1, (BarrelDef(),),
                     upgrades=("Twin", "Sniper", "Machine Gun", "Flank Guard", "Smasher")),
    "Twin": TankDef("Twin", 2, (
        BarrelDef(offset=-26, recoil=0.75, bullet=BulletDef(health=0.9, damage=0.65)),
        BarrelDef(offset=26, delay=0.5, recoil=0.75, bullet=BulletDef(health=0.9, damage=0.65)),
    ), upgrades=("Triple Shot", "Quad Tank", "Twin Flank")),
    "Sniper": TankDef("Sniper", 2, (
        BarrelDef(length=110, reload=1.5, recoil=3, bullet=BulletDef(speed=1.5, scatter=0.3)),
    ), field_factor=0.9, upgrades=("Assassin", "Overseer", "Hunter", "Trapper")),
    "Machine Gun": TankDef("Machine Gun", 2, (
        BarrelDef(reload=0.5, trapezoid=True, bullet=BulletDef(damage=0.7, scatter=3)),
    ), upgrades=("Destroyer", "Gunner")),
    "Flank Guard": TankDef("Flank Guard", 2, (
        BarrelDef(),
        BarrelDef(angle=math.pi, length=80),
    ), upgrades=("Tri-Angle", "Quad Tank", "Twin Flank")),
    # ---- tier 3 (level TIER_LEVELS[3]) ----
    "Triple Shot": TankDef("Triple Shot", 3, (
        BarrelDef(angle=-math.pi / 4, bullet=BulletDef(damage=0.7)),
        BarrelDef(angle=math.pi / 4, bullet=BulletDef(damage=0.7)),
        BarrelDef(bullet=BulletDef(damage=0.7)),
    ), upgrades=("Triplet",)),
    "Quad Tank": TankDef("Quad Tank", 3, tuple(
        BarrelDef(angle=k * math.pi / 2, bullet=BulletDef(damage=0.75))   # all four fire together
        for k in range(4))),
    "Twin Flank": TankDef("Twin Flank", 3, tuple(
        BarrelDef(angle=a, offset=o, delay=d, bullet=BulletDef(damage=0.5))
        for a in (0.0, math.pi) for o, d in ((-26, 0.0), (26, 0.5)))),
    "Assassin": TankDef("Assassin", 3, (
        BarrelDef(length=120, reload=2, recoil=3, bullet=BulletDef(speed=1.5, scatter=0.3)),
    ), field_factor=0.8, upgrades=("Ranger",)),
    "Hunter": TankDef("Hunter", 3, (   # long thin barrel drawn under the short wide one
        BarrelDef(length=110, width=42, reload=2.5, recoil=0.3,
                  bullet=BulletDef(size_ratio=0.7, speed=1.4, damage=0.75, scatter=0.3)),
        BarrelDef(length=95, width=56.7, reload=2.5, delay=0.2, recoil=0.3,
                  bullet=BulletDef(size_ratio=0.7, speed=1.4, damage=0.75, scatter=0.3)),
    ), field_factor=0.85, upgrades=("Streamliner",)),
    "Destroyer": TankDef("Destroyer", 3, (
        BarrelDef(width=71.4, reload=4, recoil=15,
                  bullet=BulletDef(health=2, damage=3, speed=0.7, absorb=0.1)),
    ), upgrades=("Annihilator",)),
    "Gunner": TankDef("Gunner", 3, (
        BarrelDef(length=65, width=25.2, offset=-32, delay=0.5, recoil=0.2,
                  bullet=BulletDef(health=0.45, damage=0.5, speed=1.1)),
        BarrelDef(length=65, width=25.2, offset=32, delay=0.75, recoil=0.2,
                  bullet=BulletDef(health=0.45, damage=0.5, speed=1.1)),
        BarrelDef(length=85, width=25.2, offset=-17, recoil=0.2,
                  bullet=BulletDef(health=0.45, damage=0.5, speed=1.1)),
        BarrelDef(length=85, width=25.2, offset=17, delay=0.25, recoil=0.2,
                  bullet=BulletDef(health=0.45, damage=0.5, speed=1.1)),
    ), upgrades=("Streamliner",)),
    "Tri-Angle": TankDef("Tri-Angle", 3, (   # rear barrels are boosters: weak shots, big recoil
        BarrelDef(recoil=0.2),
        BarrelDef(angle=math.radians(150), length=80, delay=0.5, recoil=2.5,
                  bullet=BulletDef(damage=0.2, life=0.5)),
        BarrelDef(angle=math.radians(210), length=80, delay=0.5, recoil=2.5,
                  bullet=BulletDef(damage=0.2, life=0.5)),
    )),
    # ---- stage 2: traps and body damage ----
    "Trapper": TankDef("Trapper", 3, (
        BarrelDef(length=60, launcher=True, reload=1.5,
                  bullet=BulletDef(health=2, damage=1, speed=2, life=8, size_ratio=0.8,
                                   trap=True)),   # life 8 = 24 s
    ), field_factor=0.9),
    "Smasher": TankDef("Smasher", 3, (),   # no gun: rams. Body stats go to 10, gun stats to 0
                       stat_max=(10, 10, 10, 0, 0, 0, 0, 10), field_factor=0.9),
    # ---- stage 3: drones ----
    "Overseer": TankDef("Overseer", 3, tuple(
        BarrelDef(angle=a, length=70, reload=6, trapezoid=True, drone_count=4,
                  bullet=BulletDef(health=2, damage=0.7, speed=0.8, drone=True))
        for a in (-math.pi / 2, math.pi / 2)), field_factor=0.9, max_drones=8),
    # ---- tier 4 (level TIER_LEVELS[4]); diepcustom's TankDefinitions.json ----
    "Triplet": TankDef("Triplet", 4, (   # three forward barrels: two short outer, one long middle
        BarrelDef(offset=-26, length=80, delay=0.5, recoil=0.5, bullet=BulletDef(health=0.7, damage=0.6)),
        BarrelDef(offset=26, length=80, delay=0.5, recoil=0.5, bullet=BulletDef(health=0.7, damage=0.6)),
        BarrelDef(recoil=0.5, bullet=BulletDef(health=0.7, damage=0.6)),
    )),
    "Ranger": TankDef("Ranger", 4, (     # Assassin's gun, sees much farther
        BarrelDef(length=120, reload=2, recoil=3, bullet=BulletDef(speed=1.5, scatter=0.3)),
    ), field_factor=0.7),
    "Streamliner": TankDef("Streamliner", 4, tuple(   # five stacked barrels, a stream of small shots
        BarrelDef(length=110 - 10 * k, delay=0.2 * k, recoil=0.2,
                  bullet=BulletDef(size_ratio=0.7, damage=0.2, speed=1.1, scatter=0.3, life=0.8))
        for k in range(5)), field_factor=0.85),
    "Annihilator": TankDef("Annihilator", 4, (   # Destroyer with an even bigger gun
        BarrelDef(width=96.6, reload=4, recoil=17,
                  bullet=BulletDef(health=2, damage=3, speed=0.7, absorb=0.05)),
    )),
}

CLASS_NAMES = list(TANKS)          # index = class id used in observations
N_CLASSES = len(CLASS_NAMES)
