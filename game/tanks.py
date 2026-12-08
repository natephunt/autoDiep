"""Tank classes as data, ported from diepcustom's TankDefinitions.json.

A class is a body (view range) plus a list of barrels. Each barrel has a
position on the tank, a reload multiplier and phase delay, recoil, and the
bullet it fires (multipliers on the stat-derived bullet health / damage /
speed / lifetime, and a scatter rate: shots spread uniformly within
+-5 * scatter degrees). Sizes are diep units (tank radius 50); entities.py
converts them with settings.UNIT.

Upgrade tiers are compressed from diep's 15/30/45 to 7/14/20 (MAX_LEVEL 20).
Only tier 2 exists so far.
"""

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BulletDef:
    health: float = 1.0
    damage: float = 1.0
    speed: float = 1.0
    scatter: float = 1.0
    life: float = 1.0
    size_ratio: float = 1.0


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
    bullet: BulletDef = BulletDef()


@dataclass(frozen=True)
class TankDef:
    name: str
    tier: int
    barrels: tuple
    field_factor: float = 1.0   # < 1 sees farther (diep FOV = 0.55 * field_factor)
    upgrades: tuple = field(default_factory=tuple)


TIER_LEVELS = {2: 7, 3: 14, 4: 20}

TANKS = {
    "Basic": TankDef("Basic", 1, (BarrelDef(),),
                     upgrades=("Twin", "Sniper", "Machine Gun", "Flank Guard")),
    "Twin": TankDef("Twin", 2, (
        BarrelDef(offset=-26, recoil=0.75, bullet=BulletDef(health=0.9, damage=0.65)),
        BarrelDef(offset=26, delay=0.5, recoil=0.75, bullet=BulletDef(health=0.9, damage=0.65)),
    )),
    "Sniper": TankDef("Sniper", 2, (
        BarrelDef(length=110, reload=1.5, recoil=3, bullet=BulletDef(speed=1.5, scatter=0.3)),
    ), field_factor=0.9),
    "Machine Gun": TankDef("Machine Gun", 2, (
        BarrelDef(reload=0.5, trapezoid=True, bullet=BulletDef(damage=0.7, scatter=3)),
    )),
    "Flank Guard": TankDef("Flank Guard", 2, (
        BarrelDef(),
        BarrelDef(angle=math.pi, length=80),
    )),
}

CLASS_NAMES = list(TANKS)          # index = class id used in observations
N_CLASSES = len(CLASS_NAMES)
