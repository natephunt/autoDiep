"""Tunable constants for the game. No leveling/evolution system by design."""

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
FPS = 60

WORLD_WIDTH = 4000
WORLD_HEIGHT = 4000

# --- Colors ---
BG_COLOR = (26, 26, 26)
GRID_COLOR = (40, 40, 40)
BORDER_COLOR = (200, 60, 60)

PLAYER_COLOR = (0, 178, 225)
PLAYER_BARREL_COLOR = (140, 140, 140)
ENEMY_COLOR = (245, 66, 84)
ENEMY_BARREL_COLOR = (140, 140, 140)

SQUARE_COLOR = (255, 200, 50)
TRIANGLE_COLOR = (255, 90, 90)
PENTAGON_COLOR = (90, 140, 255)

BULLET_PLAYER_COLOR = (0, 178, 225)
BULLET_ENEMY_COLOR = (245, 66, 84)

WHITE = (255, 255, 255)
BLACK = (10, 10, 10)
HEALTH_BG = (60, 60, 60)
HEALTH_FG = (60, 200, 60)

# --- Tank stats (fixed, no leveling) ---
TANK_RADIUS = 22
TANK_MAX_HP = 100
TANK_MAX_SPEED = 260.0       # px/s
TANK_ACCEL = 1000.0          # px/s^2
TANK_FRICTION = 6.0          # velocity damping factor
TANK_BODY_DAMAGE = 8         # contact damage dealt per second while touching
TANK_REGEN_DELAY = 5.0       # seconds since last damage before regen starts
TANK_REGEN_RATE = 4.0        # hp per second

BULLET_RADIUS = 7
BULLET_SPEED = 480.0
BULLET_DAMAGE = 20
BULLET_LIFETIME = 1.4        # seconds
RELOAD_TIME = 1.0            # seconds between shots (halved fire rate: each shot matters more)
RECOIL_FORCE = 60.0

# --- Shapes (passive targets) ---
# kind -> (radius, hp, score_value, sides)
SHAPE_STATS = {
    "square": (16, 25, 10, 4),
    "triangle": (18, 40, 25, 3),
    "pentagon": (30, 100, 100, 5),
}
SHAPE_COUNT = {
    "square": 26,
    "triangle": 14,
    "pentagon": 6,
}
SHAPE_BODY_DAMAGE = 8
SHAPE_RESPAWN_DELAY = 4.0

# --- Enemy AI ---
ENEMY_COUNT = 5
ENEMY_RESPAWN_DELAY = 3.0
ENEMY_SIGHT_RANGE = 480.0
ENEMY_SHOOT_RANGE = 380.0
ENEMY_WANDER_RADIUS = 260.0

CAMERA_SMOOTH = 8.0

# --- Battle royale ---
# One match: BR_TANK_COUNT tanks, no respawns, a shrinking safe zone. Shared
# by the playable game (game/game.py) and RL training (rl/br_env.py) through
# game/world.py, so both run the exact same rules.
BR_TANK_COUNT = 10
BR_WORLD_SIZE = 2400
BR_SHAPE_COUNT = {"square": 40, "triangle": 20, "pentagon": 8}
BR_SHAPE_XP = {"square": 10, "triangle": 25, "pentagon": 130}
BR_MATCH_TIME = 150.0          # hard cap, seconds
ZONE_SHRINK_START = 15.0       # seconds before the zone starts closing
ZONE_SHRINK_END = 120.0        # zone reaches its final radius here
ZONE_FINAL_RADIUS = 150.0
ZONE_DPS = 15.0                # damage per second outside the zone

# Battle royale rule versions (AUTODIEP_BR_RULES, read at import):
#   v1  zone does a flat ZONE_DPS; at the time cap every survivor is 1st.
#   v2  zone does max(ZONE_DPS, ZONE_DPS_FRAC x max hp) per second, so
#       sitting outside it kills any tank in ~17 s whatever its level; at the
#       time cap survivors are ranked by health (no shared win for hiding).
import os as _os
BR_RULES = _os.environ.get("AUTODIEP_BR_RULES", "v1")
assert BR_RULES in ("v1", "v2"), BR_RULES
ZONE_DPS_FRAC = 0.06

# --- Free-for-all (AUTODIEP_MODE=ffa, or main.py --ffa) ---
# Like diep's FFA: no zone, a bigger map, dead tanks respawn at level 1 as
# Basic. Training worlds reset every FFA_MATCH_TIME seconds; the playable
# game runs without a limit. Read at import, so child processes inherit it.
import os as _os
GAME_MODE = _os.environ.get("AUTODIEP_MODE", "br")
assert GAME_MODE in ("br", "ffa"), GAME_MODE
FFA = GAME_MODE == "ffa"
FFA_WORLD_SIZE = 3400          # ~2x the battle royale map's area
FFA_SHAPE_COUNT = {"square": 80, "triangle": 40, "pentagon": 16}   # 2x, same density
FFA_RESPAWN_DELAY = 2.0
FFA_MATCH_TIME = 300.0
FFA_SPAWN_CLEARANCE = 700.0    # respawn at least this far from living tanks when possible
# Training only (AUTODIEP_SPAWN_LEVELS): this share of FFA lives start at a
# random level 2..MAX_LEVEL, so bots practise high-level classes that a
# fresh level-1 life rarely reaches. 0 in the playable game.
FFA_SPAWN_LEVEL_SHARE = float(_os.environ.get("AUTODIEP_SPAWN_LEVELS", "0"))

# --- Leveling ---
# AUTODIEP_NO_CLASSES=1: every tank stays Basic, and the RL observation
# uses the pre-classes layout (for checkpoints trained before classes,
# e.g. run br_2026-11-23_11-31-05). Read at import, so child processes
# inherit it.
import os as _os
CLASSES_ENABLED = _os.environ.get("AUTODIEP_NO_CLASSES") != "1"

# Battle royale matches are short, so its leveling is diep's compressed
# (max level 20, a stat point every level, xp 6 * (level-1)^2). Free-for-all
# levels exactly like diep: max level 45, diep's xp table, a stat point every
# level up to 28 and then every 3rd (33 in all), upgrades at 15 / 30 / 45
# (game/tanks.py TIER_LEVELS).
MAX_LEVEL = 45 if FFA else 20
STAT_MAX = 7                   # 8 stats x 7 = 56, so you can't max everything
STAT_NAMES = [
    "Health Regen", "Max Health", "Body Damage", "Bullet Speed",
    "Bullet Penetration", "Bullet Damage", "Reload", "Movement Speed",
]
KILL_XP_SHARE = 0.5            # killer gets this fraction of the victim's xp
KILL_XP_BASE = 20


# diep's level -> score table (diepcustom): each level costs
# 40/9 * 1.06^(l-1) * min(31, l) more than the last; level 45 = 23536.
_DIEP_XP = [0.0]
for _l in range(1, 45):
    _DIEP_XP.append(_DIEP_XP[-1] + 40 / 9 * 1.06 ** (_l - 1) * min(31, _l))


def xp_for_level(level):
    """Total xp needed to reach `level` (level 1 = 0 xp)."""
    if FFA:
        return _DIEP_XP[min(level, 45) - 1]
    return 6 * (level - 1) ** 2


def stat_point_at(level):
    """Whether reaching `level` gives a stat point."""
    return not FFA or level <= 28 or level % 3 == 0


# --- diep.io physics ---
# Ported from diepcustom (github.com/ABCxFF/diepcustom), the open-source
# diep.io server. diep runs at 25 ticks/s with per-tick values; we run at 60
# fps and scale each per-tick quantity by dt * TPS. Lengths are converted with
# UNIT (diep tank radius 50 -> our 22 px). All health and damage are x2
# (HP_SCALE) so a level-1 tank has 100 hp like before; ratios are unchanged.
#
# Every collision (tank/tank, tank/shape, tank/bullet, bullet/bullet,
# bullet/shape) works the same way, every tick the two overlap:
#   damage: each deals damage_per_tick * multiplier to the other, scaled down
#           together so neither overkills (a bullet with 2 hp left that would
#           take 10 only deals 20% of its damage)
#   push:   each gets velocity += absorb_self * push_other, away from the other
# Bullet penetration is bullet health and body damage is how hard you hit
# back, so a bullet keeps pushing into a tank, getting knocked back and
# re-accelerating along its heading, until its health runs out (multi-hit).
TPS = 25
UNIT = 0.44
VU = UNIT * TPS            # diep units/tick -> px/s
HP_SCALE = 2.0
FRICTION = 0.9             # fraction of velocity kept per tick
DEFAULT_PUSH, DEFAULT_ABSORB = 8.0, 1.0
# Collision damage multipliers (diep: max(min mults) * min(max mults)).
MULT_TANK_TANK = 6.0
MULT_TANK_SHAPE = 4.0
MULT_TANK_BULLET = 1.0
MULT_BULLET_SHAPE = 1.0
MULT_BULLET_BULLET = 0.25
MULT_DRONE_BULLET = 1.0        # drones: diep min/max multipliers 1, so max(1, 0.25) * min(1, 1)
DIEP_BULLET_LIFE = 3.0     # seconds (75 ticks)
DIEP_RECOIL = 2.0          # units/tick
REGEN_BOOST_DELAY = 30.0   # seconds without damage before the big regen kicks in
# kind -> (radius px, hp, damage per tick, push, absorb); hp/damage already x HP_SCALE
DIEP_SHAPES = {
    "square": (17, 20.0, 4.0, 8.0, 1.0),
    "triangle": (17, 60.0, 4.0, 8.0, 1.0),
    "pentagon": (23, 200.0, 6.0, 11.0, 0.5),
}
# Screen half-size: what a tank can see (a human sees exactly this much).
VIEW_HALF_W = SCREEN_WIDTH / 2
VIEW_HALF_H = SCREEN_HEIGHT / 2
