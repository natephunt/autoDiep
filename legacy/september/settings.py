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
RELOAD_TIME = 0.5            # seconds between shots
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
