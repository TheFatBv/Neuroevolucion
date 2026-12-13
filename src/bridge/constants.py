"""Exact game constants and hitboxes extracted from t-rex-runner/index.js."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class CollisionBox:
    """Axis-aligned bounding box used for collision detection."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class ObstacleType:
    """Configuration for an obstacle category from Obstacle.types."""

    name: str
    width: int
    height: int
    y_positions: Tuple[int, ...]
    multiple_speed: float
    min_gap: int
    min_speed: float
    collision_boxes: Tuple[CollisionBox, ...]
    speed_offset: float = 0.0


# Canvas and loop timing
FPS: int = 60
MS_PER_FRAME: float = 1000.0 / FPS
DEFAULT_WIDTH: int = 600
DEFAULT_HEIGHT: int = 150
BOTTOM_PAD: int = 10
GROUND_BOTTOM_Y: int = DEFAULT_HEIGHT - BOTTOM_PAD  # 140

# Runner.config
ACCELERATION: float = 0.001
CLEAR_TIME_MS: float = 3000.0
GAP_COEFFICIENT: float = 0.6
GRAVITY: float = 0.6
INITIAL_SPEED: float = 6.0
MAX_SPEED: float = 13.0
MAX_OBSTACLE_LENGTH: int = 3
MAX_OBSTACLE_DUPLICATION: int = 2
MAX_GAP_COEFFICIENT: float = 1.5

# Trex.config
TREX_START_X_POS: int = 50
TREX_WIDTH: int = 44
TREX_HEIGHT: int = 47
TREX_WIDTH_DUCK: int = 59
TREX_HEIGHT_DUCK: int = 25
TREX_GROUND_Y_POS: int = DEFAULT_HEIGHT - TREX_HEIGHT - BOTTOM_PAD  # 93
TREX_INITIAL_JUMP_VELOCITY: float = -10.0
TREX_DROP_VELOCITY: float = -5.0
TREX_MIN_JUMP_HEIGHT: int = 30
TREX_MAX_JUMP_HEIGHT: int = 30
TREX_SPEED_DROP_COEFFICIENT: float = 3.0

# Trex.collisionBoxes
TREX_RUNNING_BOXES: Tuple[CollisionBox, ...] = (
    CollisionBox(22, 0, 17, 16),
    CollisionBox(1, 18, 30, 9),
    CollisionBox(10, 35, 14, 8),
    CollisionBox(1, 24, 29, 5),
    CollisionBox(5, 30, 21, 4),
    CollisionBox(9, 34, 15, 4),
)

TREX_DUCKING_BOXES: Tuple[CollisionBox, ...] = (
    CollisionBox(1, 18, 55, 25),
)

# Obstacle.types (desktop configuration)
CACTUS_SMALL = ObstacleType(
    name="CACTUS_SMALL",
    width=17,
    height=35,
    y_positions=(105,),
    multiple_speed=4.0,
    min_gap=120,
    min_speed=0.0,
    collision_boxes=(
        CollisionBox(0, 7, 5, 27),
        CollisionBox(4, 0, 6, 34),
        CollisionBox(10, 4, 7, 14),
    ),
)

CACTUS_LARGE = ObstacleType(
    name="CACTUS_LARGE",
    width=25,
    height=50,
    y_positions=(90,),
    multiple_speed=7.0,
    min_gap=120,
    min_speed=0.0,
    collision_boxes=(
        CollisionBox(0, 12, 7, 38),
        CollisionBox(8, 0, 7, 49),
        CollisionBox(13, 10, 10, 38),
    ),
)

PTERODACTYL = ObstacleType(
    name="PTERODACTYL",
    width=46,
    height=40,
    y_positions=(100, 75, 50),
    multiple_speed=999.0,
    min_gap=150,
    min_speed=8.5,
    speed_offset=0.8,
    collision_boxes=(
        CollisionBox(15, 15, 16, 5),
        CollisionBox(18, 21, 24, 6),
        CollisionBox(2, 14, 4, 3),
        CollisionBox(6, 10, 4, 7),
        CollisionBox(10, 8, 6, 9),
    ),
)

OBSTACLE_TYPES: Tuple[ObstacleType, ...] = (
    CACTUS_SMALL,
    CACTUS_LARGE,
    PTERODACTYL,
)
