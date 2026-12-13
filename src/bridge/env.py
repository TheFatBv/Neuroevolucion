"""Headless T-Rex Runner environment faithful to t-rex-runner/index.js."""

from dataclasses import dataclass, field
import math
import random
from typing import Callable, Dict, List, Optional, Tuple

from .constants import (
    ACCELERATION,
    DEFAULT_WIDTH,
    GAP_COEFFICIENT,
    GRAVITY,
    GROUND_BOTTOM_Y,
    INITIAL_SPEED,
    MAX_GAP_COEFFICIENT,
    MAX_OBSTACLE_DUPLICATION,
    MAX_OBSTACLE_LENGTH,
    MAX_SPEED,
    MS_PER_FRAME,
    OBSTACLE_TYPES,
    TREX_DROP_VELOCITY,
    TREX_DUCKING_BOXES,
    TREX_GROUND_Y_POS,
    TREX_HEIGHT,
    TREX_INITIAL_JUMP_VELOCITY,
    TREX_MAX_JUMP_HEIGHT,
    TREX_MIN_JUMP_HEIGHT,
    TREX_RUNNING_BOXES,
    TREX_SPEED_DROP_COEFFICIENT,
    TREX_START_X_POS,
    TREX_WIDTH,
    CollisionBox,
    ObstacleType,
)


def js_round(value: float) -> int:
    """Match JavaScript Math.round() tie-breaking toward +infinity."""
    return math.floor(value + 0.5)


def box_compare(box_a: CollisionBox, box_b: CollisionBox) -> bool:
    """Return True if two axis-aligned boxes overlap."""
    return (
        box_a.x < box_b.x + box_b.width
        and box_a.x + box_a.width > box_b.x
        and box_a.y < box_b.y + box_b.height
        and box_a.y + box_a.height > box_b.y
    )


def _adjust_box(box: CollisionBox, offset: CollisionBox) -> CollisionBox:
    return CollisionBox(
        x=box.x + offset.x,
        y=box.y + offset.y,
        width=box.width,
        height=box.height,
    )


@dataclass
class Obstacle:
    """Runtime obstacle instance matching Obstacle in t-rex-runner/index.js."""

    type_config: ObstacleType
    x_pos: float
    y_pos: int
    size: int
    width: int
    gap: int
    speed_offset: float
    collision_boxes: List[CollisionBox] = field(default_factory=list)
    following_obstacle_created: bool = False
    remove: bool = False
    counted: bool = False

    @classmethod
    def spawn(
        cls,
        type_config: ObstacleType,
        speed: float,
        rng: random.Random,
        x_offset: float = 0.0,
    ) -> "Obstacle":
        """Create a new obstacle with size, height, gap, and hitboxes."""
        size = rng.randint(1, MAX_OBSTACLE_LENGTH)
        if size > 1 and type_config.multiple_speed > speed:
            size = 1

        width = type_config.width * size
        if len(type_config.y_positions) > 1:
            idx = rng.randint(0, len(type_config.y_positions) - 1)
            y_pos = type_config.y_positions[idx]
        else:
            y_pos = type_config.y_positions[0]

        boxes = [
            CollisionBox(b.x, b.y, b.width, b.height)
            for b in type_config.collision_boxes
        ]
        if size > 1 and len(boxes) >= 3:
            boxes[1] = CollisionBox(
                boxes[1].x,
                boxes[1].y,
                width - boxes[0].width - boxes[2].width,
                boxes[1].height,
            )
            boxes[2] = CollisionBox(
                width - boxes[2].width,
                boxes[2].y,
                boxes[2].width,
                boxes[2].height,
            )

        speed_offset = 0.0
        if type_config.speed_offset:
            speed_offset = (
                type_config.speed_offset
                if rng.random() > 0.5
                else -type_config.speed_offset
            )

        min_gap = js_round(
            width * speed + type_config.min_gap * GAP_COEFFICIENT
        )
        max_gap = js_round(min_gap * MAX_GAP_COEFFICIENT)
        gap = rng.randint(min_gap, max_gap)

        return cls(
            type_config=type_config,
            x_pos=float(DEFAULT_WIDTH + x_offset),
            y_pos=y_pos,
            size=size,
            width=width,
            gap=gap,
            speed_offset=speed_offset,
            collision_boxes=boxes,
        )

    def is_visible(self) -> bool:
        """Return True while any part of the obstacle remains on screen."""
        return self.x_pos + self.width > 0

    def update(self, speed: float) -> None:
        """Advance obstacle by one 60-FPS tick."""
        if self.remove:
            return
        effective_speed = speed + self.speed_offset
        self.x_pos -= math.floor(effective_speed)
        if not self.is_visible():
            self.remove = True


def check_collision(
    obstacle: Obstacle,
    trex_x: float,
    trex_y: float,
    ducking: bool = False,
) -> bool:
    """Check outer and detailed AABB hitboxes exactly like checkForCollision."""
    trex_box = CollisionBox(
        x=trex_x + 1,
        y=trex_y + 1,
        width=TREX_WIDTH - 2,
        height=TREX_HEIGHT - 2,
    )
    obstacle_box = CollisionBox(
        x=obstacle.x_pos + 1,
        y=obstacle.y_pos + 1,
        width=obstacle.width - 2,
        height=obstacle.type_config.height - 2,
    )

    if not box_compare(trex_box, obstacle_box):
        return False

    trex_sub_boxes = TREX_DUCKING_BOXES if ducking else TREX_RUNNING_BOXES
    for t_box in trex_sub_boxes:
        adj_trex = _adjust_box(t_box, trex_box)
        for o_box in obstacle.collision_boxes:
            adj_obs = _adjust_box(o_box, obstacle_box)
            if box_compare(adj_trex, adj_obs):
                return True
    return False


class TRexEnv:
    """Deterministic, headless T-Rex simulation bridge for neuroevolution."""

    def __init__(
        self,
        max_ticks: int = 15000,
        clear_time_ms: float = 0.0,
        obstacle_weight: float = 100.0,
    ) -> None:
        self.max_ticks = max_ticks
        self.clear_time_ms = clear_time_ms
        self.obstacle_weight = obstacle_weight

        self._rng = random.Random()
        self.trex_x: float = float(TREX_START_X_POS)
        self.trex_y: float = float(TREX_GROUND_Y_POS)
        self.min_jump_height: int = TREX_GROUND_Y_POS - TREX_MIN_JUMP_HEIGHT
        self.jumping: bool = False
        self.ducking: bool = False
        self.jump_velocity: float = 0.0
        self.reached_min_height: bool = False
        self.speed_drop: bool = False

        self.current_speed: float = INITIAL_SPEED
        self.distance_ran: float = 0.0
        self.running_time_ms: float = 0.0
        self.ticks: int = 0
        self.obstacles_cleared: int = 0
        self.crashed: bool = False
        self.obstacles: List[Obstacle] = []
        self.obstacle_history: List[str] = []

    def reset(self, seed: Optional[int] = None) -> Tuple[float, float, float]:
        """Reset episode state with an optional deterministic seed."""
        self._rng = random.Random(seed)
        self.trex_x = float(TREX_START_X_POS)
        self.trex_y = float(TREX_GROUND_Y_POS)
        self.jumping = False
        self.ducking = False
        self.jump_velocity = 0.0
        self.reached_min_height = False
        self.speed_drop = False

        self.current_speed = INITIAL_SPEED
        self.distance_ran = 0.0
        self.running_time_ms = 0.0
        self.ticks = 0
        self.obstacles_cleared = 0
        self.crashed = False
        self.obstacles = []
        self.obstacle_history = []
        return self.get_inputs()

    def _duplicate_obstacle_check(self, next_type_name: str) -> bool:
        duplicate_count = 0
        for prev_name in self.obstacle_history:
            duplicate_count = duplicate_count + 1 if prev_name == next_type_name else 0
        return duplicate_count >= MAX_OBSTACLE_DUPLICATION

    def _add_new_obstacle(self) -> None:
        while True:
            idx = self._rng.randint(0, len(OBSTACLE_TYPES) - 1)
            obs_type = OBSTACLE_TYPES[idx]
            if (
                not self._duplicate_obstacle_check(obs_type.name)
                and self.current_speed >= obs_type.min_speed
            ):
                break

        self.obstacles.append(
            Obstacle.spawn(
                type_config=obs_type,
                speed=self.current_speed,
                rng=self._rng,
                x_offset=obs_type.width,
            )
        )
        self.obstacle_history.insert(0, obs_type.name)
        if len(self.obstacle_history) > 1:
            del self.obstacle_history[MAX_OBSTACLE_DUPLICATION:]

    def _update_obstacles(self) -> None:
        for obs in self.obstacles:
            obs.update(self.current_speed)
            if not obs.counted and (obs.x_pos + obs.width) < self.trex_x:
                obs.counted = True
                self.obstacles_cleared += 1

        self.obstacles = [obs for obs in self.obstacles if not obs.remove]

        if self.obstacles:
            last = self.obstacles[-1]
            if (
                not last.following_obstacle_created
                and last.is_visible()
                and (last.x_pos + last.width + last.gap) < DEFAULT_WIDTH
            ):
                self._add_new_obstacle()
                last.following_obstacle_created = True
        else:
            self._add_new_obstacle()

    def _start_jump(self) -> None:
        if not self.jumping:
            self.jump_velocity = TREX_INITIAL_JUMP_VELOCITY - (
                self.current_speed / 10.0
            )
            self.jumping = True
            self.reached_min_height = False
            self.speed_drop = False

    def _end_jump(self) -> None:
        if self.reached_min_height and self.jump_velocity < TREX_DROP_VELOCITY:
            self.jump_velocity = TREX_DROP_VELOCITY

    def _update_jump(self) -> None:
        if self.speed_drop:
            self.trex_y += js_round(
                self.jump_velocity * TREX_SPEED_DROP_COEFFICIENT
            )
        else:
            self.trex_y += js_round(self.jump_velocity)

        self.jump_velocity += GRAVITY

        if self.trex_y < self.min_jump_height or self.speed_drop:
            self.reached_min_height = True

        if self.trex_y < TREX_MAX_JUMP_HEIGHT or self.speed_drop:
            self._end_jump()

        if self.trex_y > TREX_GROUND_Y_POS:
            self.trex_y = float(TREX_GROUND_Y_POS)
            self.jump_velocity = 0.0
            self.jumping = False
            self.speed_drop = False
            self.reached_min_height = False

    def next_obstacle(self) -> Optional[Obstacle]:
        """Return the nearest obstacle whose right edge is ahead of the T-Rex."""
        for obs in self.obstacles:
            if (obs.x_pos + obs.width) >= self.trex_x:
                return obs
        return None

    def get_inputs(self) -> Tuple[float, float, float]:
        """Return normalized (x1, x2, x3) inputs in [0, 1] for the 3-4-1 MLP.

        x1: horizontal gap from T-Rex front to next obstacle, normalized by width.
        x2: obstacle top elevation above ground ((140 - yPos) / 100), separating
            small/large cacti and high/mid/low pterodactyls.
        x3: normalized game speed in [0, 1].
        """
        obs = self.next_obstacle()
        if obs is None:
            x1 = 1.0
            x2 = 0.0
        else:
            dist = obs.x_pos - (self.trex_x + TREX_WIDTH)
            x1 = max(0.0, min(1.0, dist / DEFAULT_WIDTH))
            x2 = max(0.0, min(1.0, (GROUND_BOTTOM_Y - obs.y_pos) / 100.0))

        speed_span = MAX_SPEED - INITIAL_SPEED
        x3 = max(
            0.0,
            min(1.0, (self.current_speed - INITIAL_SPEED) / speed_span),
        )
        return (x1, x2, x3)

    def get_fitness(self) -> float:
        """Compute objective value f(theta) = D + obstacle_weight * O."""
        return self.distance_ran + (self.obstacle_weight * self.obstacles_cleared)

    def step(
        self, should_jump: bool
    ) -> Tuple[Tuple[float, float, float], bool, Dict[str, float]]:
        """Advance the simulation by one 60-FPS tick."""
        if self.crashed or self.ticks >= self.max_ticks:
            return self.get_inputs(), True, self._info()

        if should_jump:
            if not self.jumping:
                self._start_jump()
        elif self.jumping:
            self._end_jump()

        if self.jumping:
            self._update_jump()

        self.ticks += 1
        self.running_time_ms += MS_PER_FRAME
        has_obstacles = self.running_time_ms > self.clear_time_ms
        if has_obstacles:
            self._update_obstacles()

        if has_obstacles and self.obstacles:
            self.crashed = check_collision(
                self.obstacles[0],
                self.trex_x,
                self.trex_y,
                self.ducking,
            )

        if not self.crashed:
            self.distance_ran += self.current_speed
            if self.current_speed < MAX_SPEED:
                self.current_speed = min(
                    MAX_SPEED, self.current_speed + ACCELERATION
                )

        done = self.crashed or self.ticks >= self.max_ticks
        return self.get_inputs(), done, self._info()

    def _info(self) -> Dict[str, float]:
        return {
            "distance": self.distance_ran,
            "obstacles_cleared": float(self.obstacles_cleared),
            "ticks": float(self.ticks),
            "speed": self.current_speed,
            "crashed": float(self.crashed),
            "fitness": self.get_fitness(),
        }

    def run_episode(
        self,
        predict_fn: Callable[[Tuple[float, float, float]], bool],
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Run a complete episode until collision or max_ticks."""
        inputs = self.reset(seed=seed)
        done = False
        while not done:
            should_jump = bool(predict_fn(inputs))
            inputs, done, _ = self.step(should_jump)
        return self._info()
