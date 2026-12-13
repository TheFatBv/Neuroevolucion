"""Particle Swarm Optimization (PSO) for neuroevolution."""

from dataclasses import asdict, dataclass
import random
import time
from typing import Callable, List, Optional, Sequence, Tuple

from .base import (
    HistoryEntry,
    OptimizationResult,
    clamp_vector,
    compute_fitness_stats,
    init_uniform_vector,
    validate_bounds,
)


@dataclass(frozen=True)
class PSOConfig:
    """Hyperparameters for continuous Particle Swarm Optimization."""

    dimensions: int = 21
    swarm_size: int = 30
    iterations: int = 30
    inertia: float = 0.7
    cognitive: float = 1.5
    social: float = 1.5
    init_bounds: Tuple[float, float] = (-1.0, 1.0)
    init_velocity_bounds: Tuple[float, float] = (-0.1, 0.1)
    search_bounds: Optional[Tuple[float, float]] = (-5.0, 5.0)
    velocity_bounds: Optional[Tuple[float, float]] = (-1.0, 1.0)
    max_evaluations: Optional[int] = None
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.dimensions <= 0:
            raise ValueError("dimensions must be positive.")
        if self.swarm_size < 1:
            raise ValueError("swarm_size must be at least 1.")
        if self.iterations < 1:
            raise ValueError("iterations must be at least 1.")
        if self.inertia < 0.0:
            raise ValueError("inertia must be non-negative.")
        if self.cognitive < 0.0 or self.social < 0.0:
            raise ValueError("cognitive and social coefficients must be >= 0.")
        validate_bounds(self.init_bounds, "init_bounds")
        validate_bounds(self.init_velocity_bounds, "init_velocity_bounds")
        if self.search_bounds is not None:
            validate_bounds(self.search_bounds, "search_bounds")
        if self.velocity_bounds is not None:
            validate_bounds(self.velocity_bounds, "velocity_bounds")
        if self.max_evaluations is not None and self.max_evaluations < 1:
            raise ValueError("max_evaluations must be at least 1 when set.")


class ParticleSwarmOptimizer:
    """Standard global-best PSO optimizer maximizing an objective function."""

    def __init__(self, config: Optional[PSOConfig] = None) -> None:
        self.config = config or PSOConfig()

    def run(
        self,
        fitness_fn: Callable[[Sequence[float]], float],
        on_step: Optional[Callable[[HistoryEntry], None]] = None,
    ) -> OptimizationResult:
        """Maximize ``fitness_fn`` over real vectors of length ``config.dimensions``."""
        cfg = self.config
        rng = random.Random(cfg.seed)
        start_time = time.perf_counter()

        init_bounds = validate_bounds(cfg.init_bounds, "init_bounds")
        init_vel_bounds = validate_bounds(
            cfg.init_velocity_bounds, "init_velocity_bounds"
        )
        search_bounds = (
            validate_bounds(cfg.search_bounds, "search_bounds")
            if cfg.search_bounds is not None
            else None
        )
        velocity_bounds = (
            validate_bounds(cfg.velocity_bounds, "velocity_bounds")
            if cfg.velocity_bounds is not None
            else None
        )

        initial_limit = (
            min(cfg.swarm_size, cfg.max_evaluations)
            if cfg.max_evaluations is not None
            else cfg.swarm_size
        )

        positions: List[List[float]] = []
        velocities: List[List[float]] = []
        pbest_positions: List[List[float]] = []
        pbest_fitnesses: List[float] = []
        evaluations = 0

        for _ in range(initial_limit):
            pos = clamp_vector(
                init_uniform_vector(cfg.dimensions, init_bounds, rng),
                search_bounds,
            )
            vel = clamp_vector(
                init_uniform_vector(cfg.dimensions, init_vel_bounds, rng),
                velocity_bounds,
            )
            fit = float(fitness_fn(pos))
            evaluations += 1

            positions.append(pos)
            velocities.append(vel)
            pbest_positions.append(list(pos))
            pbest_fitnesses.append(fit)

        gbest_idx = max(
            range(len(pbest_fitnesses)), key=lambda i: pbest_fitnesses[i]
        )
        gbest_position = list(pbest_positions[gbest_idx])
        gbest_fitness = pbest_fitnesses[gbest_idx]

        best_it, mean_it, std_it = compute_fitness_stats(pbest_fitnesses)
        history: List[HistoryEntry] = [
            HistoryEntry(
                step=0,
                evaluations=evaluations,
                best_fitness=best_it,
                mean_fitness=mean_it,
                std_fitness=std_it,
                best_ever_fitness=gbest_fitness,
                elapsed_seconds=time.perf_counter() - start_time,
            )
        ]
        if on_step is not None:
            on_step(history[0])

        for iteration in range(1, cfg.iterations + 1):
            if (
                cfg.max_evaluations is not None
                and evaluations >= cfg.max_evaluations
            ):
                break

            iter_fitnesses: List[float] = []
            for idx in range(len(positions)):
                if (
                    cfg.max_evaluations is not None
                    and evaluations >= cfg.max_evaluations
                ):
                    break

                pos = positions[idx]
                vel = velocities[idx]
                pbest = pbest_positions[idx]

                for d in range(cfg.dimensions):
                    r1 = rng.random()
                    r2 = rng.random()
                    v_new = (
                        cfg.inertia * vel[d]
                        + cfg.cognitive * r1 * (pbest[d] - pos[d])
                        + cfg.social * r2 * (gbest_position[d] - pos[d])
                    )
                    if velocity_bounds is not None:
                        v_low, v_high = velocity_bounds
                        v_new = min(v_high, max(v_low, v_new))

                    x_new = pos[d] + v_new
                    if search_bounds is not None:
                        x_low, x_high = search_bounds
                        if x_new < x_low:
                            x_new = x_low
                            v_new = 0.0
                        elif x_new > x_high:
                            x_new = x_high
                            v_new = 0.0

                    vel[d] = v_new
                    pos[d] = x_new

                fit = float(fitness_fn(pos))
                evaluations += 1
                iter_fitnesses.append(fit)

                if fit > pbest_fitnesses[idx]:
                    pbest_fitnesses[idx] = fit
                    pbest_positions[idx] = list(pos)
                    if fit > gbest_fitness:
                        gbest_fitness = fit
                        gbest_position = list(pos)

            if not iter_fitnesses:
                break

            best_it, mean_it, std_it = compute_fitness_stats(iter_fitnesses)
            entry = HistoryEntry(
                step=iteration,
                evaluations=evaluations,
                best_fitness=best_it,
                mean_fitness=mean_it,
                std_fitness=std_it,
                best_ever_fitness=gbest_fitness,
                elapsed_seconds=time.perf_counter() - start_time,
            )
            history.append(entry)
            if on_step is not None:
                on_step(entry)

        total_time = time.perf_counter() - start_time
        return OptimizationResult(
            algorithm="PSO",
            best_params=tuple(gbest_position),
            best_fitness=gbest_fitness,
            history=tuple(history),
            total_evaluations=evaluations,
            total_time_seconds=total_time,
            config=asdict(cfg),
        )
