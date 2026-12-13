"""Multi-seed episode evaluator shared by GA and PSO."""

from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple

from .env import TRexEnv

DEFAULT_EVAL_SEEDS: Tuple[int, ...] = (101, 202, 303)


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregated performance across multiple deterministic scenarios."""

    fitness: float
    mean_distance: float
    mean_obstacles: float
    mean_ticks: float
    per_seed: Tuple[Dict[str, float], ...]


def evaluate_policy(
    predict_fn: Callable[[Tuple[float, float, float]], bool],
    seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
    max_ticks: int = 15000,
    clear_time_ms: float = 0.0,
    obstacle_weight: float = 100.0,
) -> EvaluationResult:
    """Evaluate a policy across equivalent seeded episodes and average metrics."""
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    env = TRexEnv(
        max_ticks=max_ticks,
        clear_time_ms=clear_time_ms,
        obstacle_weight=obstacle_weight,
    )
    results = tuple(env.run_episode(predict_fn, seed=s) for s in seeds)
    n = len(results)
    return EvaluationResult(
        fitness=sum(r["fitness"] for r in results) / n,
        mean_distance=sum(r["distance"] for r in results) / n,
        mean_obstacles=sum(r["obstacles_cleared"] for r in results) / n,
        mean_ticks=sum(r["ticks"] for r in results) / n,
        per_seed=results,
    )
