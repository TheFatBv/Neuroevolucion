"""Objective function wrapper connecting MLP weights to the T-Rex bridge."""

from typing import Optional, Sequence

from src.bridge import DEFAULT_EVAL_SEEDS, EvaluationResult, evaluate_policy
from src.nn import MLP


class TRexObjective:
    """Evaluate a flat MLP parameter vector on seeded T-Rex Runner episodes."""

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 4,
        output_size: int = 1,
        hidden_activation: str = "tanh",
        output_activation: str = "sigmoid",
        threshold: float = 0.5,
        seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
        max_ticks: int = 15000,
        clear_time_ms: float = 0.0,
        obstacle_weight: float = 100.0,
    ) -> None:
        if not seeds:
            raise ValueError("seeds must contain at least one seed.")
        self.mlp = MLP(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            hidden_activation=hidden_activation,
            output_activation=output_activation,
            threshold=threshold,
        )
        self.seeds = tuple(seeds)
        self.max_ticks = max_ticks
        self.clear_time_ms = clear_time_ms
        self.obstacle_weight = obstacle_weight

    @property
    def dimensions(self) -> int:
        """Number of parameters expected by the wrapped MLP."""
        return self.mlp.num_parameters

    def evaluate_detailed(
        self,
        params: Sequence[float],
        seeds: Optional[Sequence[int]] = None,
    ) -> EvaluationResult:
        """Assign ``params`` to the MLP and return full multi-seed metrics."""
        self.mlp.set_weights(params)
        eval_seeds = self.seeds if seeds is None else tuple(seeds)
        return evaluate_policy(
            self.mlp,
            seeds=eval_seeds,
            max_ticks=self.max_ticks,
            clear_time_ms=self.clear_time_ms,
            obstacle_weight=self.obstacle_weight,
        )

    def __call__(self, params: Sequence[float]) -> float:
        """Return scalar mean fitness across the configured evaluation seeds."""
        return self.evaluate_detailed(params).fitness
