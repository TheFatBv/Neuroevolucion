"""Shared data structures and vector helpers for metaheuristic optimizers."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


def validate_bounds(
    bounds: Tuple[float, float], name: str = "bounds"
) -> Tuple[float, float]:
    """Validate a (low, high) numeric pair and return floats."""
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a (low, high) pair.")
    low, high = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        raise ValueError(f"Invalid {name}: {bounds}")
    return (low, high)


def clamp_vector(
    values: Sequence[float], bounds: Optional[Tuple[float, float]]
) -> List[float]:
    """Clamp each coordinate of ``values`` to ``bounds`` when provided."""
    if bounds is None:
        return [float(v) for v in values]
    low, high = bounds
    return [min(high, max(low, float(v))) for v in values]


def init_uniform_vector(
    dimensions: int, bounds: Tuple[float, float], rng: random.Random
) -> List[float]:
    """Sample a uniform real vector within ``bounds``."""
    low, high = bounds
    return [rng.uniform(low, high) for _ in range(dimensions)]


def compute_fitness_stats(fitnesses: Sequence[float]) -> Tuple[float, float, float]:
    """Return (best, mean, population_std) for a non-empty fitness sequence."""
    if not fitnesses:
        raise ValueError("fitnesses must not be empty.")
    n = len(fitnesses)
    best = max(fitnesses)
    mean = sum(fitnesses) / n
    variance = sum((f - mean) ** 2 for f in fitnesses) / n
    return (best, mean, math.sqrt(variance))


@dataclass(frozen=True)
class HistoryEntry:
    """Metrics recorded at one generation (GA) or iteration (PSO)."""

    step: int
    evaluations: int
    best_fitness: float
    mean_fitness: float
    std_fitness: float
    best_ever_fitness: float
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize entry to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HistoryEntry":
        """Reconstruct a HistoryEntry from a dictionary."""
        return cls(
            step=int(data["step"]),
            evaluations=int(data["evaluations"]),
            best_fitness=float(data["best_fitness"]),
            mean_fitness=float(data["mean_fitness"]),
            std_fitness=float(data["std_fitness"]),
            best_ever_fitness=float(data["best_ever_fitness"]),
            elapsed_seconds=float(data["elapsed_seconds"]),
        )


@dataclass(frozen=True)
class OptimizationResult:
    """Final output returned by GA and PSO optimizers."""

    algorithm: str
    best_params: Tuple[float, ...]
    best_fitness: float
    history: Tuple[HistoryEntry, ...]
    total_evaluations: int
    total_time_seconds: float
    config: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize optimization result and history to JSON-safe types."""
        return {
            "algorithm": self.algorithm,
            "best_params": list(self.best_params),
            "best_fitness": self.best_fitness,
            "history": [entry.to_dict() for entry in self.history],
            "total_evaluations": self.total_evaluations,
            "total_time_seconds": self.total_time_seconds,
            "config": dict(self.config),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OptimizationResult":
        """Reconstruct an OptimizationResult from a serialized dict."""
        config_data = {
            k: (tuple(v) if isinstance(v, list) else v)
            for k, v in data["config"].items()
        }
        return cls(
            algorithm=str(data["algorithm"]),
            best_params=tuple(float(v) for v in data["best_params"]),
            best_fitness=float(data["best_fitness"]),
            history=tuple(HistoryEntry.from_dict(h) for h in data["history"]),
            total_evaluations=int(data["total_evaluations"]),
            total_time_seconds=float(data["total_time_seconds"]),
            config=config_data,
        )

    def save(self, path: Union[str, Path]) -> None:
        """Persist optimization result to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "OptimizationResult":
        """Load optimization result from JSON."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)
