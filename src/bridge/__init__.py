"""Bridge package linking the headless T-Rex simulator and Python agents."""

from .env import Obstacle, TRexEnv, check_collision
from .evaluator import DEFAULT_EVAL_SEEDS, EvaluationResult, evaluate_policy

__all__ = [
    "DEFAULT_EVAL_SEEDS",
    "EvaluationResult",
    "Obstacle",
    "TRexEnv",
    "check_collision",
    "evaluate_policy",
]
