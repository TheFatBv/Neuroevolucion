"""Scalar activation functions for the multilayer perceptron."""

import math
from typing import Callable, Dict


def tanh(z: float) -> float:
    """Hyperbolic tangent activation."""
    return math.tanh(z)


def relu(z: float) -> float:
    """Rectified Linear Unit activation."""
    return z if z > 0.0 else 0.0


def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid activation."""
    clamped = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-clamped))


ACTIVATIONS: Dict[str, Callable[[float], float]] = {
    "tanh": tanh,
    "relu": relu,
    "sigmoid": sigmoid,
}


def get_activation(name: str) -> Callable[[float], float]:
    """Return an activation function by name or raise ValueError."""
    if name not in ACTIVATIONS:
        valid = ", ".join(sorted(ACTIVATIONS))
        raise ValueError(f"Unknown activation '{name}'. Expected one of: {valid}")
    return ACTIVATIONS[name]
