"""Artificial neural network package for T-Rex neuroevolution."""

from .activations import ACTIVATIONS, get_activation, relu, sigmoid, tanh
from .mlp import MLP

__all__ = [
    "ACTIVATIONS",
    "MLP",
    "get_activation",
    "relu",
    "sigmoid",
    "tanh",
]
