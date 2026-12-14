"""Pure-Python Multilayer Perceptron (MLP) for neuroevolution agents."""

import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .activations import get_activation


def _dot(weights: Sequence[float], values: Sequence[float]) -> float:
    """Compute scalar dot product without generator/zip overhead."""
    total = 0.0
    for i in range(len(weights)):
        total += weights[i] * values[i]
    return total


class MLP:
    """Single-hidden-layer MLP with canonical flat parameter layout.

    Parameter vector layout (matching ``Especificacion_Neuroevolucion.md``):
        theta = [W1 (input*hidden), W2 (hidden*output), b1 (hidden), b2 (output)]
    For the default 3-4-1 architecture, ``num_parameters`` is 21.
    """

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 4,
        output_size: int = 1,
        hidden_activation: str = "tanh",
        output_activation: str = "sigmoid",
        threshold: float = 0.5,
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        if input_size <= 0 or hidden_size <= 0 or output_size <= 0:
            raise ValueError("Layer sizes must all be positive integers.")
        if not math.isfinite(threshold):
            raise ValueError("threshold must be finite.")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.threshold = float(threshold)

        self._hidden_fn = get_activation(hidden_activation)
        self._output_fn = get_activation(output_activation)

        self._n_w1 = input_size * hidden_size
        self._n_w2 = hidden_size * output_size
        self._n_b1 = hidden_size
        self._n_b2 = output_size

        self._w1: List[List[float]] = []
        self._w2: List[List[float]] = []
        self._b1: List[float] = []
        self._b2: List[float] = []

        if weights is not None:
            self.set_weights(weights)
        else:
            self.set_weights([0.0] * self.num_parameters)

    @property
    def num_parameters(self) -> int:
        """Total number of trainable weights and biases."""
        return self._n_w1 + self._n_w2 + self._n_b1 + self._n_b2

    def init_random(
        self,
        seed: Optional[int] = None,
        bounds: Tuple[float, float] = (-1.0, 1.0),
    ) -> List[float]:
        """Initialize all weights and biases uniformly within ``bounds``."""
        low, high = float(bounds[0]), float(bounds[1])
        if not (math.isfinite(low) and math.isfinite(high)) or low > high:
            raise ValueError(f"Invalid initialization bounds: {bounds}")

        rng = random.Random(seed)
        params = [rng.uniform(low, high) for _ in range(self.num_parameters)]
        self.set_weights(params)
        return params

    def get_weights(self) -> List[float]:
        """Return a flat copy of [W1..., W2..., b1..., b2...]."""
        flat: List[float] = []
        for row in self._w1:
            flat.extend(row)
        for row in self._w2:
            flat.extend(row)
        flat.extend(self._b1)
        flat.extend(self._b2)
        return flat

    def set_weights(self, params: Sequence[float]) -> None:
        """Load a flat parameter vector into layer weights and biases."""
        if len(params) != self.num_parameters:
            raise ValueError(
                f"Expected {self.num_parameters} parameters, got {len(params)}."
            )

        values = [float(v) for v in params]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("All network parameters must be finite.")

        idx = 0
        self._w1 = []
        for _ in range(self.hidden_size):
            self._w1.append(values[idx : idx + self.input_size])
            idx += self.input_size

        self._w2 = []
        for _ in range(self.output_size):
            self._w2.append(values[idx : idx + self.hidden_size])
            idx += self.hidden_size

        self._b1 = values[idx : idx + self._n_b1]
        idx += self._n_b1

        self._b2 = values[idx : idx + self._n_b2]

    def forward(self, inputs: Sequence[float]) -> List[float]:
        """Propagate inputs through the hidden and output layers."""
        if len(inputs) != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} inputs, got {len(inputs)}."
            )

        hidden_fn = self._hidden_fn
        output_fn = self._output_fn
        w1 = self._w1
        b1 = self._b1

        if self.input_size == 3:
            x0, x1, x2 = inputs[0], inputs[1], inputs[2]
            hidden = [
                hidden_fn(row[0] * x0 + row[1] * x1 + row[2] * x2 + bias)
                for row, bias in zip(w1, b1)
            ]
        else:
            hidden = [
                hidden_fn(_dot(row, inputs) + bias)
                for row, bias in zip(w1, b1)
            ]

        return [
            output_fn(_dot(w_row, hidden) + bias)
            for w_row, bias in zip(self._w2, self._b2)
        ]

    def predict_proba(self, inputs: Sequence[float]) -> float:
        """Return the scalar probability output for single-output networks."""
        if self.output_size != 1:
            raise ValueError(
                f"predict_proba requires output_size=1, got {self.output_size}."
            )
        if len(inputs) != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} inputs, got {len(inputs)}."
            )

        hidden_fn = self._hidden_fn
        w1 = self._w1
        b1 = self._b1
        w2_0 = self._w2[0]

        if self.input_size == 3 and self.hidden_size == 4:
            x0, x1, x2 = inputs[0], inputs[1], inputs[2]
            r0, r1, r2, r3 = w1[0], w1[1], w1[2], w1[3]
            h0 = hidden_fn(r0[0] * x0 + r0[1] * x1 + r0[2] * x2 + b1[0])
            h1 = hidden_fn(r1[0] * x0 + r1[1] * x1 + r1[2] * x2 + b1[1])
            h2 = hidden_fn(r2[0] * x0 + r2[1] * x1 + r2[2] * x2 + b1[2])
            h3 = hidden_fn(r3[0] * x0 + r3[1] * x1 + r3[2] * x2 + b1[3])
            z = (
                w2_0[0] * h0
                + w2_0[1] * h1
                + w2_0[2] * h2
                + w2_0[3] * h3
                + self._b2[0]
            )
            return self._output_fn(z)

        return self.forward(inputs)[0]

    def predict_action(self, inputs: Sequence[float]) -> bool:
        """Return True (jump) when output probability >= threshold."""
        return self.predict_proba(inputs) >= self.threshold

    def __call__(self, inputs: Sequence[float]) -> bool:
        """Allow using an MLP instance directly as ``predict_fn`` in TRexEnv."""
        return self.predict_action(inputs)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize architecture, activations, and weights to a JSON-safe dict."""
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "hidden_activation": self.hidden_activation,
            "output_activation": self.output_activation,
            "threshold": self.threshold,
            "weights": self.get_weights(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MLP":
        """Reconstruct an MLP instance from a serialized dictionary."""
        return cls(
            input_size=int(data["input_size"]),
            hidden_size=int(data["hidden_size"]),
            output_size=int(data["output_size"]),
            hidden_activation=str(data["hidden_activation"]),
            output_activation=str(data["output_activation"]),
            threshold=float(data.get("threshold", 0.5)),
            weights=data["weights"],
        )

    def save(self, path: Union[str, Path]) -> None:
        """Persist the MLP architecture and parameters as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MLP":
        """Load an MLP instance from a JSON file."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)
