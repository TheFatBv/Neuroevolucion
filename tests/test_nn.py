"""Unit tests for the pure-Python MLP and activation functions."""

import math
from pathlib import Path
import tempfile
import unittest

from src.nn import MLP, get_activation, relu, sigmoid, tanh


class NeuralNetworkTests(unittest.TestCase):
    """Verify MLP architecture, forward pass, validation, and JSON I/O."""

    def test_parameter_count_and_weight_roundtrip(self) -> None:
        mlp = MLP()
        self.assertEqual((mlp.input_size, mlp.hidden_size, mlp.output_size), (3, 4, 1))
        self.assertEqual(mlp.num_parameters, 21)

        custom = MLP(input_size=2, hidden_size=3, output_size=2)
        self.assertEqual(custom.num_parameters, 17)

        weights = [float(i) * 0.1 for i in range(21)]
        mlp.set_weights(weights)
        self.assertEqual(mlp.get_weights(), weights)

    def test_forward_tanh_and_sigmoid_matches_manual_math(self) -> None:
        # 2-2-1 network: W1 (4) + W2 (2) + b1 (2) + b2 (1) = 9 params
        weights = [
            0.5, -0.5,   # hidden neuron 0 weights
            1.0, 0.25,   # hidden neuron 1 weights
            0.8, -0.4,   # output neuron 0 weights
            0.1, -0.2,   # hidden biases b1
            0.3,         # output bias b2
        ]
        mlp = MLP(
            input_size=2,
            hidden_size=2,
            output_size=1,
            hidden_activation="tanh",
            output_activation="sigmoid",
            weights=weights,
        )

        x = (0.4, 0.8)
        h0 = math.tanh(0.5 * 0.4 + (-0.5) * 0.8 + 0.1)
        h1 = math.tanh(1.0 * 0.4 + 0.25 * 0.8 - 0.2)
        z_out = 0.8 * h0 + (-0.4) * h1 + 0.3
        expected = 1.0 / (1.0 + math.exp(-z_out))

        self.assertAlmostEqual(mlp.predict_proba(x), expected, places=12)
        self.assertEqual(mlp(x), expected >= 0.5)

    def test_forward_relu_and_threshold_boundary(self) -> None:
        # Neuron 0 gets negative pre-activation (clipped to 0 by ReLU)
        # Neuron 1 gets positive pre-activation
        weights = [
            -1.0, -1.0,  # h0 pre = -1.5 -> 0
            0.5, 0.5,    # h1 pre = 0.75
            2.0, 0.0,    # out = 2*0 + 0*0.75 + 0 = 0 -> sigmoid(0) = 0.5
            0.0, 0.0,    # b1
            0.0,         # b2
        ]
        mlp = MLP(
            input_size=2,
            hidden_size=2,
            output_size=1,
            hidden_activation="relu",
            output_activation="sigmoid",
            threshold=0.5,
            weights=weights,
        )
        self.assertAlmostEqual(mlp.predict_proba((1.0, 0.5)), 0.5, places=12)
        self.assertTrue(mlp((1.0, 0.5)))

        # Negative output bias lowers probability below 0.5
        weights[-1] = -0.1
        mlp.set_weights(weights)
        self.assertLess(mlp.predict_proba((1.0, 0.5)), 0.5)
        self.assertFalse(mlp((1.0, 0.5)))

    def test_activations_and_numerical_stability(self) -> None:
        self.assertEqual(relu(-3.5), 0.0)
        self.assertEqual(relu(2.5), 2.5)
        self.assertAlmostEqual(tanh(0.0), 0.0)
        self.assertAlmostEqual(sigmoid(1000.0), 1.0, places=12)
        self.assertAlmostEqual(sigmoid(-1000.0), 0.0, places=12)
        self.assertIs(get_activation("tanh"), tanh)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            MLP(input_size=0)
        with self.assertRaises(ValueError):
            MLP(hidden_activation="unknown")

        mlp = MLP()
        with self.assertRaises(ValueError):
            mlp.set_weights([0.0] * 20)
        with self.assertRaises(ValueError):
            mlp.set_weights([math.nan] + [0.0] * 20)
        with self.assertRaises(ValueError):
            mlp.forward((0.1, 0.2))

        multi = MLP(input_size=2, hidden_size=2, output_size=2)
        with self.assertRaises(ValueError):
            multi.predict_proba((0.1, 0.2))

    def test_init_random_determinism_and_json_roundtrip(self) -> None:
        mlp_a = MLP()
        mlp_b = MLP()
        w_a = mlp_a.init_random(seed=99, bounds=(-1.0, 1.0))
        w_b = mlp_b.init_random(seed=99, bounds=(-1.0, 1.0))
        self.assertEqual(w_a, w_b)
        self.assertTrue(all(-1.0 <= w <= 1.0 for w in w_a))

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "best_mlp.json"
            mlp_a.save(path)
            loaded = MLP.load(path)
            self.assertEqual(loaded.get_weights(), mlp_a.get_weights())
            self.assertEqual(loaded.hidden_activation, mlp_a.hidden_activation)
            self.assertAlmostEqual(
                loaded.predict_proba((0.2, 0.5, 0.1)),
                mlp_a.predict_proba((0.2, 0.5, 0.1)),
                places=12,
            )


if __name__ == "__main__":
    unittest.main()
