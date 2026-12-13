"""Unit and integration tests for GA, PSO, and TRexObjective."""

from pathlib import Path
import tempfile
import unittest

from src.bridge import TRexEnv
from src.metaheuristics import (
    GAConfig,
    GeneticAlgorithm,
    OptimizationResult,
    PSOConfig,
    ParticleSwarmOptimizer,
    TRexObjective,
)
from src.nn import MLP


def sphere_fitness(vec):
    """Smooth unimodal maximization benchmark with global optimum at x_i = 0.5."""
    return -sum((x - 0.5) ** 2 for x in vec)


class MetaheuristicsTests(unittest.TestCase):
    """Verify GA, PSO, budget tracking, serialization, and T-Rex integration."""

    def test_ga_determinism_convergence_and_elitism(self) -> None:
        cfg = GAConfig(
            dimensions=5,
            population_size=24,
            generations=35,
            tournament_size=3,
            crossover_rate=0.8,
            mutation_rate=0.15,
            mutation_sigma=0.2,
            elitism_count=1,
            seed=42,
        )
        res_a = GeneticAlgorithm(cfg).run(sphere_fitness)
        res_b = GeneticAlgorithm(cfg).run(sphere_fitness)

        self.assertEqual(res_a.best_params, res_b.best_params)
        self.assertEqual(res_a.best_fitness, res_b.best_fitness)
        self.assertEqual(res_a.total_evaluations, res_b.total_evaluations)
        self.assertEqual(
            [(h.step, h.evaluations, h.best_fitness, h.mean_fitness, h.std_fitness, h.best_ever_fitness) for h in res_a.history],
            [(h.step, h.evaluations, h.best_fitness, h.mean_fitness, h.std_fitness, h.best_ever_fitness) for h in res_b.history],
        )
        self.assertEqual(res_a.algorithm, "GA")
        self.assertEqual(len(res_a.history), 36)  # step 0 + 35 generations
        self.assertGreater(res_a.best_fitness, res_a.history[0].best_fitness)
        self.assertGreater(res_a.best_fitness, -0.05)

        # Elitism keeps best_fitness monotonically non-decreasing across steps
        for prev, curr in zip(res_a.history, res_a.history[1:]):
            self.assertGreaterEqual(curr.best_fitness, prev.best_fitness)
            self.assertGreaterEqual(curr.best_ever_fitness, prev.best_ever_fitness)

    def test_ga_uniform_variants_bounds_and_budget(self) -> None:
        steps_seen = []
        cfg = GAConfig(
            dimensions=4,
            population_size=10,
            generations=10,
            crossover_type="uniform",
            mutation_type="uniform",
            mutation_sigma=0.5,
            search_bounds=(-2.0, 2.0),
            max_evaluations=35,
            seed=7,
        )
        res = GeneticAlgorithm(cfg).run(sphere_fitness, on_step=steps_seen.append)
        self.assertLessEqual(res.total_evaluations, 35)
        self.assertEqual(len(steps_seen), len(res.history))
        self.assertTrue(all(-2.0 <= v <= 2.0 for v in res.best_params))

    def test_pso_determinism_convergence_and_budget(self) -> None:
        cfg = PSOConfig(
            dimensions=5,
            swarm_size=24,
            iterations=35,
            inertia=0.7,
            cognitive=1.5,
            social=1.5,
            search_bounds=(-3.0, 3.0),
            velocity_bounds=(-0.8, 0.8),
            seed=42,
        )
        res_a = ParticleSwarmOptimizer(cfg).run(sphere_fitness)
        res_b = ParticleSwarmOptimizer(cfg).run(sphere_fitness)

        self.assertEqual(res_a.best_params, res_b.best_params)
        self.assertEqual(res_a.best_fitness, res_b.best_fitness)
        self.assertEqual(res_a.total_evaluations, res_b.total_evaluations)
        self.assertEqual(
            [(h.step, h.evaluations, h.best_fitness, h.mean_fitness, h.std_fitness, h.best_ever_fitness) for h in res_a.history],
            [(h.step, h.evaluations, h.best_fitness, h.mean_fitness, h.std_fitness, h.best_ever_fitness) for h in res_b.history],
        )
        self.assertEqual(res_a.algorithm, "PSO")
        self.assertEqual(len(res_a.history), 36)
        self.assertGreater(res_a.best_fitness, res_a.history[0].best_fitness)
        self.assertGreater(res_a.best_fitness, -0.05)
        self.assertTrue(all(-3.0 <= v <= 3.0 for v in res_a.best_params))

        for prev, curr in zip(res_a.history, res_a.history[1:]):
            self.assertGreaterEqual(curr.best_ever_fitness, prev.best_ever_fitness)

        budget_cfg = PSOConfig(
            dimensions=4,
            swarm_size=10,
            iterations=10,
            max_evaluations=25,
            seed=11,
        )
        budget_res = ParticleSwarmOptimizer(budget_cfg).run(sphere_fitness)
        self.assertLessEqual(budget_res.total_evaluations, 25)

    def test_result_json_roundtrip(self) -> None:
        cfg = PSOConfig(dimensions=3, swarm_size=6, iterations=3, seed=5)
        res = ParticleSwarmOptimizer(cfg).run(sphere_fitness)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "pso_result.json"
            res.save(path)
            loaded = OptimizationResult.load(path)
            self.assertEqual(loaded, res)

    def test_config_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            GAConfig(population_size=1)
        with self.assertRaises(ValueError):
            GAConfig(tournament_size=10, population_size=5)
        with self.assertRaises(ValueError):
            GAConfig(crossover_type="invalid")
        with self.assertRaises(ValueError):
            PSOConfig(swarm_size=0)
        with self.assertRaises(ValueError):
            PSOConfig(inertia=-0.1)

    def test_end_to_end_trex_integration_ga_and_pso(self) -> None:
        objective = TRexObjective(
            seeds=(101,),
            max_ticks=500,
            clear_time_ms=0.0,
            obstacle_weight=100.0,
        )
        self.assertEqual(objective.dimensions, 21)

        ga_res = GeneticAlgorithm(
            GAConfig(
                dimensions=objective.dimensions,
                population_size=6,
                generations=3,
                tournament_size=2,
                elitism_count=1,
                max_evaluations=20,
                seed=123,
            )
        ).run(objective)

        pso_res = ParticleSwarmOptimizer(
            PSOConfig(
                dimensions=objective.dimensions,
                swarm_size=6,
                iterations=3,
                max_evaluations=20,
                seed=123,
            )
        ).run(objective)

        for res in (ga_res, pso_res):
            self.assertLessEqual(res.total_evaluations, 20)
            self.assertGreater(res.best_fitness, 0.0)
            self.assertEqual(len(res.best_params), 21)

            mlp = MLP(weights=res.best_params)
            episode = TRexEnv(max_ticks=500).run_episode(mlp, seed=101)
            self.assertAlmostEqual(episode["fitness"], res.best_fitness, places=6)


if __name__ == "__main__":
    unittest.main()
