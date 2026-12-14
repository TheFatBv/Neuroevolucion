"""Tests for experiment runner, before/after evaluation, and SVG plotting."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.experiments import ExperimentConfig, run_experiments
from src.metaheuristics import OptimizationResult
from src.nn import MLP


class ExperimentsTests(unittest.TestCase):
    """Verify end-to-end experiment pipeline and generated artifacts."""

    def test_run_experiments_generates_models_metrics_csv_and_svgs(self) -> None:
        cfg = ExperimentConfig(
            runs=2,
            population_size=6,
            generations=3,
            eval_budget=18,
            train_seeds=(101,),
            test_seeds=(202, 303),
            max_ticks=300,
            test_max_ticks=400,
            base_seed=11,
            workers=1,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            summary = run_experiments(cfg, output_dir=out, verbose=False)

            expected_files = [
                "best_ga_mlp.json",
                "best_pso_mlp.json",
                "best_ga_result.json",
                "best_pso_result.json",
                "summary.json",
                "summary.md",
                "history_comparison.csv",
                "convergence_ga.svg",
                "convergence_pso.svg",
                "comparison_ga_vs_pso.svg",
                "before_after.svg",
            ]
            for name in expected_files:
                file_path = out / name
                self.assertTrue(file_path.exists(), f"Missing {name}")
                self.assertGreater(file_path.stat().st_size, 0, f"Empty {name}")

            ga_mlp = MLP.load(out / "best_ga_mlp.json")
            pso_mlp = MLP.load(out / "best_pso_mlp.json")
            self.assertEqual(ga_mlp.num_parameters, 21)
            self.assertEqual(pso_mlp.num_parameters, 21)

            ga_res = OptimizationResult.load(out / "best_ga_result.json")
            pso_res = OptimizationResult.load(out / "best_pso_result.json")
            self.assertLessEqual(ga_res.total_evaluations, 18)
            self.assertLessEqual(pso_res.total_evaluations, 18)

            loaded_summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded_summary["algorithms"]["GA"]["runs"], 2)
            self.assertEqual(loaded_summary["algorithms"]["PSO"]["runs"], 2)
            for group in ("random", "ga", "pso"):
                self.assertIn("mean_fitness", summary["before_after"][group])
                self.assertIn("mean_canvas_score", summary["before_after"][group])
                self.assertIn("mean_survival_seconds", summary["before_after"][group])

            with (out / "history_comparison.csv").open("r", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            self.assertGreaterEqual(len(rows), 2)
            self.assertEqual(
                rows[0],
                ["evaluations", "ga_mean_best_fitness", "pso_mean_best_fitness"],
            )

            for svg_name in (
                "convergence_ga.svg",
                "convergence_pso.svg",
                "comparison_ga_vs_pso.svg",
                "before_after.svg",
            ):
                svg_text = (out / svg_name).read_text(encoding="utf-8")
                self.assertIn("<svg", svg_text)
                self.assertIn("</svg>", svg_text)


if __name__ == "__main__":
    unittest.main()
