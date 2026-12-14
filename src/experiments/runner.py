"""Reproducible experiment runner for GA vs PSO neuroevolution benchmarks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from src.bridge.constants import FPS
from src.metaheuristics import (
    GAConfig,
    GeneticAlgorithm,
    HistoryEntry,
    OptimizationResult,
    PSOConfig,
    ParticleSwarmOptimizer,
    TRexObjective,
)
from src.nn import MLP

from .plotting import save_bar_comparison_svg, save_line_chart_svg


DEFAULT_TRAIN_SEEDS: Tuple[int, ...] = (101, 202, 303)
DEFAULT_TEST_SEEDS: Tuple[int, ...] = (1001, 2002, 3003, 4004, 5005)
CANVAS_SCORE_COEFFICIENT: float = 0.025


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for multi-run GA vs PSO experiments and evaluation."""

    runs: int = 5
    population_size: int = 30
    generations: int = 30
    eval_budget: int = 900
    train_seeds: Tuple[int, ...] = DEFAULT_TRAIN_SEEDS
    test_seeds: Tuple[int, ...] = DEFAULT_TEST_SEEDS
    max_ticks: int = 10000
    test_max_ticks: int = 18000
    clear_time_ms: float = 0.0
    obstacle_weight: float = 100.0
    hidden_activation: str = "tanh"
    base_seed: int = 42
    workers: int = 0


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def _sample_best_at_checkpoints(
    history: Sequence[HistoryEntry],
    checkpoints: Sequence[int],
) -> List[float]:
    """Sample best_ever_fitness at evaluation checkpoints via step-hold."""
    sampled: List[float] = []
    idx = 0
    current = history[0].best_ever_fitness
    for cp in checkpoints:
        while idx < len(history) and history[idx].evaluations <= cp:
            current = history[idx].best_ever_fitness
            idx += 1
        sampled.append(current)
    return sampled


def _convergence_speed_evals(
    result: OptimizationResult, fraction: float = 0.95
) -> int:
    """Return evaluations needed to reach ``fraction`` of final fitness gain."""
    start_fit = result.history[0].best_ever_fitness
    end_fit = result.best_fitness
    target = start_fit + fraction * (end_fit - start_fit)
    for entry in result.history:
        if entry.best_ever_fitness >= target:
            return entry.evaluations
    return result.total_evaluations


def evaluate_before_after(
    best_ga_params: Sequence[float],
    best_pso_params: Sequence[float],
    objective: TRexObjective,
    test_seeds: Sequence[int],
    random_seeds: Sequence[int],
    test_max_ticks: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """Compare untrained random MLPs against trained GA and PSO agents."""
    eval_objective = (
        objective
        if test_max_ticks is None or test_max_ticks == objective.max_ticks
        else TRexObjective(
            input_size=objective.mlp.input_size,
            hidden_size=objective.mlp.hidden_size,
            output_size=objective.mlp.output_size,
            hidden_activation=objective.mlp.hidden_activation,
            output_activation=objective.mlp.output_activation,
            threshold=objective.mlp.threshold,
            seeds=objective.seeds,
            max_ticks=test_max_ticks,
            clear_time_ms=objective.clear_time_ms,
            obstacle_weight=objective.obstacle_weight,
        )
    )

    random_fitness: List[float] = []
    random_dist: List[float] = []
    random_obs: List[float] = []
    random_ticks: List[float] = []

    probe_mlp = MLP(
        input_size=eval_objective.mlp.input_size,
        hidden_size=eval_objective.mlp.hidden_size,
        output_size=eval_objective.mlp.output_size,
        hidden_activation=eval_objective.mlp.hidden_activation,
        output_activation=eval_objective.mlp.output_activation,
        threshold=eval_objective.mlp.threshold,
    )
    for r_seed in random_seeds:
        weights = probe_mlp.init_random(seed=r_seed, bounds=(-1.0, 1.0))
        res = eval_objective.evaluate_detailed(weights, seeds=test_seeds)
        random_fitness.append(res.fitness)
        random_dist.append(res.mean_distance)
        random_obs.append(res.mean_obstacles)
        random_ticks.append(res.mean_ticks)

    ga_eval = eval_objective.evaluate_detailed(best_ga_params, seeds=test_seeds)
    pso_eval = eval_objective.evaluate_detailed(best_pso_params, seeds=test_seeds)

    mean_rand_dist = sum(random_dist) / len(random_dist)
    mean_rand_ticks = sum(random_ticks) / len(random_ticks)
    return {
        "random": {
            "mean_distance": mean_rand_dist,
            "mean_canvas_score": mean_rand_dist * CANVAS_SCORE_COEFFICIENT,
            "mean_obstacles": sum(random_obs) / len(random_obs),
            "mean_ticks": mean_rand_ticks,
            "mean_survival_seconds": mean_rand_ticks / FPS,
            "mean_fitness": sum(random_fitness) / len(random_fitness),
        },
        "ga": {
            "mean_distance": ga_eval.mean_distance,
            "mean_canvas_score": ga_eval.mean_distance * CANVAS_SCORE_COEFFICIENT,
            "mean_obstacles": ga_eval.mean_obstacles,
            "mean_ticks": ga_eval.mean_ticks,
            "mean_survival_seconds": ga_eval.mean_ticks / FPS,
            "mean_fitness": ga_eval.fitness,
        },
        "pso": {
            "mean_distance": pso_eval.mean_distance,
            "mean_canvas_score": pso_eval.mean_distance * CANVAS_SCORE_COEFFICIENT,
            "mean_obstacles": pso_eval.mean_obstacles,
            "mean_ticks": pso_eval.mean_ticks,
            "mean_survival_seconds": pso_eval.mean_ticks / FPS,
            "mean_fitness": pso_eval.fitness,
        },
    }


def _summarize_algorithm(runs: Sequence[OptimizationResult]) -> Dict[str, Any]:
    finals = [r.best_fitness for r in runs]
    times = [r.total_time_seconds for r in runs]
    speeds = [float(_convergence_speed_evals(r)) for r in runs]
    best_run = max(runs, key=lambda r: r.best_fitness)

    mean_fit, std_fit = _mean_std(finals)
    mean_time, std_time = _mean_std(times)
    mean_speed, _ = _mean_std(speeds)

    return {
        "runs": len(runs),
        "best_fitness": best_run.best_fitness,
        "worst_fitness": min(finals),
        "mean_fitness": mean_fit,
        "std_fitness": std_fit,
        "mean_time_seconds": mean_time,
        "std_time_seconds": std_time,
        "mean_convergence_evals_95pct": mean_speed,
        "per_run_best_fitness": finals,
    }


def _build_markdown_summary(summary: Dict[str, Any]) -> str:
    ga = summary["algorithms"]["GA"]
    pso = summary["algorithms"]["PSO"]
    ba = summary["before_after"]

    lines = [
        "# Resumen Experimental: Neuroevolución T-Rex Runner (GA vs. PSO)",
        "",
        "## Comparación de Metaheurísticas",
        "",
        "| Métrica | GA | PSO |",
        "| :--- | ---: | ---: |",
        f"| Ejecuciones independientes | {ga['runs']} | {pso['runs']} |",
        f"| Mejor aptitud histórica | {ga['best_fitness']:.2f} | {pso['best_fitness']:.2f} |",
        f"| Aptitud final promedio | {ga['mean_fitness']:.2f} | {pso['mean_fitness']:.2f} |",
        f"| Desviación estándar | {ga['std_fitness']:.2f} | {pso['std_fitness']:.2f} |",
        f"| Evaluaciones al 95% de convergencia | {ga['mean_convergence_evals_95pct']:.1f} | {pso['mean_convergence_evals_95pct']:.1f} |",
        f"| Tiempo promedio (s) | {ga['mean_time_seconds']:.2f} | {pso['mean_time_seconds']:.2f} |",
        "",
        "## Evaluación Antes y Después del Entrenamiento (Semillas de Prueba)",
        "",
        "| Métrica | Antes (Aleatoria) | Después (GA) | Después (PSO) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Distancia recorrida promedio | {ba['random']['mean_distance']:.1f} | {ba['ga']['mean_distance']:.1f} | {ba['pso']['mean_distance']:.1f} |",
        f"| Marcador del juego promedio (canvas) | {ba['random']['mean_canvas_score']:.0f} | {ba['ga']['mean_canvas_score']:.0f} | {ba['pso']['mean_canvas_score']:.0f} |",
        f"| Obstáculos superados promedio | {ba['random']['mean_obstacles']:.2f} | {ba['ga']['mean_obstacles']:.2f} | {ba['pso']['mean_obstacles']:.2f} |",
        f"| Tiempo de supervivencia promedio (s) | {ba['random']['mean_survival_seconds']:.2f} | {ba['ga']['mean_survival_seconds']:.2f} | {ba['pso']['mean_survival_seconds']:.2f} |",
        f"| Aptitud promedio | {ba['random']['mean_fitness']:.2f} | {ba['ga']['mean_fitness']:.2f} | {ba['pso']['mean_fitness']:.2f} |",
        "",
    ]
    return "\n".join(lines)


def _save_trained_mlp(
    objective: TRexObjective,
    params: Sequence[float],
    path: Path,
) -> None:
    mlp = MLP(
        input_size=objective.mlp.input_size,
        hidden_size=objective.mlp.hidden_size,
        output_size=objective.mlp.output_size,
        hidden_activation=objective.mlp.hidden_activation,
        output_activation=objective.mlp.output_activation,
        threshold=objective.mlp.threshold,
        weights=params,
    )
    mlp.save(path)


def _execute_single_run(
    algo: str,
    run_idx: int,
    cfg: ExperimentConfig,
) -> Tuple[str, int, OptimizationResult]:
    """Run one independent GA or PSO optimization (picklable for ProcessPool)."""
    seed = cfg.base_seed + run_idx
    objective = TRexObjective(
        hidden_activation=cfg.hidden_activation,
        seeds=cfg.train_seeds,
        max_ticks=cfg.max_ticks,
        clear_time_ms=cfg.clear_time_ms,
        obstacle_weight=cfg.obstacle_weight,
    )
    if algo == "GA":
        res = GeneticAlgorithm(
            GAConfig(
                dimensions=objective.dimensions,
                population_size=cfg.population_size,
                generations=cfg.generations,
                max_evaluations=cfg.eval_budget,
                seed=seed,
            )
        ).run(objective)
    else:
        res = ParticleSwarmOptimizer(
            PSOConfig(
                dimensions=objective.dimensions,
                swarm_size=cfg.population_size,
                iterations=cfg.generations,
                max_evaluations=cfg.eval_budget,
                seed=seed,
            )
        ).run(objective)
    return (algo, run_idx, res)


def run_experiments(
    config: Optional[ExperimentConfig] = None,
    output_dir: Union[str, Path] = "results",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run GA and PSO experiments, export models, metrics, CSV, and SVG charts."""
    cfg = config or ExperimentConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    objective = TRexObjective(
        hidden_activation=cfg.hidden_activation,
        seeds=cfg.train_seeds,
        max_ticks=cfg.max_ticks,
        clear_time_ms=cfg.clear_time_ms,
        obstacle_weight=cfg.obstacle_weight,
    )

    ga_slots: List[Optional[OptimizationResult]] = [None] * cfg.runs
    pso_slots: List[Optional[OptimizationResult]] = [None] * cfg.runs
    tasks = [
        (algo, idx)
        for idx in range(cfg.runs)
        for algo in ("GA", "PSO")
    ]
    worker_count = (
        min(len(tasks), os.cpu_count() or 1)
        if cfg.workers <= 0
        else min(len(tasks), cfg.workers)
    )

    wall_start = time.perf_counter()
    if worker_count <= 1:
        for algo, run_idx in tasks:
            seed = cfg.base_seed + run_idx
            if verbose:
                print(
                    f"[Run {run_idx + 1}/{cfg.runs}] seed={seed} -> {algo}...",
                    flush=True,
                )
            _, _, res = _execute_single_run(algo, run_idx, cfg)
            if algo == "GA":
                ga_slots[run_idx] = res
            else:
                pso_slots[run_idx] = res
            if verbose:
                print(
                    f"  {algo} best={res.best_fitness:.2f} "
                    f"evals={res.total_evaluations} time={res.total_time_seconds:.2f}s",
                    flush=True,
                )
    else:
        if verbose:
            print(
                f"Launching {len(tasks)} runs across {worker_count} workers...",
                flush=True,
            )
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            futures = [
                pool.submit(_execute_single_run, algo, run_idx, cfg)
                for algo, run_idx in tasks
            ]
            for fut in as_completed(futures):
                algo, run_idx, res = fut.result()
                if algo == "GA":
                    ga_slots[run_idx] = res
                else:
                    pso_slots[run_idx] = res
                if verbose:
                    print(
                        f"  [Done Run {run_idx + 1}/{cfg.runs}] {algo} "
                        f"best={res.best_fitness:.2f} "
                        f"evals={res.total_evaluations} time={res.total_time_seconds:.2f}s",
                        flush=True,
                    )

    ga_runs = [r for r in ga_slots if r is not None]
    pso_runs = [r for r in pso_slots if r is not None]

    best_ga = max(ga_runs, key=lambda r: r.best_fitness)
    best_pso = max(pso_runs, key=lambda r: r.best_fitness)

    _save_trained_mlp(objective, best_ga.best_params, out / "best_ga_mlp.json")
    _save_trained_mlp(objective, best_pso.best_params, out / "best_pso_mlp.json")
    best_ga.save(out / "best_ga_result.json")
    best_pso.save(out / "best_pso_result.json")

    random_seeds = tuple(cfg.base_seed + 100 + i for i in range(cfg.runs))
    before_after = evaluate_before_after(
        best_ga_params=best_ga.best_params,
        best_pso_params=best_pso.best_params,
        objective=objective,
        test_seeds=cfg.test_seeds,
        random_seeds=random_seeds,
        test_max_ticks=cfg.test_max_ticks,
    )

    # Build aligned evaluation checkpoints for fair GA vs PSO convergence curves
    step_size = max(1, cfg.population_size)
    checkpoints = list(range(step_size, cfg.eval_budget + 1, step_size))
    if not checkpoints or checkpoints[-1] != cfg.eval_budget:
        checkpoints.append(cfg.eval_budget)

    ga_curves = [_sample_best_at_checkpoints(r.history, checkpoints) for r in ga_runs]
    pso_curves = [_sample_best_at_checkpoints(r.history, checkpoints) for r in pso_runs]
    ga_mean_curve = [
        sum(curve[i] for curve in ga_curves) / len(ga_curves)
        for i in range(len(checkpoints))
    ]
    pso_mean_curve = [
        sum(curve[i] for curve in pso_curves) / len(pso_curves)
        for i in range(len(checkpoints))
    ]

    with (out / "history_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["evaluations", "ga_mean_best_fitness", "pso_mean_best_fitness"])
        for ev, g_val, p_val in zip(checkpoints, ga_mean_curve, pso_mean_curve):
            writer.writerow([ev, f"{g_val:.4f}", f"{p_val:.4f}"])

    # SVG plots
    save_line_chart_svg(
        series=[
            (
                "Mejor aptitud histórica",
                [h.step for h in best_ga.history],
                [h.best_ever_fitness for h in best_ga.history],
                "#2563eb",
            ),
            (
                "Aptitud promedio",
                [h.step for h in best_ga.history],
                [h.mean_fitness for h in best_ga.history],
                "#f59e0b",
            ),
        ],
        title="Evolución de Aptitud — Algoritmo Genético (Mejor Ejecución)",
        xlabel="Generación",
        ylabel="Aptitud f(θ)",
        out_path=out / "convergence_ga.svg",
    )

    save_line_chart_svg(
        series=[
            (
                "Mejor aptitud histórica",
                [h.step for h in best_pso.history],
                [h.best_ever_fitness for h in best_pso.history],
                "#059669",
            ),
            (
                "Aptitud promedio",
                [h.step for h in best_pso.history],
                [h.mean_fitness for h in best_pso.history],
                "#f59e0b",
            ),
        ],
        title="Evolución de Aptitud — PSO (Mejor Ejecución)",
        xlabel="Iteración",
        ylabel="Aptitud f(θ)",
        out_path=out / "convergence_pso.svg",
    )

    save_line_chart_svg(
        series=[
            ("GA (promedio)", checkpoints, ga_mean_curve, "#2563eb"),
            ("PSO (promedio)", checkpoints, pso_mean_curve, "#059669"),
        ],
        title=f"Curvas Promedio de Convergencia ({cfg.runs} ejecuciones): GA vs. PSO",
        xlabel="Evaluaciones de la función objetivo",
        ylabel="Mejor aptitud histórica promedio",
        out_path=out / "comparison_ga_vs_pso.svg",
    )

    save_bar_comparison_svg(
        categories=["Antes (Aleatoria)", "Después (GA)", "Después (PSO)"],
        values=[
            before_after["random"]["mean_fitness"],
            before_after["ga"]["mean_fitness"],
            before_after["pso"]["mean_fitness"],
        ],
        colors=["#9ca3af", "#2563eb", "#059669"],
        title="Desempeño Antes vs. Después del Entrenamiento (Semillas de Prueba)",
        ylabel="Aptitud promedio f(θ)",
        out_path=out / "before_after.svg",
    )

    summary: Dict[str, Any] = {
        "config": asdict(cfg),
        "total_wall_seconds": time.perf_counter() - wall_start,
        "algorithms": {
            "GA": _summarize_algorithm(ga_runs),
            "PSO": _summarize_algorithm(pso_runs),
        },
        "before_after": before_after,
        "convergence_curves": {
            "evaluations": checkpoints,
            "ga_mean_best_fitness": ga_mean_curve,
            "pso_mean_best_fitness": pso_mean_curve,
        },
    }

    with (out / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    (out / "summary.md").write_text(_build_markdown_summary(summary), encoding="utf-8")

    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for running neuroevolution experiments."""
    parser = argparse.ArgumentParser(
        description="Run GA vs PSO neuroevolution experiments for T-Rex Runner."
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--budget", type=int, default=900)
    parser.add_argument("--max-ticks", type=int, default=10000)
    parser.add_argument("--test-max-ticks", type=int, default=18000)
    parser.add_argument("--activation", choices=("tanh", "relu"), default="tanh")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    cfg = ExperimentConfig(
        runs=args.runs,
        population_size=args.population,
        generations=args.generations,
        eval_budget=args.budget,
        max_ticks=args.max_ticks,
        test_max_ticks=args.test_max_ticks,
        hidden_activation=args.activation,
        base_seed=args.seed,
        workers=args.workers,
    )
    summary = run_experiments(cfg, output_dir=args.output_dir, verbose=not args.quiet)
    if not args.quiet:
        print("\n" + _build_markdown_summary(summary))


if __name__ == "__main__":
    main()
