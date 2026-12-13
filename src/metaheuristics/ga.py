"""Real-coded Genetic Algorithm (GA) optimizer for neuroevolution."""

from dataclasses import asdict, dataclass
import random
import time
from typing import Callable, List, Optional, Sequence, Tuple

from .base import (
    HistoryEntry,
    OptimizationResult,
    clamp_vector,
    compute_fitness_stats,
    init_uniform_vector,
    validate_bounds,
)


@dataclass(frozen=True)
class GAConfig:
    """Hyperparameters for the real-coded Genetic Algorithm."""

    dimensions: int = 21
    population_size: int = 30
    generations: int = 30
    tournament_size: int = 3
    crossover_rate: float = 0.8
    crossover_type: str = "arithmetic"
    mutation_rate: float = 0.1
    mutation_sigma: float = 0.2
    mutation_type: str = "gaussian"
    elitism_count: int = 1
    init_bounds: Tuple[float, float] = (-1.0, 1.0)
    search_bounds: Optional[Tuple[float, float]] = (-5.0, 5.0)
    max_evaluations: Optional[int] = None
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.dimensions <= 0:
            raise ValueError("dimensions must be positive.")
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2.")
        if self.generations < 1:
            raise ValueError("generations must be at least 1.")
        if not (1 <= self.tournament_size <= self.population_size):
            raise ValueError(
                "tournament_size must be between 1 and population_size."
            )
        if not (0.0 <= self.crossover_rate <= 1.0):
            raise ValueError("crossover_rate must be in [0, 1].")
        if self.crossover_type not in ("arithmetic", "uniform"):
            raise ValueError(
                "crossover_type must be 'arithmetic' or 'uniform'."
            )
        if not (0.0 <= self.mutation_rate <= 1.0):
            raise ValueError("mutation_rate must be in [0, 1].")
        if self.mutation_sigma < 0.0:
            raise ValueError("mutation_sigma must be non-negative.")
        if self.mutation_type not in ("gaussian", "uniform"):
            raise ValueError("mutation_type must be 'gaussian' or 'uniform'.")
        if not (0 <= self.elitism_count < self.population_size):
            raise ValueError(
                "elitism_count must satisfy 0 <= elitism_count < population_size."
            )
        validate_bounds(self.init_bounds, "init_bounds")
        if self.search_bounds is not None:
            validate_bounds(self.search_bounds, "search_bounds")
        if self.max_evaluations is not None and self.max_evaluations < 1:
            raise ValueError("max_evaluations must be at least 1 when set.")


class GeneticAlgorithm:
    """Real-coded GA with tournament selection, crossover, mutation, and elitism."""

    def __init__(self, config: Optional[GAConfig] = None) -> None:
        self.config = config or GAConfig()

    def _tournament_select(
        self,
        population: Sequence[List[float]],
        fitnesses: Sequence[float],
        rng: random.Random,
    ) -> List[float]:
        candidates = rng.sample(
            range(len(population)), self.config.tournament_size
        )
        best_idx = max(candidates, key=lambda idx: fitnesses[idx])
        return list(population[best_idx])

    def _crossover(
        self,
        parent_a: Sequence[float],
        parent_b: Sequence[float],
        rng: random.Random,
    ) -> Tuple[List[float], List[float]]:
        if rng.random() >= self.config.crossover_rate:
            return list(parent_a), list(parent_b)

        if self.config.crossover_type == "arithmetic":
            alpha = rng.random()
            inv_alpha = 1.0 - alpha
            child_a = [
                alpha * a + inv_alpha * b for a, b in zip(parent_a, parent_b)
            ]
            child_b = [
                inv_alpha * a + alpha * b for a, b in zip(parent_a, parent_b)
            ]
            return child_a, child_b

        child_a = []
        child_b = []
        for a, b in zip(parent_a, parent_b):
            if rng.random() < 0.5:
                child_a.append(a)
                child_b.append(b)
            else:
                child_a.append(b)
                child_b.append(a)
        return child_a, child_b

    def _mutate(
        self, chromosome: List[float], rng: random.Random
    ) -> List[float]:
        sigma = self.config.mutation_sigma
        rate = self.config.mutation_rate
        is_gaussian = self.config.mutation_type == "gaussian"

        mutated = list(chromosome)
        for idx, gene in enumerate(mutated):
            if rng.random() < rate:
                delta = (
                    rng.gauss(0.0, sigma)
                    if is_gaussian
                    else rng.uniform(-sigma, sigma)
                )
                mutated[idx] = gene + delta
        return clamp_vector(mutated, self.config.search_bounds)

    def run(
        self,
        fitness_fn: Callable[[Sequence[float]], float],
        on_step: Optional[Callable[[HistoryEntry], None]] = None,
    ) -> OptimizationResult:
        """Maximize ``fitness_fn`` over real vectors of length ``config.dimensions``."""
        cfg = self.config
        rng = random.Random(cfg.seed)
        start_time = time.perf_counter()

        init_bounds = validate_bounds(cfg.init_bounds, "init_bounds")
        search_bounds = (
            validate_bounds(cfg.search_bounds, "search_bounds")
            if cfg.search_bounds is not None
            else None
        )

        initial_limit = (
            min(cfg.population_size, cfg.max_evaluations)
            if cfg.max_evaluations is not None
            else cfg.population_size
        )

        population: List[List[float]] = []
        fitnesses: List[float] = []
        evaluations = 0

        for _ in range(initial_limit):
            vec = init_uniform_vector(cfg.dimensions, init_bounds, rng)
            vec = clamp_vector(vec, search_bounds)
            fit = float(fitness_fn(vec))
            population.append(vec)
            fitnesses.append(fit)
            evaluations += 1

        best_idx = max(range(len(population)), key=lambda i: fitnesses[i])
        best_ever_params = list(population[best_idx])
        best_ever_fitness = fitnesses[best_idx]

        best_gen, mean_gen, std_gen = compute_fitness_stats(fitnesses)
        history: List[HistoryEntry] = [
            HistoryEntry(
                step=0,
                evaluations=evaluations,
                best_fitness=best_gen,
                mean_fitness=mean_gen,
                std_fitness=std_gen,
                best_ever_fitness=best_ever_fitness,
                elapsed_seconds=time.perf_counter() - start_time,
            )
        ]
        if on_step is not None:
            on_step(history[0])

        for gen in range(1, cfg.generations + 1):
            if (
                cfg.max_evaluations is not None
                and evaluations >= cfg.max_evaluations
            ):
                break

            ranked_indices = sorted(
                range(len(population)),
                key=lambda i: fitnesses[i],
                reverse=True,
            )

            next_population: List[List[float]] = [
                list(population[idx])
                for idx in ranked_indices[: cfg.elitism_count]
            ]
            next_fitnesses: List[float] = [
                fitnesses[idx] for idx in ranked_indices[: cfg.elitism_count]
            ]

            needed = cfg.population_size - cfg.elitism_count
            if cfg.max_evaluations is not None:
                needed = min(needed, cfg.max_evaluations - evaluations)

            offspring: List[List[float]] = []
            while len(offspring) < needed:
                p1 = self._tournament_select(population, fitnesses, rng)
                p2 = self._tournament_select(population, fitnesses, rng)
                c1, c2 = self._crossover(p1, p2, rng)
                offspring.append(self._mutate(c1, rng))
                if len(offspring) < needed:
                    offspring.append(self._mutate(c2, rng))

            for child in offspring:
                fit = float(fitness_fn(child))
                evaluations += 1
                next_population.append(child)
                next_fitnesses.append(fit)
                if fit > best_ever_fitness:
                    best_ever_fitness = fit
                    best_ever_params = list(child)

            population = next_population
            fitnesses = next_fitnesses

            best_gen, mean_gen, std_gen = compute_fitness_stats(fitnesses)
            entry = HistoryEntry(
                step=gen,
                evaluations=evaluations,
                best_fitness=best_gen,
                mean_fitness=mean_gen,
                std_fitness=std_gen,
                best_ever_fitness=best_ever_fitness,
                elapsed_seconds=time.perf_counter() - start_time,
            )
            history.append(entry)
            if on_step is not None:
                on_step(entry)

        total_time = time.perf_counter() - start_time
        return OptimizationResult(
            algorithm="GA",
            best_params=tuple(best_ever_params),
            best_fitness=best_ever_fitness,
            history=tuple(history),
            total_evaluations=evaluations,
            total_time_seconds=total_time,
            config=asdict(cfg),
        )
