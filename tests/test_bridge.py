"""Unit tests for the headless T-Rex simulator bridge."""

import random
import unittest

from src.bridge import TRexEnv, check_collision, evaluate_policy
from src.bridge.constants import (
    CACTUS_LARGE,
    CACTUS_SMALL,
    PTERODACTYL,
    TREX_GROUND_Y_POS,
    TREX_START_X_POS,
)
from src.bridge.env import Obstacle


class TRexBridgeTests(unittest.TestCase):
    """Verify physics, hitboxes, determinism, and evaluation metrics."""

    def test_jump_arc_and_short_vs_full_jump(self) -> None:
        env_full = TRexEnv(clear_time_ms=5000.0)
        env_full.reset(seed=1)
        min_y_full = TREX_GROUND_Y_POS
        while True:
            _, _, _ = env_full.step(True)
            min_y_full = min(min_y_full, env_full.trex_y)
            if not env_full.jumping:
                break
        self.assertEqual(env_full.trex_y, TREX_GROUND_Y_POS)
        self.assertLess(min_y_full, 40)

        env_short = TRexEnv(clear_time_ms=5000.0)
        env_short.reset(seed=1)
        min_y_short = TREX_GROUND_Y_POS
        _, _, _ = env_short.step(True)
        while env_short.jumping:
            min_y_short = min(min_y_short, env_short.trex_y)
            _, _, _ = env_short.step(False)
        self.assertEqual(env_short.trex_y, TREX_GROUND_Y_POS)
        self.assertGreater(min_y_short, min_y_full)

    def test_collisions_for_cactus_and_pterodactyl_altitudes(self) -> None:
        rng = random.Random(42)

        cactus_small = Obstacle.spawn(CACTUS_SMALL, speed=6.0, rng=rng)
        cactus_small.x_pos = float(TREX_START_X_POS + 5)
        self.assertTrue(
            check_collision(cactus_small, TREX_START_X_POS, TREX_GROUND_Y_POS)
        )
        self.assertFalse(
            check_collision(cactus_small, TREX_START_X_POS, 20.0)
        )

        cactus_large = Obstacle.spawn(CACTUS_LARGE, speed=6.0, rng=rng)
        cactus_large.x_pos = float(TREX_START_X_POS + 5)
        self.assertTrue(
            check_collision(cactus_large, TREX_START_X_POS, TREX_GROUND_Y_POS)
        )

        ptero_high = Obstacle.spawn(PTERODACTYL, speed=9.0, rng=rng)
        ptero_high.y_pos = 50
        ptero_high.x_pos = float(TREX_START_X_POS + 5)
        self.assertFalse(
            check_collision(ptero_high, TREX_START_X_POS, TREX_GROUND_Y_POS)
        )
        self.assertTrue(
            check_collision(ptero_high, TREX_START_X_POS, 45.0)
        )

        ptero_low = Obstacle.spawn(PTERODACTYL, speed=9.0, rng=rng)
        ptero_low.y_pos = 100
        ptero_low.x_pos = float(TREX_START_X_POS + 5)
        self.assertTrue(
            check_collision(ptero_low, TREX_START_X_POS, TREX_GROUND_Y_POS)
        )

    def test_determinism_with_same_seed(self) -> None:
        env_a = TRexEnv(max_ticks=500)
        env_b = TRexEnv(max_ticks=500)

        policy = lambda x: x[0] < 0.18 and x[1] < 0.75
        res_a = env_a.run_episode(policy, seed=1234)
        res_b = env_b.run_episode(policy, seed=1234)

        self.assertEqual(res_a, res_b)

    def test_obstacle_clearing_and_fitness_formula(self) -> None:
        env = TRexEnv(max_ticks=1500, obstacle_weight=100.0)
        # Rule-based sanity agent: jump when obstacle is close and not high ptero
        res = env.run_episode(
            lambda x: x[0] < 0.18 and x[1] < 0.75,
            seed=101,
        )
        self.assertGreater(res["obstacles_cleared"], 0)
        expected_fitness = res["distance"] + 100.0 * res["obstacles_cleared"]
        self.assertAlmostEqual(res["fitness"], expected_fitness, places=6)

    def test_max_ticks_limit_prevents_infinite_run(self) -> None:
        env = TRexEnv(max_ticks=60, clear_time_ms=5000.0)
        res = env.run_episode(lambda _: False, seed=7)
        self.assertEqual(res["ticks"], 60.0)
        self.assertEqual(res["crashed"], 0.0)

    def test_evaluate_policy_averages_three_seeds(self) -> None:
        eval_res = evaluate_policy(
            lambda x: x[0] < 0.18 and x[1] < 0.75,
            seeds=(101, 202, 303),
            max_ticks=2000,
        )
        self.assertEqual(len(eval_res.per_seed), 3)
        manual_avg = sum(r["fitness"] for r in eval_res.per_seed) / 3.0
        self.assertAlmostEqual(eval_res.fitness, manual_avg, places=6)
        self.assertGreater(eval_res.mean_obstacles, 0.0)


if __name__ == "__main__":
    unittest.main()
