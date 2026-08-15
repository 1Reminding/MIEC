from __future__ import annotations

import random
import unittest

from agentmemory.baselines.e00_micro import METHODS, target_action
from agentmemory.envs.micro_pomdp import MicroPOMDP, Regime
from agentmemory.evaluation.e00_micro import (
    _simulate_method,
    geometric_capped_delay,
    geometric_coverage,
    iter_sweep_records,
    theoretical_metrics,
)


class MicroPOMDPTest(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = MicroPOMDP(
            k=4,
            source_a0_success_probability=0.2,
            target_a0_success_probability=1.0,
            success_reward=1.0,
            failure_reward=0.0,
            fallback_reward=0.6,
            distractor_reward=0.3,
        )

    def test_regime_ordering(self) -> None:
        self.assertLess(
            self.environment.expected_reward(Regime.SOURCE, 0),
            self.environment.expected_reward(Regime.SOURCE, 1),
        )
        self.assertGreater(
            self.environment.expected_reward(Regime.TARGET, 0),
            self.environment.expected_reward(Regime.TARGET, 1),
        )

    def test_deterministic_memory_never_observes_counterevidence(self) -> None:
        result = _simulate_method(
            method="deterministic_memory",
            environment=self.environment,
            source_steps=3,
            target_steps=5,
            exploration_budget=0.1,
            source_uniforms=[0.9] * 3,
            target_uniforms=[0.0] * 5,
            policy_seed=7,
        )
        self.assertFalse(result["counterevidence_observed"])
        self.assertEqual(result["detection_delay_capped"], 6)
        self.assertEqual(result["distinguishing_action_count"], 0)

    def test_oracle_budget_one_detects_on_first_step(self) -> None:
        result = _simulate_method(
            method="oracle_targeted_audit",
            environment=self.environment,
            source_steps=2,
            target_steps=4,
            exploration_budget=1.0,
            source_uniforms=[0.9] * 2,
            target_uniforms=[0.0] * 4,
            policy_seed=8,
        )
        self.assertTrue(result["counterevidence_observed"])
        self.assertEqual(result["first_counterevidence_step"], 1)
        self.assertEqual(result["audit_attempts"], 1)

    def test_random_exploration_uses_full_action_space(self) -> None:
        rng = random.Random(3)
        actions = {
            target_action(
                "epsilon_random_exploration",
                step_index=step,
                k=4,
                exploration_budget=1.0,
                detected=False,
                rng=rng,
            ).action
            for step in range(100)
        }
        self.assertEqual(actions, {0, 1, 2, 3})

    def test_geometric_formulas(self) -> None:
        self.assertAlmostEqual(geometric_coverage(0.5, 2), 0.75)
        self.assertAlmostEqual(geometric_capped_delay(0.5, 2), 1.75)
        coverage, delay = theoretical_metrics(
            "epsilon_random_exploration",
            k=4,
            exploration_budget=0.2,
            evidence_probability=1.0,
            horizon=10,
        )
        self.assertAlmostEqual(coverage, geometric_coverage(0.05, 10))
        self.assertAlmostEqual(delay, geometric_capped_delay(0.05, 10))

    def test_sweep_records_are_reconstructable_and_versioned(self) -> None:
        config = {
            "experiment": "E00-A",
            "schema_version": 1,
            "seed": 5,
            "parameters": {
                "k_values": [2],
                "source_steps": 3,
                "target_steps": 4,
                "exploration_budgets": [0.5],
                "evidence_success_probabilities": [1.0],
                "replicates": 2,
            },
            "environment": {
                "source_a0_success_probability": 0.2,
                "success_reward": 1.0,
                "failure_reward": 0.0,
                "fallback_reward": 0.6,
                "distractor_reward": 0.3,
            },
            "methods": list(METHODS),
            "_provenance": {
                "config_sha256": "config-digest",
                "implementation_sha256": "implementation-digest",
            },
        }
        records = list(iter_sweep_records(config))
        self.assertEqual(len(records), 2 * len(METHODS))
        self.assertEqual(len({record["run_id"] for record in records}), len(records))
        for record in records:
            self.assertEqual(record["config_sha256"], "config-digest")
            self.assertEqual(
                record["implementation_sha256"],
                "implementation-digest",
            )
            self.assertEqual(len(record["source_actions"]), 3)
            self.assertEqual(len(record["source_rewards"]), 3)
            self.assertEqual(len(record["target_actions"]), 4)
            self.assertEqual(len(record["target_rewards"]), 4)
            self.assertAlmostEqual(
                record["source_return"],
                sum(record["source_rewards"]),
            )
            self.assertAlmostEqual(
                record["target_return"],
                sum(record["target_rewards"]),
            )

    def test_invalid_environment_rejects_non_reversal(self) -> None:
        with self.assertRaises(ValueError):
            MicroPOMDP(
                k=2,
                source_a0_success_probability=0.8,
                target_a0_success_probability=1.0,
                fallback_reward=0.6,
            )


if __name__ == "__main__":
    unittest.main()
