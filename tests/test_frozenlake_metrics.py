from __future__ import annotations

import unittest
from pathlib import Path

from agentmemory.evaluation.e00_frozenlake import (
    EVIDENCE_CONDITIONS,
    METHODS,
    load_frozenlake_config,
)
from agentmemory.evaluation.metrics import (
    aggregate_target,
    build_sequence_summaries,
)


def episode_record(
    *,
    cell_id: str,
    episode: int,
    coverage: bool,
    first_episode: int | None,
) -> dict:
    return {
        "record_type": "target_episode",
        "cell_id": cell_id,
        "map_id": "map",
        "seed": 0,
        "episode": episode,
        "target_horizon_episodes": 2,
        "drift_type": "off_support",
        "evidence_condition": "endogenous",
        "method": "procedural_memory",
        "primary_analysis_eligible": True,
        "evidence_ever_observed": coverage,
        "first_counterevidence_episode": first_episode,
        "first_counterevidence_step": first_episode,
        "reward": 1.0,
        "cost": 0.1,
        "utility": 0.9,
        "path_length": 2,
        "success": True,
        "chosen_action": "A1",
        "verifier_triggered": False,
        "verifier_triggered_before_counterevidence": False,
        "memory_updated": False,
        "audit_performed": False,
        "audit_cost": 0.0,
        "fallback_executed": True,
        "fallback_success": True,
    }


class FrozenLakeMetricsTest(unittest.TestCase):
    def test_right_censoring_uses_horizon_plus_one(self) -> None:
        records = [
            episode_record(
                cell_id="censored",
                episode=episode,
                coverage=False,
                first_episode=None,
            )
            for episode in (1, 2)
        ]
        summary = build_sequence_summaries(records)[0]
        self.assertFalse(summary["evidence_coverage"])
        self.assertIsNone(summary["detection_delay_episodes_detected"])
        self.assertEqual(summary["detection_delay_episodes_capped"], 3)

    def test_detected_delay_is_not_dropped(self) -> None:
        records = [
            episode_record(
                cell_id="detected",
                episode=episode,
                coverage=episode >= 1,
                first_episode=1,
            )
            for episode in (1, 2)
        ]
        sequence = build_sequence_summaries(records)
        row = aggregate_target(sequence)[0]
        self.assertEqual(row["evidence_coverage"], 1.0)
        self.assertEqual(row["detection_delay_episodes_detected_mean"], 1)
        self.assertEqual(row["detection_delay_episodes_capped_mean"], 1)

    def test_configs_preserve_the_full_matched_matrix(self) -> None:
        root = Path(__file__).resolve().parents[1] / "configs/e00"
        for name in ("frozenlake_debug.json", "frozenlake_full.json"):
            config = load_frozenlake_config(root / name)
            self.assertEqual(tuple(config["matrix"]["methods"]), METHODS)
            self.assertEqual(
                {
                    key: tuple(value)
                    for key, value in config["matrix"][
                        "evidence_conditions"
                    ].items()
                },
                EVIDENCE_CONDITIONS,
            )


if __name__ == "__main__":
    unittest.main()
