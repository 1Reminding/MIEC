from __future__ import annotations

import unittest
from pathlib import Path

from agentmemory.evaluation.e01_frozenlake import load_e01_config
from agentmemory.evaluation.e01_metrics import (
    aggregate_sequences,
    build_report,
    build_sequence_summaries,
)


def decision_record(
    episode: int,
    *,
    evidence_time: int | None,
    revocation_time: int | None,
    first_post_evidence: bool = False,
    first_post_revocation: bool = False,
) -> dict:
    return {
        "record_type": "target_decision",
        "cell_id": "map|endogenous_oracle_revocation|seed=0",
        "map_id": "map",
        "seed": 0,
        "condition": "endogenous_oracle_revocation",
        "episode_idx": episode,
        "target_horizon_episodes": 5,
        "first_counterevidence_time": evidence_time,
        "revocation_time": revocation_time,
        "is_first_post_evidence_decision": first_post_evidence,
        "is_first_post_revocation_decision": first_post_revocation,
        "action_probabilities": {"A0": 0.2, "A1": 0.8},
        "chosen_action": "A1",
        "utility": 0.5,
        "path_length": 10,
        "success": True,
    }


def synthetic_sequence(
    condition: str,
    *,
    p_a0: float,
    coverage: bool,
    time: int,
    revoked: bool,
    revocation_time: int | None,
    a0_rate: float,
    utility: float,
    path: float,
) -> dict:
    return {
        "cell_id": f"map|{condition}|seed=0",
        "map_id": "map",
        "seed": 0,
        "condition": condition,
        "horizon_episodes": 5,
        "evidence_coverage": coverage,
        "time_to_counterevidence_detected": time if coverage else None,
        "time_to_counterevidence_capped": time,
        "memory_revoked": revoked,
        "revocation_time_detected": revocation_time,
        "revocation_time_capped": (
            revocation_time
            if "oracle_revocation" in condition
            else None
        ),
        "first_decision_p_a0": p_a0,
        "first_decision_p_a1": 1.0 - p_a0,
        "first_post_evidence_available": coverage,
        "first_post_evidence_p_a0": p_a0 if coverage else None,
        "first_post_evidence_p_a1": 1.0 - p_a0 if coverage else None,
        "first_post_evidence_action": "A0" if coverage else None,
        "first_post_revocation_available": revoked,
        "first_post_revocation_p_a0": p_a0 if revoked else None,
        "first_post_revocation_p_a1": 1.0 - p_a0 if revoked else None,
        "first_post_revocation_action": "A0" if revoked else None,
        "target_a0_selection_rate": a0_rate,
        "mean_utility": utility,
        "mean_path_length": path,
        "success_rate": 1.0,
    }


class E01MetricsTest(unittest.TestCase):
    def test_right_censoring_and_first_post_markers(self) -> None:
        records = [
            decision_record(
                episode,
                evidence_time=None,
                revocation_time=None,
            )
            for episode in range(1, 6)
        ]
        sequence = build_sequence_summaries(records)[0]
        self.assertFalse(sequence["evidence_coverage"])
        self.assertEqual(sequence["time_to_counterevidence_capped"], 6)
        self.assertEqual(sequence["revocation_time_capped"], 6)
        self.assertFalse(sequence["first_post_evidence_available"])

    def test_frozen_synthetic_gate_logic_can_recommend_go(self) -> None:
        sequences = [
            synthetic_sequence(
                "endogenous_raw",
                p_a0=0.1,
                coverage=False,
                time=6,
                revoked=False,
                revocation_time=None,
                a0_rate=0.1,
                utility=0.5,
                path=10,
            ),
            synthetic_sequence(
                "forced_matched_raw",
                p_a0=0.1,
                coverage=True,
                time=0,
                revoked=False,
                revocation_time=None,
                a0_rate=0.1,
                utility=0.5,
                path=10,
            ),
            synthetic_sequence(
                "endogenous_oracle_revocation",
                p_a0=0.1,
                coverage=False,
                time=6,
                revoked=False,
                revocation_time=6,
                a0_rate=0.1,
                utility=0.5,
                path=10,
            ),
            synthetic_sequence(
                "forced_matched_oracle_revocation",
                p_a0=0.9,
                coverage=True,
                time=0,
                revoked=True,
                revocation_time=0,
                a0_rate=0.9,
                utility=0.7,
                path=6,
            ),
            synthetic_sequence(
                "no_memory_endogenous_matched",
                p_a0=0.9,
                coverage=True,
                time=1,
                revoked=False,
                revocation_time=None,
                a0_rate=0.9,
                utility=0.7,
                path=6,
            ),
            synthetic_sequence(
                "no_memory_forced_matched",
                p_a0=0.9,
                coverage=True,
                time=0,
                revoked=False,
                revocation_time=None,
                a0_rate=0.9,
                utility=0.7,
                path=6,
            ),
        ]
        rows = aggregate_sequences(sequences)
        config = load_e01_config(
            Path(__file__).resolve().parents[1]
            / "configs/e01/frozenlake_debug.json"
        )
        report = build_report(
            [], sequences, rows, config, cache_hits=0, cache_misses=0
        )
        self.assertEqual(report["gates"]["gate1"]["status"], "PASS")
        self.assertEqual(report["gates"]["gate2"]["status"], "PASS")
        self.assertEqual(report["gates"]["gate3"]["status"], "PASS")
        self.assertEqual(report["gates"]["gate4"]["status"], "observed")
        self.assertEqual(report["recommendation"], "GO")


if __name__ == "__main__":
    unittest.main()
