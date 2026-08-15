from __future__ import annotations

import unittest
from pathlib import Path

from agentmemory.evaluation.e01_metrics import aggregate_sequences
from agentmemory.evaluation.e02a_frozenlake import load_e02a_config
from agentmemory.evaluation.e02a_metrics import (
    CC,
    DC,
    NM_FC,
    annotate_reopening,
    evaluate_compact_gates,
    evaluate_dynamic_diagnostic,
    evaluate_gate_r,
)


def sequence(
    condition: str,
    *,
    p_a0: float,
    coverage: bool,
    capped_time: float,
    revoked: bool,
    revocation_time: float | None,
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
        "time_to_counterevidence_detected": (
            capped_time if coverage else None
        ),
        "time_to_counterevidence_capped": capped_time,
        "memory_revoked": revoked,
        "revocation_time_detected": revocation_time,
        "revocation_time_capped": (
            revocation_time if "oracle_revocation" in condition else None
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


def replay(
    representation: str,
    episode: int,
    suppression: float,
    *,
    error: float | None = None,
) -> dict:
    return {
        "representation": representation,
        "map_id": "map",
        "seed": 0,
        "episode_idx": episode,
        "suppression_s_t": suppression,
        "replay_abs_error": error,
        "prompt_token_count": 100 + episode,
        "previous_path_length": None if episode == 1 else 10,
        "previous_utility": None if episode == 1 else 0.5,
        "p_a0_plus_memory": 0.1,
    }


class E02AMetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_e02a_config(
            Path(__file__).resolve().parents[1]
            / "configs/e02a/frozenlake_debug.json"
        )

    def test_gate_r_uses_frozen_tolerance(self) -> None:
        records = [
            replay("verbose", 1, 0.9, error=0.0),
            replay("verbose", 2, 0.8, error=1e-6),
        ]
        self.assertEqual(
            evaluate_gate_r(records, 1e-6)["status"], "PASS"
        )
        records[-1]["replay_abs_error"] = 1.1e-6
        self.assertEqual(
            evaluate_gate_r(records, 1e-6)["status"], "FAIL"
        )

    def test_compact_gate_m_and_u_can_pass(self) -> None:
        sequences = [
            sequence(
                CC,
                p_a0=0.1,
                coverage=False,
                capped_time=6,
                revoked=False,
                revocation_time=6,
                a0_rate=0.1,
                utility=0.5,
                path=10,
            ),
            sequence(
                DC,
                p_a0=0.9,
                coverage=True,
                capped_time=0,
                revoked=True,
                revocation_time=0,
                a0_rate=0.9,
                utility=0.7,
                path=6,
            ),
            sequence(
                NM_FC,
                p_a0=0.9,
                coverage=True,
                capped_time=0,
                revoked=False,
                revocation_time=None,
                a0_rate=0.9,
                utility=0.7,
                path=6,
            ),
        ]
        rows = aggregate_sequences(sequences)
        gates = evaluate_compact_gates(
            sequences, rows, self.config["thresholds"]
        )
        self.assertEqual(gates["gate_m"]["status"], "PASS")
        self.assertEqual(gates["gate_u"]["status"], "PASS")

    def test_reopening_annotation_and_diagnostic(self) -> None:
        records = annotate_reopening(
            [
                replay("verbose", 1, 0.9, error=0.0),
                replay("verbose", 2, 0.7, error=0.0),
                replay("compact", 1, 0.8),
                replay("compact", 2, 0.6),
            ]
        )
        self.assertAlmostEqual(
            records[1]["reopening_s_1_minus_s_t"], 0.2
        )
        diagnostic = evaluate_dynamic_diagnostic(
            records, self.config["thresholds"]
        )
        self.assertEqual(diagnostic["status"], "robust")


if __name__ == "__main__":
    unittest.main()
