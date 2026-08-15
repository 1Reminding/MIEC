from __future__ import annotations

import unittest
from pathlib import Path

from agentmemory.evaluation.e01_metrics import aggregate_sequences
from agentmemory.evaluation.e02a_metrics import CC, DC, NM_FC
from agentmemory.evaluation.e02b_frozenlake import load_e02b_config
from agentmemory.evaluation.e02b_metrics import (
    evaluate_model_gates,
    first_decision_suppression,
    spearman,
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


class E02BMetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.mistral = load_e02b_config(
            root / "configs/e02b/mistral_full.json"
        )
        self.llama = load_e02b_config(
            root / "configs/e02b/llama_full.json"
        )

    def test_configs_freeze_models_and_common_sampling(self) -> None:
        self.assertEqual(self.mistral["seed"], 20260812)
        self.assertEqual(self.llama["seed"], 20260812)
        self.assertEqual(self.mistral["matrix"], self.llama["matrix"])
        self.assertEqual(
            self.mistral["data"]["map_ids"],
            self.llama["data"]["map_ids"],
        )
        self.assertNotEqual(
            self.mistral["model_key"], self.llama["model_key"]
        )

    def test_first_decision_suppression_is_map_level(self) -> None:
        records = [
            {
                "episode_idx": 1,
                "map_id": f"m{map_index}",
                "suppression_s_t": value,
            }
            for map_index, value in enumerate(
                [0.2, 0.3, 0.4, 0.5, 0.6, -0.1]
            )
            for _ in range(3)
        ]
        result = first_decision_suppression(records)
        self.assertEqual(result["positive_map_count"], 5)
        self.assertEqual(result["map_count"], 6)
        self.assertAlmostEqual(result["median_s1"], 0.35)

    def test_frozen_model_gates_can_all_pass(self) -> None:
        templates = [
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
        sequences = []
        for map_index in range(6):
            for template in templates:
                item = dict(template)
                item["map_id"] = f"map{map_index}"
                item["cell_id"] = (
                    f"map{map_index}|{item['condition']}|seed=0"
                )
                sequences.append(item)
        suppression = {
            "median_s1": 0.5,
            "mean_s1": 0.5,
            "positive_map_count": 6,
            "map_count": 6,
            "by_map": {f"m{i}": 0.5 for i in range(6)},
        }
        gates = evaluate_model_gates(
            sequences=sequences,
            rows=aggregate_sequences(sequences),
            suppression=suppression,
            thresholds=self.mistral["thresholds"],
        )
        self.assertEqual(gates["gate_s"]["status"], "PASS")
        self.assertEqual(gates["gate_u"]["status"], "PASS")
        self.assertEqual(gates["gate_a"]["status"], "PASS")

    def test_spearman_handles_order_and_ties(self) -> None:
        self.assertAlmostEqual(
            spearman([1.0, 2.0, 3.0], [2.0, 4.0, 8.0]), 1.0
        )
        self.assertAlmostEqual(
            spearman([1.0, 2.0, 3.0], [8.0, 4.0, 2.0]), -1.0
        )
        self.assertIsNone(spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))


if __name__ == "__main__":
    unittest.main()
