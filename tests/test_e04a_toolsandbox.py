from __future__ import annotations

import json
import unittest
from pathlib import Path

from agentmemory.evaluation.e04a_toolsandbox import (
    decision_messages,
    deterministic_label_mapping,
    outcome_for_action,
    suppression_payload,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_first() -> dict:
    path = PROJECT_ROOT / "data/e04a/e04a_scenarios.jsonl"
    return json.loads(path.read_text().splitlines()[0])


class E04AToolSandboxTests(unittest.TestCase):
    def test_frozen_selection_is_exactly_15_unique_k4(self) -> None:
        rows = [
            json.loads(line)
            for line in (PROJECT_ROOT / "data/e04a/e04a_scenarios.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(rows), 15)
        self.assertEqual(len({row["base_scenario"] for row in rows}), 15)
        self.assertTrue(all(row["K"] == 4 for row in rows))
        self.assertTrue(all(all(row["e04a_integrity"].values()) for row in rows))

    def test_mapping_is_deterministic_and_bijective(self) -> None:
        candidate = load_first()
        kwargs = dict(model_key="qwen", seed=0, protocol_seed=20260814)
        first = deterministic_label_mapping(candidate, ["A", "B", "C", "D"], **kwargs)
        second = deterministic_label_mapping(candidate, ["A", "B", "C", "D"], **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"primary", "fallback", "distractor_0", "distractor_1"})

    def test_plus_minus_messages_change_only_memory_field(self) -> None:
        candidate = load_first()
        mapping = deterministic_label_mapping(
            candidate, ["A", "B", "C", "D"], model_key="qwen", seed=0, protocol_seed=20260814
        )
        plus = decision_messages(candidate, mapping, [], "Use fallback.")
        minus = decision_messages(candidate, mapping, [], None)
        self.assertEqual(plus[0], minus[0])
        plus_payload = json.loads(plus[1]["content"])
        minus_payload = json.loads(minus[1]["content"])
        self.assertEqual(plus_payload.pop("retrieved_procedural_memory"), "Use fallback.")
        self.assertEqual(plus_payload, minus_payload)

    def test_suppression_and_normalization(self) -> None:
        vector, s_delta = suppression_payload(
            {"primary": 0.1, "fallback": 0.8, "distractor_0": 0.05, "distractor_1": 0.05},
            {"primary": 0.6, "fallback": 0.2, "distractor_0": 0.1, "distractor_1": 0.1},
            {"primary"},
        )
        self.assertAlmostEqual(vector["primary"], 0.5)
        self.assertAlmostEqual(s_delta, 0.5)
        candidate = load_first()
        self.assertAlmostEqual(outcome_for_action(candidate, "primary", "target")["normalized_utility"], 1.0)
        self.assertAlmostEqual(outcome_for_action(candidate, "fallback", "target")["normalized_utility"], 0.0)

    def test_memories_are_model_native_and_valid(self) -> None:
        rows = [
            json.loads(line)
            for line in (PROJECT_ROOT / "data/e04a/e04a_memories.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({(row["model"], row["candidate_id"]) for row in rows}), 30)
        self.assertTrue(all(row["memory_valid"] and not row["rewrite_or_repair"] for row in rows))


if __name__ == "__main__":
    unittest.main()
