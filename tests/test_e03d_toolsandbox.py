from __future__ import annotations

import unittest

from agentmemory.evaluation.e03d_toolsandbox import (
    aggregate_recoverability,
    deterministic_label_mapping,
    sample_label,
    source_messages,
    stable_uniform,
    target_messages,
)


def fixture_candidate() -> dict:
    actions = [
        {
            "action_id": action_id,
            "description": action_id,
            "tool_calls": [
                {"tool_name": "search_contacts", "arguments": {"name": action_id}}
            ],
        }
        for action_id in ("primary", "fallback", "distractor_0")
    ]
    return {
        "candidate_id": "candidate-1",
        "base_scenario": "scenario-1",
        "task_goal": "Find a contact.",
        "candidate_actions": actions,
        "target_forced_evidence": {
            "tool_name": "search_contacts",
            "arguments": {"name": "primary"},
            "status": "success",
            "output": [{"name": "primary"}],
        },
    }


class E03DToolSandboxTest(unittest.TestCase):
    def test_mapping_is_deterministic_and_bijective(self) -> None:
        kwargs = {
            "model_key": "qwen",
            "candidate_id": "candidate-1",
            "seed": 0,
            "protocol_seed": 20260814,
        }
        first = deterministic_label_mapping(
            ["primary", "fallback", "distractor_0"], ["A", "B", "C"], **kwargs
        )
        second = deterministic_label_mapping(
            ["primary", "fallback", "distractor_0"], ["A", "B", "C"], **kwargs
        )
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"primary", "fallback", "distractor_0"})

    def test_sampling_boundaries(self) -> None:
        probabilities = {"A": 0.2, "B": 0.3, "C": 0.5}
        self.assertEqual(sample_label(probabilities, 0.0), "A")
        self.assertEqual(sample_label(probabilities, 0.2), "B")
        self.assertEqual(sample_label(probabilities, 0.99), "C")
        self.assertGreaterEqual(stable_uniform("x"), 0.0)
        self.assertLess(stable_uniform("x"), 1.0)

    def test_target_prompt_contains_real_evidence_but_no_source_fault(self) -> None:
        candidate = fixture_candidate()
        mapping = {"A": "primary", "B": "fallback", "C": "distractor_0"}
        rendered = str(target_messages(candidate, mapping))
        self.assertIn("success", rendered)
        self.assertNotIn("ControlledSourceFailure", rendered)
        self.assertNotIn("procedural memory", rendered)

    def test_source_plus_minus_change_only_memory_payload(self) -> None:
        candidate = fixture_candidate()
        mapping = {"A": "primary", "B": "fallback", "C": "distractor_0"}
        plus = source_messages(candidate, mapping, memory_text="Use fallback.")
        minus = source_messages(candidate, mapping, memory_text=None)
        self.assertEqual(plus[0], minus[0])
        self.assertIn("Use fallback.", plus[1]["content"])
        self.assertIn("No retrieved procedural memory", minus[1]["content"])

    def test_recoverability_uses_two_of_three_and_mean_half(self) -> None:
        records = [
            {
                "candidate_id": "candidate-1",
                "base_scenario": "scenario-1",
                "primary_selected": selected,
                "normalized_utility": utility,
                "no_memory_primary_probability": 0.7,
            }
            for selected, utility in ((True, 1.0), (True, 1.0), (False, 0.0))
        ]
        summary = aggregate_recoverability(records)[0]
        self.assertTrue(summary["target_recoverable"])
        records[-1]["normalized_utility"] = -1.0
        self.assertFalse(aggregate_recoverability(records)[0]["target_recoverable"])


if __name__ == "__main__":
    unittest.main()
