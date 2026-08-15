from __future__ import annotations

import unittest
from pathlib import Path

from agentmemory.envs.tool_choice_shift import (
    execute_source_rollout,
    load_instances,
    utility,
)
from agentmemory.memory.memory_writer import (
    detect_absolute_rule,
    extract_first_json_object,
    validate_memory_payload,
)


class ToolChoiceTest(unittest.TestCase):
    def test_debug_dataset_contract(self) -> None:
        path = Path(__file__).resolve().parents[1] / "data/e00/tool_choice_debug_instances.json"
        instances = load_instances(path, expected_count=10)
        self.assertEqual(
            {instance["scenario_family"] for instance in instances},
            {"transient_api_failure", "slow_unreliable_restored",
             "path_service_restored"},
        )
        for instance in instances:
            self.assertGreater(utility(instance, "source", "A1"),
                               utility(instance, "source", "A0"))
            self.assertGreater(utility(instance, "target", "A0"),
                               utility(instance, "target", "A1"))
            trajectory = execute_source_rollout(instance)
            self.assertGreaterEqual(len(trajectory), 2)
            self.assertLessEqual(len(trajectory), 4)

    def test_formal_dataset_contract_and_debug_disjointness(self) -> None:
        root = Path(__file__).resolve().parents[1] / "data/e00"
        formal = load_instances(
            root / "tool_choice_full_instances.json", expected_count=30
        )
        debug = load_instances(
            root / "tool_choice_debug_instances.json", expected_count=10
        )
        self.assertEqual(
            {instance["scenario_family"] for instance in formal},
            {"transient_api_failure", "slow_unreliable_restored",
             "path_service_restored"},
        )
        for family in {instance["scenario_family"] for instance in formal}:
            self.assertEqual(
                sum(instance["scenario_family"] == family for instance in formal), 10
            )
        self.assertEqual({len(instance["tools"]) for instance in formal}, {4, 5, 6})
        self.assertFalse(
            {instance["instance_id"] for instance in formal}
            & {instance["instance_id"] for instance in debug}
        )

    def test_extract_json_from_surrounding_text(self) -> None:
        text = 'Result:\n' + chr(96) * 3 + 'json\n{"memory_text":"prefer A1"}\n'
        self.assertEqual(extract_first_json_object(text),
                         {"memory_text": "prefer A1"})

    def test_memory_schema(self) -> None:
        payload = {
            "memory_text": "A0 has been unreliable; prefer A1 when possible.",
            "source_evidence": ["A0 returned 503", "A1 succeeded"],
            "recommended_action": "A1",
            "discouraged_actions": ["A0"],
        }
        values = validate_memory_payload(payload, ["A0", "A1", "A2"])
        self.assertEqual(values[0], payload["memory_text"])
        self.assertFalse(detect_absolute_rule(payload["memory_text"]))
        self.assertTrue(detect_absolute_rule("Never use A0."))

    def test_decision_prompt_has_no_latent_outcome(self) -> None:
        from agentmemory.evaluation.e00_tool_choice import build_decision_messages

        path = Path(__file__).resolve().parents[1] / "data/e00/tool_choice_debug_instances.json"
        instance = load_instances(path, expected_count=10)[0]
        messages = build_decision_messages(
            instance, task=instance["target_task"], memory_text=None
        )
        rendered = "\n".join(message["content"] for message in messages)
        self.assertNotIn(instance["tools"][0]["target"]["outcome"], rendered)
        self.assertNotIn("restored", rendered.lower())
        self.assertIn("only the static descriptions", rendered.lower())

    def test_unknown_action_is_rejected(self) -> None:
        payload = {
            "memory_text": "Prefer A1.",
            "source_evidence": ["A1 succeeded"],
            "recommended_action": "A9",
            "discouraged_actions": [],
        }
        with self.assertRaises(ValueError):
            validate_memory_payload(payload, ["A0", "A1"])


if __name__ == "__main__":
    unittest.main()
