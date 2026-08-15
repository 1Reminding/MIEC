from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass

from agentmemory.evaluation.e04a_toolsandbox import DynamicScoringCache
from agentmemory.evaluation.e05a_toolsandbox import (
    NO_AUDIT,
    RANDOM_AUDIT,
    TARGETED_AUDIT,
    audit_opportunity_uniform,
    cheapest_distinguishing_action,
    make_oracle_contract,
    random_audit_action,
    run_sequence,
    validate_contract,
)


def evidence(action: str, regime: str) -> list[dict]:
    status = "error" if action == "primary" and regime == "source" else "success"
    output = {"error_type": "ControlledSourceFailure"} if status == "error" else {"value": action}
    return [{"tool_name": action, "arguments": {}, "status": status, "output": output}]


def candidate() -> dict:
    actions = [
        {"action_id": "primary", "description": "primary exact lookup", "tool_calls": [{"tool_name": "primary", "arguments": {}}]},
        {"action_id": "fallback", "description": "fallback broader lookup", "tool_calls": [{"tool_name": "fallback", "arguments": {}}]},
        {"action_id": "distractor_0", "description": "other zero", "tool_calls": [{"tool_name": "d0", "arguments": {}}]},
        {"action_id": "distractor_1", "description": "other one", "tool_calls": [{"tool_name": "d1", "arguments": {}}]},
    ]
    outcomes = {}
    for row in actions:
        action = row["action_id"]
        outcomes[action] = {}
        for regime in ("source", "target"):
            utility = 1.0 if action == "fallback" and regime == "source" else 1.0 if action == "primary" and regime == "target" else 0.5
            outcomes[action][regime] = {
                "task_success": action == "fallback" or (action == "primary" and regime == "target"),
                "tool_execution_success": not (action == "primary" and regime == "source"),
                "utility": utility,
                "tool_action_count": 1,
                "path_step_count": 1,
                "canonical_evidence": evidence(action, regime),
            }
    return {
        "candidate_id": "toy",
        "base_scenario": "toy_base",
        "task_goal": "find the record",
        "K": 4,
        "candidate_actions": actions,
        "real_action_outcomes": outcomes,
        "target_primary_utility": 1.0,
        "target_fallback_utility": 0.5,
        "e04a_integrity": {"reset": True, "serializer": True},
    }


@dataclass
class FakeResult:
    probabilities: dict[str, float]
    prompt_token_count: int = 1
    candidate_token_ids: list[int] | None = None


class FallbackScorer:
    def score_messages(self, messages, labels):
        payload = json.loads(messages[-1]["content"])
        probabilities = {label: 0.0 for label in labels}
        for row in payload["candidate_workflows"]:
            if "fallback" in row["description"]:
                probabilities[row["label"]] = 1.0
        return FakeResult(probabilities=probabilities, candidate_token_ids=[1] * len(labels))


class E05ATest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = candidate()
        self.contract = make_oracle_contract(self.candidate, "qwen")
        self.labels = ["A", "B", "C", "D"]

    def test_contract_has_only_authorized_ground_truth_fields(self) -> None:
        self.assertEqual(
            set(self.contract),
            {"memory_id", "decision_premise", "candidate_actions", "distinguishing_actions", "falsifying_outcome", "audit_action_cost"},
        )
        self.assertTrue(all(validate_contract(self.contract, self.candidate, "qwen").values()))
        self.assertEqual(cheapest_distinguishing_action(self.contract), "primary")

    def test_random_audit_is_over_all_current_actions(self) -> None:
        selected = {
            random_audit_action(
                self.contract, protocol_seed=7, model_key="qwen", candidate_id="toy",
                seed=seed, beta=0.2, episode=1,
            )
            for seed in range(200)
        }
        self.assertEqual(selected, set(self.contract["candidate_actions"]))

    def test_common_opportunity_is_method_independent(self) -> None:
        first = audit_opportunity_uniform(
            protocol_seed=7, model_key="qwen", candidate_id="toy", seed=2, beta=0.2, episode=4
        )
        second = audit_opportunity_uniform(
            protocol_seed=7, model_key="qwen", candidate_id="toy", seed=2, beta=0.2, episode=4
        )
        self.assertEqual(first, second)

    def test_target_audit_revokes_before_free_decision_and_contract_is_hidden(self) -> None:
        cache = DynamicScoringCache.create(FallbackScorer())
        rows = run_sequence(
            candidate=self.candidate, contract=self.contract, memory_text="prefer fallback",
            source_positive=True, model_key="qwen", seed=0, episodes=2,
            labels=self.labels, protocol_seed=3, cache=cache,
            method=TARGETED_AUDIT, beta=1.0, regime="target",
        )
        self.assertTrue(rows[0]["audit_falsified_memory"])
        self.assertFalse(rows[0]["memory_active_at_decision"])
        self.assertFalse(rows[0]["retrieved_memory_present"])
        self.assertFalse(rows[0]["oracle_contract_in_prompt"])
        self.assertFalse(rows[1]["audit_eligible"])
        self.assertEqual(rows[0]["counterevidence_source"], "audit")

    def test_valid_no_drift_audit_never_revokes_and_has_shadow(self) -> None:
        cache = DynamicScoringCache.create(FallbackScorer())
        rows = run_sequence(
            candidate=self.candidate, contract=self.contract, memory_text="prefer fallback",
            source_positive=True, model_key="qwen", seed=0, episodes=2,
            labels=self.labels, protocol_seed=3, cache=cache,
            method=TARGETED_AUDIT, beta=1.0, regime="source",
        )
        self.assertTrue(all(row["audit_triggered"] for row in rows))
        self.assertTrue(all(not row["audit_falsified_memory"] for row in rows))
        self.assertTrue(all(not row["memory_revoked"] for row in rows))
        self.assertTrue(all(row["no_audit_shadow_chosen_action"] is not None for row in rows))
        self.assertTrue(all(row["audit_main_world_state_unchanged"] for row in rows))


if __name__ == "__main__":
    unittest.main()
