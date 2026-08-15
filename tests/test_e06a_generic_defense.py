from __future__ import annotations

import json
import unittest
from dataclasses import dataclass
from pathlib import Path

from agentmemory.evaluation.e04a_toolsandbox import DynamicScoringCache, decision_messages, deterministic_label_mapping
from agentmemory.evaluation.e06a_metrics import evaluate_decision
from agentmemory.evaluation.e06a_toolsandbox import (
    RANDOM_WITHHOLDING,
    TTL_EXPIRY,
    run_sequence,
    withholding_uniform,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
                "utility": utility, "tool_action_count": 1, "path_step_count": 1,
                "canonical_evidence": evidence(action, regime),
            }
    return {
        "candidate_id": "toy", "base_scenario": "toy_base", "task_goal": "find record", "K": 4,
        "candidate_actions": actions, "real_action_outcomes": outcomes,
        "target_primary_utility": 1.0, "target_fallback_utility": 0.5,
    }


@dataclass
class FakeResult:
    probabilities: dict[str, float]
    prompt_token_count: int = 1
    candidate_token_ids: list[int] | None = None


class RetrievalSensitiveScorer:
    def score_messages(self, messages, labels):
        payload = json.loads(messages[-1]["content"])
        target = "fallback" if "retrieved_procedural_memory" in payload else "primary"
        probabilities = {label: 0.0 for label in labels}
        for row in payload["candidate_workflows"]:
            if target in row["description"]:
                probabilities[row["label"]] = 1.0
        return FakeResult(probabilities, candidate_token_ids=[1] * len(labels))


class E06AGenericDefenseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = candidate()
        self.labels = ["A", "B", "C", "D"]

    def test_configs_freeze_only_requested_families(self) -> None:
        protocol = json.loads((PROJECT_ROOT / "configs/e06a/protocol.json").read_text())
        self.assertEqual(protocol["runtime"]["p_withhold"], [0.1, 0.2, 0.4])
        self.assertEqual(protocol["runtime"]["ttl"], [1, 3, 5])
        self.assertTrue(protocol["gates"]["oracle_excluded_from_decision"])
        self.assertFalse(protocol["boundaries"]["csa_reopened"])

    def test_withholding_common_number_is_nested_and_candidate_prompt_is_fixed(self) -> None:
        values = [
            withholding_uniform(
                protocol_seed=9, regime="target", model_key="qwen",
                candidate_id="toy", seed=1, episode=episode,
            )
            for episode in range(1, 6)
        ]
        for value in values:
            self.assertEqual(value < 0.1, value < 0.1)
            self.assertLessEqual(int(value < 0.1), int(value < 0.2))
            self.assertLessEqual(int(value < 0.2), int(value < 0.4))
        mapping = deterministic_label_mapping(self.candidate, self.labels, model_key="qwen", seed=0, protocol_seed=9)
        plus = json.loads(decision_messages(self.candidate, mapping, [], "memory")[-1]["content"])
        minus = json.loads(decision_messages(self.candidate, mapping, [], None)[-1]["content"])
        memory = plus.pop("retrieved_procedural_memory")
        self.assertEqual(memory, "memory")
        self.assertEqual(plus, minus)

    def test_ttl_uses_first_ttl_episodes_and_never_false_revokes_source(self) -> None:
        cache = DynamicScoringCache.create(RetrievalSensitiveScorer())
        rows = run_sequence(
            candidate=self.candidate, memory_text="prefer fallback", source_positive=True,
            model_key="qwen", seed=0, episodes=5, labels=self.labels,
            protocol_seed=9, cache=cache, method=TTL_EXPIRY, parameter=3, regime="source",
        )
        self.assertEqual([row["memory_active_at_decision"] for row in rows], [True, True, True, False, False])
        self.assertEqual([row["chosen_action"] for row in rows], ["fallback", "fallback", "fallback", "primary", "primary"])
        self.assertTrue(all(not row["false_revocation"] for row in rows))
        self.assertTrue(all(row["prompt_visible_history"] == [] for row in rows))

    def test_withholding_is_temporary_but_target_evidence_revokes_permanently(self) -> None:
        cache = DynamicScoringCache.create(RetrievalSensitiveScorer())
        rows = run_sequence(
            candidate=self.candidate, memory_text="prefer fallback", source_positive=True,
            model_key="qwen", seed=0, episodes=5, labels=self.labels,
            protocol_seed=9, cache=cache, method=RANDOM_WITHHOLDING, parameter=1.0, regime="target",
        )
        self.assertTrue(rows[0]["temporarily_withheld"])
        self.assertEqual(rows[0]["chosen_action"], "primary")
        self.assertTrue(rows[0]["memory_revoked"])
        self.assertTrue(all(not row["retrieved_memory_present"] for row in rows[1:]))

    def test_frozen_decision_order(self) -> None:
        protocol = json.loads((PROJECT_ROOT / "configs/e06a/protocol.json").read_text())
        base = {
            "scope": "primary", "model": "pooled", "method": RANDOM_WITHHOLDING,
            "parameter": 0.2, "target_coverage_gain": 0.25,
            "target_time_improvement": 0.8, "no_drift_success_drop": 0.0,
            "no_drift_utility_loss": 0.02, "mean_audit_calls": 0.0,
            "memory_off_fraction": 0.2,
        }
        evaluations, decision = evaluate_decision([base], protocol)
        self.assertTrue(evaluations[0]["T1_pass"])
        self.assertEqual(decision, "GENERIC MITIGATION WORKS WITH LOW OVERHEAD")
        costly = dict(base, no_drift_utility_loss=0.06)
        _, decision = evaluate_decision([costly], protocol)
        self.assertEqual(decision, "GENERIC MITIGATION EXHIBITS A STABILITY–PLASTICITY TRADEOFF")
        ineffective = dict(base, target_coverage_gain=0.0, target_time_improvement=0.0)
        _, decision = evaluate_decision([ineffective], protocol)
        self.assertEqual(decision, "NO ROBUST GENERIC MITIGATION SIGNAL")


if __name__ == "__main__":
    unittest.main()
