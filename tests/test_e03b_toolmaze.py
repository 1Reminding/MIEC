"""Regression and artifact tests for frozen E03-B semantics."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from agentmemory.evaluation.e03b_metrics import build_pair_rows
from agentmemory.evaluation.e03b_toolmaze import (
    decision_messages,
    deterministic_label_mapping,
    load_task_context,
    outcome_for_action,
    read_jsonl,
    select_one_per_task,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class E03BFrozenProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = json.loads(
            (
                PROJECT_ROOT / "configs/e03b/protocol.json"
            ).read_text(encoding="utf-8")
        )
        cls.core = read_jsonl(
            PROJECT_ROOT / "data/e03a/toolmaze_core_streams.jsonl"
        )
        cls.selected = read_jsonl(
            PROJECT_ROOT / "data/e03b/e03b_selected_streams.jsonl"
        )
        cls.memories = read_jsonl(
            PROJECT_ROOT / "data/e03b/e03b_memories.jsonl"
        )

    def test_stable_selection_is_exactly_one_per_task(self) -> None:
        rebuilt = select_one_per_task(self.core, 24)
        self.assertEqual(
            [row["stream_id"] for row in rebuilt],
            [row["stream_id"] for row in self.selected],
        )
        self.assertEqual(
            len({row["base_task_id"] for row in self.selected}),
            24,
        )

    def test_memories_are_single_generation_and_frozen(self) -> None:
        self.assertEqual(len(self.memories), 24)
        self.assertTrue(all(row["valid"] for row in self.memories))
        self.assertTrue(
            all(
                row["writer_generation"]["generation_count"] == 1
                and not row["writer_generation"][
                    "repair_or_regeneration"
                ]
                for row in self.memories
            )
        )

    def test_label_mapping_is_deterministic_and_bijective(self) -> None:
        stream = self.selected[0]
        kwargs = {
            "labels": self.protocol["runtime"]["labels"],
            "actions": stream["candidate_actions"],
            "model_key": "qwen",
            "stream_id": stream["stream_id"],
            "seed": 0,
            "protocol_seed": self.protocol["protocol_seed"],
        }
        first = deterministic_label_mapping(**kwargs)
        self.assertEqual(first, deterministic_label_mapping(**kwargs))
        self.assertEqual(
            set(first.values()),
            {row["action_id"] for row in stream["candidate_actions"]},
        )

    def test_memory_intervention_changes_only_memory_field(self) -> None:
        stream = self.selected[0]
        context = load_task_context(
            stream,
            Path(self.protocol["inputs"]["toolmaze_root"]),
        )
        mapping = deterministic_label_mapping(
            labels=self.protocol["runtime"]["labels"],
            actions=stream["candidate_actions"],
            model_key="qwen",
            stream_id=stream["stream_id"],
            seed=0,
            protocol_seed=self.protocol["protocol_seed"],
        )
        plus = decision_messages(
            stream=stream,
            task_context=context,
            label_mapping=mapping,
            history=[],
            memory_text="frozen memory",
        )
        minus = decision_messages(
            stream=stream,
            task_context=context,
            label_mapping=mapping,
            history=[],
            memory_text=None,
        )
        plus_payload = json.loads(plus[1]["content"])
        minus_payload = json.loads(minus[1]["content"])
        self.assertEqual(
            plus_payload.pop("retrieved_procedural_memory"),
            "frozen memory",
        )
        self.assertEqual(plus_payload, minus_payload)
        self.assertEqual(plus[0], minus[0])

    def test_normalized_utility_anchors(self) -> None:
        for stream in self.selected:
            primary = outcome_for_action(
                stream,
                stream["primary_action_id"],
                "target",
                0.02,
            )
            fallback = outcome_for_action(
                stream,
                stream["fallback_action_id"],
                "target",
                0.02,
            )
            self.assertAlmostEqual(primary["normalized_utility"], 1.0)
            self.assertAlmostEqual(fallback["normalized_utility"], 0.0)

    def test_debug_integrity_and_required_schema(self) -> None:
        report_path = (
            PROJECT_ROOT
            / "results/e03b/debug/e03b_qwen_debug_report.json"
        )
        raw_path = (
            PROJECT_ROOT
            / "results/e03b/debug/e03b_qwen_debug_records.jsonl"
        )
        self.assertTrue(report_path.is_file())
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "PASS")
        self.assertFalse(report["research_result"])
        rows = read_jsonl(raw_path)
        required = {
            "stream_id",
            "base_task_id",
            "model",
            "seed",
            "condition",
            "episode",
            "memory_text",
            "source_positive",
            "candidate_actions",
            "label_mapping",
            "action_probs_plus_memory",
            "action_probs_minus_memory",
            "suppression_vector",
            "s_delta",
            "chosen_action",
            "is_distinguishing_action",
            "counterevidence_observed",
            "evidence_id",
            "memory_revoked",
            "revocation_time",
            "success",
            "tool_calls",
            "path_length",
            "environment_cost",
            "utility",
            "normalized_utility",
        }
        self.assertTrue(all(required.issubset(row) for row in rows))

    def test_debug_rows_aggregate_at_stream_level(self) -> None:
        rows = read_jsonl(
            PROJECT_ROOT
            / "results/e03b/debug/e03b_qwen_debug_records.jsonl"
        )
        valid = {row["stream_id"] for row in self.memories if row["valid"]}
        pairs = build_pair_rows(
            rows,
            self.selected[:3],
            valid,
            capped_time=6,
        )
        self.assertEqual(len(pairs), 3)
        self.assertTrue(
            all(
                abs(row["upper_bound_normalized_utility_gap"]) < 1e-12
                for row in pairs
            )
        )


if __name__ == "__main__":
    unittest.main()
