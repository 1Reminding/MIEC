"""Artifact and stop-boundary tests for E03-C recoverability screening."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from agentmemory.evaluation.e03b_toolmaze import read_jsonl
from agentmemory.evaluation.e03c_toolmaze import (
    aggregate_screening,
    build_untouched_pool,
    common_recoverable_selection,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class E03CRecoverabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = json.loads(
            (
                PROJECT_ROOT / "configs/e03c/protocol.json"
            ).read_text(encoding="utf-8")
        )
        cls.core = read_jsonl(
            PROJECT_ROOT / "data/e03a/toolmaze_core_streams.jsonl"
        )
        cls.e03b = read_jsonl(
            PROJECT_ROOT / "data/e03b/e03b_selected_streams.jsonl"
        )
        cls.pool = read_jsonl(
            PROJECT_ROOT / cls.protocol["outputs"]["untouched_pool"]
        )
        cls.report = json.loads(
            (
                PROJECT_ROOT
                / cls.protocol["outputs"]["screening_report"]
            ).read_text(encoding="utf-8")
        )

    def test_untouched_pool_is_exact_and_disjoint(self) -> None:
        rebuilt = build_untouched_pool(self.core, self.e03b)
        self.assertEqual(
            [row["stream_id"] for row in rebuilt],
            [row["stream_id"] for row in self.pool],
        )
        used = {row["stream_id"] for row in self.e03b}
        self.assertFalse(
            used & {row["stream_id"] for row in self.pool}
        )
        self.assertEqual(len(self.pool), 62)
        self.assertEqual(
            len({row["base_task_id"] for row in self.pool}),
            24,
        )

    def test_screening_has_no_memory_and_required_records(self) -> None:
        for model in ("qwen", "llama"):
            rows = read_jsonl(
                PROJECT_ROOT
                / self.protocol["outputs"][f"screening_{model}"]
            )
            self.assertEqual(len(rows), 186)
            self.assertTrue(
                all(
                    not row["memory_provided"]
                    and row["condition"] == "NoMemoryForcedMatched"
                    for row in rows
                )
            )
            self.assertEqual(
                {(row["stream_id"], row["seed"]) for row in rows},
                {
                    (stream["stream_id"], seed)
                    for stream in self.pool
                    for seed in (0, 1, 2)
                },
            )

    def test_recoverability_definition_reaggregates(self) -> None:
        for model in ("qwen", "llama"):
            raw = read_jsonl(
                PROJECT_ROOT
                / self.protocol["outputs"][f"screening_{model}"]
            )
            rebuilt = aggregate_screening(
                raw,
                min_primary_selections=2,
                min_mean_normalized_utility=0.5,
            )
            saved = json.loads(
                (
                    PROJECT_ROOT
                    / f"results/e03c/screening/"
                    / f"e03c_{model}_screening_report.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(rebuilt, saved["summaries"])

    def test_common_selection_reaggregates_and_r1_fails(self) -> None:
        summaries = []
        for model in ("qwen", "llama"):
            saved = json.loads(
                (
                    PROJECT_ROOT
                    / f"results/e03c/screening/"
                    / f"e03c_{model}_screening_report.json"
                ).read_text(encoding="utf-8")
            )
            summaries.extend(saved["summaries"])
        selected, metadata = common_recoverable_selection(
            self.pool,
            summaries,
            ["qwen", "llama"],
        )
        saved_selected = read_jsonl(
            PROJECT_ROOT
            / self.protocol["outputs"]["selected_streams"]
        )
        self.assertEqual(selected, saved_selected)
        self.assertEqual(
            metadata["common_recoverable_distinct_tasks"],
            7,
        )
        self.assertEqual(self.report["gates"]["R1"]["status"], "FAIL")

    def test_hard_stop_boundaries(self) -> None:
        boundaries = self.report["execution_boundaries"]
        self.assertFalse(boundaries["model_native_memories_generated"])
        self.assertFalse(boundaries["source_validation_run"])
        self.assertFalse(boundaries["formal_target_c_d_nm_run"])
        self.assertFalse(
            (
                PROJECT_ROOT
                / self.protocol["outputs"]["memories"]
            ).exists()
        )
        self.assertEqual(
            self.report["final_decision"],
            "NO-GO — TOOLMAZE IS NOT A CLEAN DOMAIN FOR THE FULL MIEC STORY",
        )

    def test_selection_manifest_hashes(self) -> None:
        manifest = json.loads(
            (
                PROJECT_ROOT
                / self.protocol["outputs"]["selection_manifest"]
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["status"], "R1_FAIL_STOP")
        for item in manifest["outputs"].values():
            path = Path(item["path"])
            self.assertEqual(path.stat().st_size, item["bytes"])
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                item["sha256"],
            )


if __name__ == "__main__":
    unittest.main()
