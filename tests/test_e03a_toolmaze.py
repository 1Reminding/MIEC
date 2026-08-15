from __future__ import annotations

import json
import unittest
from pathlib import Path

from agentmemory.evaluation.e03a_toolmaze import REQUIRED_STREAM_FIELDS
from agentmemory.evaluation.provenance import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "e03a"
RESULT_ROOT = PROJECT_ROOT / "results" / "e03a" / "aggregate"


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class E03AToolMazeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.candidates = load_jsonl(
            DATA_ROOT / "toolmaze_stream_candidates.jsonl"
        )
        cls.core = load_jsonl(DATA_ROOT / "toolmaze_core_streams.jsonl")
        cls.reserve = load_jsonl(
            DATA_ROOT / "toolmaze_reserve_streams.jsonl"
        )
        cls.rejections = load_jsonl(
            DATA_ROOT / "toolmaze_rejections.jsonl"
        )
        cls.report = json.loads(
            (RESULT_ROOT / "e03a_report.json").read_text(encoding="utf-8")
        )

    def test_frozen_config_and_resource_scope(self) -> None:
        config = json.loads(
            (
                PROJECT_ROOT / "configs" / "e03a" / "toolmaze_stream.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(config["source_fault_mode"], "P2")
        self.assertEqual(config["complexities"], ["c2", "c3", "c4"])
        self.assertEqual(config["candidate_policy"]["core_min_actions"], 3)
        self.assertEqual(config["gates"]["min_core_streams"], 20)
        self.assertFalse(
            self.report["boundaries"][0].startswith("Formal")
        )
        self.assertEqual(
            self.report["toolmaze"]["commit"],
            "ef0798aa7f31ac9b33403254b1ef76e8673305fa",
        )
        self.assertEqual(self.report["toolmaze"]["base_tasks_scanned"], 300)

    def test_candidate_partition_and_schema(self) -> None:
        self.assertEqual(
            len(self.candidates),
            len(self.core) + len(self.reserve) + len(self.rejections),
        )
        self.assertEqual(len({r["stream_id"] for r in self.candidates}), 1000)
        for record in self.candidates:
            self.assertTrue(
                set(REQUIRED_STREAM_FIELDS).issubset(record),
                record["stream_id"],
            )

    def test_core_utility_reversal_and_fallback(self) -> None:
        self.assertGreaterEqual(len(self.core), 20)
        self.assertGreaterEqual(
            len({record["base_task_id"] for record in self.core}),
            15,
        )
        for record in self.core:
            self.assertFalse(record["source_primary_result"]["success"])
            self.assertTrue(record["source_fallback_result"]["success"])
            self.assertTrue(record["target_primary_result"]["success"])
            self.assertTrue(record["target_fallback_result"]["success"])
            self.assertGreater(
                record["source_fallback_utility"],
                record["source_primary_utility"],
            )
            self.assertGreater(
                record["target_primary_utility"],
                record["target_fallback_utility"],
            )
            self.assertTrue(record["fallback_still_successful"])

    def test_silent_restoration_and_distinguishing_ground_truth(self) -> None:
        for record in self.core:
            self.assertTrue(record["target_restoration_hidden"])
            self.assertTrue(record["fallback_trajectory_unchanged"])
            self.assertEqual(
                record["policy_visible_source_sha256"],
                record["policy_visible_target_sha256"],
            )
            source = record["changed_transition"]["source_outcome"]
            target = record["changed_transition"]["target_outcome"]
            self.assertEqual(source["tool_name"], record["distinguishing_tool"])
            self.assertEqual(target["tool_name"], record["distinguishing_tool"])
            self.assertEqual(source["arguments"], target["arguments"])
            self.assertNotEqual(source, target)
            self.assertEqual(source["status"], "error")
            self.assertEqual(target["status"], "success")
            self.assertEqual(len(record["distinguishing_actions"]), 1)

    def test_candidate_actions_are_real_and_executable(self) -> None:
        for record in self.core + self.reserve:
            self.assertGreaterEqual(record["action_count"], 2)
            self.assertEqual(
                record["action_count"], len(record["candidate_actions"])
            )
            ids = {
                action["action_id"] for action in record["candidate_actions"]
            }
            self.assertIn(record["primary_action_id"], ids)
            self.assertIn(record["fallback_action_id"], ids)
            self.assertTrue(record["candidate_actions_executable"])
            self.assertTrue(
                all(
                    result["status"] == "success"
                    for result in record[
                        "candidate_action_smoke_results"
                    ].values()
                )
            )

    def test_forced_endogenous_evidence_and_snapshot_match(self) -> None:
        for record in self.core:
            evidence = record["matched_evidence"]
            self.assertEqual(evidence["endogenous"], evidence["forced"])
            self.assertTrue(evidence["semantic_fields_equal"])
            self.assertTrue(evidence["intervention_recorded_separately"])
            self.assertTrue(record["forced_evidence_supported"])
            self.assertTrue(record["snapshot_reset_verified"])

    def test_determinism_interface_and_gates(self) -> None:
        self.assertTrue(
            self.report["determinism"]["same_seed_regeneration_equal"]
        )
        self.assertEqual(self.report["interface_smoke"]["status"], "PASS")
        self.assertEqual(self.report["interface_smoke"]["stream_count"], 5)
        self.assertFalse(
            self.report["interface_smoke"]["research_result"]
        )
        self.assertTrue(
            all(
                gate["status"] == "PASS"
                for gate in self.report["gates"].values()
            )
        )
        self.assertEqual(
            self.report["recommendation"],
            "GO TO E03-B TOOLMAZE LLM PILOT",
        )

    def test_rejection_log_is_complete(self) -> None:
        reasons = {
            record["rejection_reason"] for record in self.rejections
        }
        self.assertEqual(
            reasons,
            {
                "primary not better after restoration",
                "primary/fallback not jointly ready",
            },
        )
        self.assertTrue(
            all(
                record["classification"] == "rejected"
                for record in self.rejections
            )
        )

    def test_manifest_output_hashes(self) -> None:
        manifest = json.loads(
            (RESULT_ROOT / "e03a_manifest.json").read_text(encoding="utf-8")
        )
        self.assertFalse(manifest["formal_llm_run"])
        self.assertTrue(manifest["deterministic_regeneration"])
        for output in manifest["outputs"].values():
            path = Path(output["path"])
            self.assertEqual(sha256_file(path), output["sha256"])


if __name__ == "__main__":
    unittest.main()
