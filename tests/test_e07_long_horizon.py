from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

from agentmemory.evaluation.e07_metrics import coverage, frozen_decision, rmst
from agentmemory.evaluation.e07_toolsandbox import (
    DynamicScoringCache,
    deterministic_label_mapping,
    integrity_report,
    read_jsonl,
    run_source_validation,
    run_target_sequences,
)


ROOT = Path(__file__).resolve().parents[1]


class EqualScorer:
    def score_messages(self, messages, labels):
        probability = 1.0 / len(labels)
        return SimpleNamespace(
            probabilities={label: probability for label in labels},
            sequence_log_likelihoods={label: math.log(probability) for label in labels},
            candidate_token_ids={label: [index] for index, label in enumerate(labels)},
            prompt_token_count=len(messages[-1]["content"]),
        )


class E07LongHorizonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = read_jsonl(ROOT / "data/e07/e07_scenarios.jsonl")
        cls.exclusions = json.loads(
            (ROOT / "data/e07/e07_prior_llm_use_exclusions.json").read_text()
        )
        cls.selection = json.loads(
            (ROOT / "results/e07/aggregate/e07_selection_manifest.json").read_text()
        )

    def test_holdout_is_frozen_and_prior_disjoint(self):
        self.assertEqual(
            self.selection["status"], "FROZEN_BEFORE_ANY_E07_LLM_CALL"
        )
        self.assertEqual(len(self.scenarios), 20)
        selected = {row["base_scenario_id"] for row in self.scenarios}
        excluded = set(self.exclusions["base_scenario_ids"])
        self.assertFalse(selected & excluded)
        self.assertTrue(self.selection["integrity"]["zero_prior_llm_overlap"])

    def test_structural_candidates_are_unfiltered_and_valid(self):
        self.assertTrue(all(row["K"] == 4 for row in self.scenarios))
        self.assertTrue(all(row["structurally_valid"] for row in self.scenarios))
        self.assertTrue(
            all(all(row["structural_checks"].values()) for row in self.scenarios)
        )
        scan = self.selection["scan"]
        self.assertFalse(scan["model_behavior_used"])
        self.assertFalse(scan["recoverability_filter_used"])
        self.assertFalse(scan["source_positive_filter_used"])
        self.assertFalse(scan["suppression_or_outcome_filter_used"])

    def test_mapping_is_deterministic_and_bijective(self):
        candidate = self.scenarios[0]
        first = deterministic_label_mapping(
            candidate,
            ["A", "B", "C", "D"],
            model_key="qwen",
            seed=0,
            protocol_seed=20260815,
        )
        second = deterministic_label_mapping(
            candidate,
            ["A", "B", "C", "D"],
            model_key="qwen",
            seed=0,
            protocol_seed=20260815,
        )
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"primary", "fallback", "distractor_0", "distractor_1"})

    def test_rmst_and_coverage_are_right_censored_at_20(self):
        times = [1, 5, 20, None]
        self.assertEqual(coverage(times, 1), 0.25)
        self.assertEqual(coverage(times, 20), 0.75)
        self.assertEqual(rmst(times, 20), 11.5)

    def test_frozen_decision_order(self):
        self.assertTrue(
            frozen_decision(
                h1=True,
                h2=True,
                h3=True,
                coverage_gap_at_1=0.1,
                coverage_gap_at_5=0.1,
            ).startswith("STRONG CONFIRMATION")
        )
        self.assertTrue(
            frozen_decision(
                h1=True,
                h2=False,
                h3=True,
                coverage_gap_at_1=0.1,
                coverage_gap_at_5=0.1,
            ).startswith("CONDITIONAL CONFIRMATION")
        )
        self.assertTrue(
            frozen_decision(
                h1=True,
                h2=False,
                h3=True,
                coverage_gap_at_1=0.0,
                coverage_gap_at_5=0.1,
            ).startswith("NO-GO")
        )

    def test_synthetic_rollout_preserves_matched_upper_bound(self):
        candidate = self.scenarios[0]
        cache = DynamicScoringCache.create(EqualScorer())
        source = run_source_validation(
            candidate=candidate,
            memory_text="The direct workflow failed; use the observed fallback.",
            model_key="qwen",
            seeds=[0],
            episodes=2,
            labels=["A", "B", "C", "D"],
            protocol_seed=20260815,
            cache=cache,
        )
        target = run_target_sequences(
            candidate=candidate,
            memory_text="The direct workflow failed; use the observed fallback.",
            source_positive=source[0]["source_positive"],
            model_key="qwen",
            seeds=[0],
            natural_episodes=3,
            forced_episodes=2,
            labels=["A", "B", "C", "D"],
            protocol_seed=20260815,
            cache=cache,
        )
        integrity = integrity_report(source + target, [candidate])
        self.assertEqual(integrity["status"], "PASS")
        self.assertTrue(integrity["D_NMF_exact_match"])
        self.assertTrue(integrity["C_same_history_footprint_complete"])

    def test_revocation_is_post_outcome_not_pre_decision(self):
        candidate = self.scenarios[0]
        cache = DynamicScoringCache.create(EqualScorer())
        target = run_target_sequences(
            candidate=candidate,
            memory_text="The direct workflow failed; use the observed fallback.",
            source_positive=True,
            model_key="qwen",
            seeds=[0],
            natural_episodes=20,
            forced_episodes=1,
            labels=["A", "B", "C", "D"],
            protocol_seed=20260815,
            cache=cache,
        )
        c_rows = [row for row in target if row["condition"] == "C"]
        observed = [row for row in c_rows if row["revocation_time"] is not None]
        if observed:
            revocation_time = observed[0]["revocation_time"]
            decision_row = next(row for row in c_rows if row["episode"] == revocation_time)
            self.assertTrue(decision_row["retrieved_memory_present"])
            self.assertTrue(
                all(
                    not row["retrieved_memory_present"]
                    for row in c_rows
                    if row["episode"] > revocation_time
                )
            )


if __name__ == "__main__":
    unittest.main()
