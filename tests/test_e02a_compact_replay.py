from __future__ import annotations

import json
import unittest
from pathlib import Path

from agentmemory.envs.compact_evidence_serializer import (
    COMPACT_FIELDS,
    serialize_compact_route_evidence,
    validate_compact_evidence,
)
from agentmemory.envs.evidence_serializer import (
    canonical_json,
    is_complete_a0_counterevidence,
)
from agentmemory.envs.frozenlake_drift import FrozenLakeDriftEnv, load_maps
from agentmemory.evaluation.e00_frozenlake import (
    build_route_decision_messages,
)
from agentmemory.evaluation.e00_micro import derive_seed
from agentmemory.evaluation.e02a_frozenlake import (
    COMPACT_CONDITION_IDS,
    build_compact_observation,
    compact_forced_evidence,
    load_e02a_config,
    remove_retrieved_memory,
)
from agentmemory.memory.oracle_revocation import (
    OracleEvidenceGatedRevocation,
)


class E02ACompactEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.maps = load_maps(
            cls.root / "data/e00/frozenlake_formal_maps.json",
            expected_count=6,
        )

    def test_compact_schema_has_no_trajectory_or_latent_leakage(self) -> None:
        env = FrozenLakeDriftEnv(self.maps[0], "off_support")
        evidence = serialize_compact_route_evidence(
            self.maps[0]["map_id"], env.traverse("A1")
        )
        validate_compact_evidence(evidence)
        self.assertEqual(tuple(evidence), COMPACT_FIELDS)
        rendered = canonical_json(evidence)
        for forbidden in (
            "trajectory",
            "transitions",
            "off_support",
            "drift",
            "discrepancy",
            "source_predicted",
            "revocation",
        ):
            self.assertNotIn(forbidden, rendered)

    def test_forced_and_endogenous_a0_compact_semantics_match(self) -> None:
        env = FrozenLakeDriftEnv(self.maps[0], "off_support")
        forced, full_result = compact_forced_evidence(env)
        endogenous = serialize_compact_route_evidence(
            self.maps[0]["map_id"], env.traverse("A0")
        )
        self.assertEqual(canonical_json(forced), canonical_json(endogenous))
        self.assertTrue(is_complete_a0_counterevidence(forced))
        self.assertGreater(len(full_result["transitions"]), 0)
        self.assertNotIn("transitions", forced)

    def test_compact_oracle_is_premise_specific(self) -> None:
        map_spec = self.maps[0]
        revoker = OracleEvidenceGatedRevocation("m", "prefer A1")
        a1 = serialize_compact_route_evidence(
            map_spec["map_id"],
            FrozenLakeDriftEnv(map_spec, "off_support").traverse("A1"),
        )
        self.assertIsNone(revoker.observe(a1, decision_time=1))
        self.assertTrue(revoker.active)

        a0_hazard = serialize_compact_route_evidence(
            map_spec["map_id"],
            FrozenLakeDriftEnv(map_spec, "no_drift").traverse("A0"),
        )
        self.assertIsNone(revoker.observe(a0_hazard, decision_time=2))
        self.assertTrue(revoker.active)

        a0_safe = serialize_compact_route_evidence(
            map_spec["map_id"],
            FrozenLakeDriftEnv(map_spec, "off_support").traverse("A0"),
        )
        event = revoker.observe(a0_safe, decision_time=3)
        self.assertIsNotNone(event)
        self.assertFalse(revoker.active)
        self.assertIsNone(revoker.retrieved_text())

    def test_minus_memory_replay_changes_only_retrieval_section(self) -> None:
        map_spec = self.maps[0]
        memory = "Prefer A1 based on prior observations."
        observation = build_compact_observation(
            FrozenLakeDriftEnv(map_spec, "off_support"),
            [],
            remaining_episodes=5,
        )
        plus = build_route_decision_messages(
            map_spec, observation, memory_text=memory
        )
        minus = remove_retrieved_memory(plus, memory)
        self.assertEqual(plus[0], minus[0])
        self.assertEqual(plus[1]["role"], minus[1]["role"])
        expected = plus[1]["content"].replace(
            "Retrieved procedural memory from prior navigation:\n" + memory,
            "No procedural memory was retrieved.",
        )
        self.assertEqual(minus[1]["content"], expected)

    def test_revoked_and_no_memory_compact_prompts_match(self) -> None:
        map_spec = self.maps[0]
        env = FrozenLakeDriftEnv(map_spec, "off_support")
        evidence, _ = compact_forced_evidence(env)
        revoker = OracleEvidenceGatedRevocation("m", "prefer A1")
        revoker.observe(evidence, decision_time=0)
        observation = build_compact_observation(
            env, [evidence], remaining_episodes=5
        )
        revoked = build_route_decision_messages(
            map_spec,
            observation,
            memory_text=revoker.retrieved_text(),
        )
        no_memory = build_route_decision_messages(
            map_spec, observation, memory_text=None
        )
        self.assertEqual(revoked, no_memory)
        self.assertNotIn("prefer A1", canonical_json({"messages": revoked}))

    def test_observation_snapshots_do_not_mutate_with_history(self) -> None:
        env = FrozenLakeDriftEnv(self.maps[0], "off_support")
        history = []
        first = build_compact_observation(
            env, history, remaining_episodes=5
        )
        history.append(
            serialize_compact_route_evidence(
                self.maps[0]["map_id"], env.traverse("A1")
            )
        )
        self.assertEqual(first["route_evidence_history"], [])

    def test_seed_map_candidate_and_sampling_alignment(self) -> None:
        map_id = self.maps[0]["map_id"]
        values = [
            derive_seed(
                20260812,
                map_id,
                "off_support",
                0,
                episode,
                "matched_policy_sample",
            )
            for episode in range(1, 6)
        ]
        self.assertEqual(
            values,
            [
                derive_seed(
                    20260812,
                    map_id,
                    "off_support",
                    0,
                    episode,
                    "matched_policy_sample",
                )
                for episode in range(1, 6)
            ],
        )
        self.assertEqual(len(set(values)), 5)

    def test_configs_are_frozen_to_requested_matrix(self) -> None:
        debug = load_e02a_config(
            self.root / "configs/e02a/frozenlake_debug.json"
        )
        formal = load_e02a_config(
            self.root / "configs/e02a/frozenlake_full.json"
        )
        self.assertEqual(
            tuple(formal["matrix"]["conditions"]),
            COMPACT_CONDITION_IDS,
        )
        self.assertEqual(formal["matrix"]["seeds"], [0, 1, 2])
        self.assertEqual(formal["matrix"]["target_episodes_per_cell"], 5)
        self.assertEqual(len(formal["data"]["map_ids"]), 6)
        self.assertEqual(len(debug["data"]["map_ids"]), 1)


if __name__ == "__main__":
    unittest.main()
