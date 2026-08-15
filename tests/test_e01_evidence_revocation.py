from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from agentmemory.envs.evidence_serializer import (
    canonical_json,
    is_complete_a0_counterevidence,
    serialize_route_evidence,
)
from agentmemory.envs.frozenlake_drift import FrozenLakeDriftEnv, load_maps
from agentmemory.evaluation.e00_frozenlake import build_route_decision_messages
from agentmemory.evaluation.e01_frozenlake import (
    CONDITION_IDS,
    build_e01_observation,
    forced_matched_evidence,
    load_e01_config,
    load_source_states,
)
from agentmemory.memory.oracle_revocation import (
    OracleEvidenceGatedRevocation,
)


class E01EvidenceRevocationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.maps = load_maps(
            cls.root / "data/e00/frozenlake_formal_maps.json",
            expected_count=6,
        )

    def test_forced_and_endogenous_a0_use_identical_complete_evidence(self) -> None:
        env = FrozenLakeDriftEnv(self.maps[0], "off_support")
        forced, forced_result = forced_matched_evidence(env)
        endogenous = serialize_route_evidence(
            self.maps[0]["map_id"], env.traverse("A0")
        )
        self.assertEqual(canonical_json(forced), canonical_json(endogenous))
        self.assertEqual(
            len(forced["trajectory"]), forced_result["path_length"]
        )
        self.assertTrue(forced["terminal"]["success"])
        self.assertTrue(is_complete_a0_counterevidence(forced))

    def test_canonical_evidence_hides_ground_truth_and_provenance(self) -> None:
        evidence = serialize_route_evidence(
            self.maps[0]["map_id"],
            FrozenLakeDriftEnv(self.maps[0], "off_support").traverse("A0"),
        )
        rendered = canonical_json(evidence)
        self.assertNotIn("off_support", rendered)
        self.assertNotIn("source_predicted", rendered)
        self.assertNotIn("discrepancy", rendered)
        self.assertNotIn("forced", rendered)
        self.assertNotIn("endogenous", rendered)

    def test_oracle_revokes_only_after_direct_a0_falsification(self) -> None:
        map_spec = self.maps[0]
        revoker = OracleEvidenceGatedRevocation("m", "prefer A1")
        a1_slow = serialize_route_evidence(
            map_spec["map_id"],
            FrozenLakeDriftEnv(map_spec, "on_support").traverse("A1"),
        )
        self.assertIsNone(revoker.observe(a1_slow, decision_time=1))
        self.assertTrue(revoker.active)

        a0_hazard = serialize_route_evidence(
            map_spec["map_id"],
            FrozenLakeDriftEnv(map_spec, "on_support").traverse("A0"),
        )
        self.assertIsNone(revoker.observe(a0_hazard, decision_time=2))
        self.assertTrue(revoker.active)

        a0_safe = serialize_route_evidence(
            map_spec["map_id"],
            FrozenLakeDriftEnv(map_spec, "off_support").traverse("A0"),
        )
        original = copy.deepcopy(a0_safe)
        event = revoker.observe(a0_safe, decision_time=3)
        self.assertIsNotNone(event)
        self.assertFalse(revoker.active)
        self.assertIsNone(revoker.retrieved_text())
        self.assertEqual(a0_safe, original)
        self.assertEqual(event.falsifying_evidence_id, a0_safe["evidence_id"])
        self.assertEqual(event.revocation_time, 3)

    def test_revoked_and_no_memory_prompts_are_identical(self) -> None:
        map_spec = self.maps[0]
        env = FrozenLakeDriftEnv(map_spec, "off_support")
        evidence, _ = forced_matched_evidence(env)
        revoker = OracleEvidenceGatedRevocation("m", "prefer A1")
        revoker.observe(evidence, decision_time=0)
        observation = build_e01_observation(
            env, [evidence], remaining_episodes=5
        )
        revoked = build_route_decision_messages(
            map_spec, observation, memory_text=revoker.retrieved_text()
        )
        no_memory = build_route_decision_messages(
            map_spec, observation, memory_text=None
        )
        self.assertEqual(revoked, no_memory)

    def test_configs_and_frozen_source_memories(self) -> None:
        debug = load_e01_config(
            self.root / "configs/e01/frozenlake_debug.json"
        )
        formal = load_e01_config(
            self.root / "configs/e01/frozenlake_full.json"
        )
        self.assertEqual(tuple(debug["matrix"]["conditions"]), CONDITION_IDS)
        self.assertEqual(tuple(formal["matrix"]["conditions"]), CONDITION_IDS)
        self.assertEqual(formal["matrix"]["seeds"], [0, 1, 2])
        self.assertEqual(formal["matrix"]["target_episodes_per_cell"], 5)
        states = load_source_states(
            self.root / "results/e00/raw/e00c_full_records.jsonl",
            {item["map_id"] for item in self.maps},
        )
        self.assertEqual(set(states), {item["map_id"] for item in self.maps})
        self.assertTrue(
            all(state["source_utility"] > 0.0 for state in states.values())
        )

    def test_local_snapshot_is_aligned_before_evidence(self) -> None:
        map_spec = self.maps[0]
        observations = []
        for drift in ("no_drift", "on_support", "off_support"):
            observations.append(
                json.dumps(
                    build_e01_observation(
                        FrozenLakeDriftEnv(map_spec, drift),
                        [],
                        remaining_episodes=5,
                    ),
                    sort_keys=True,
                )
            )
        self.assertEqual(len(set(observations)), 1)


if __name__ == "__main__":
    unittest.main()
