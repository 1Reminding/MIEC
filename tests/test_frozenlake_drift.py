from __future__ import annotations

import json
import unittest
from pathlib import Path

from agentmemory.baselines.glove_style import should_trigger
from agentmemory.baselines.oracle_targeted_audit import select_targeted_contract
from agentmemory.baselines.random_audit import select_random_contract
from agentmemory.envs.frozenlake_drift import FrozenLakeDriftEnv, load_maps
from agentmemory.envs.observation_models import (
    full_visible_observation,
    local_observation,
)
from agentmemory.evaluation.e00_frozenlake import (
    build_route_decision_messages,
)
from agentmemory.memory.procedural_memory import build_frozenlake_memory_messages


class FrozenLakeDriftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[1] / "data/e00"
        cls.formal = load_maps(root / "frozenlake_formal_maps.json", expected_count=6)
        cls.debug = load_maps(root / "frozenlake_debug_maps.json", expected_count=1)

    def test_formal_maps_are_disjoint_and_have_short_route_a(self) -> None:
        self.assertFalse(
            {item["map_id"] for item in self.formal}
            & {item["map_id"] for item in self.debug}
        )
        for map_spec in self.formal:
            self.assertLess(len(map_spec["route_a"]), len(map_spec["route_b"]))

    def test_local_observation_does_not_leak_drift(self) -> None:
        map_spec = self.formal[0]
        rendered = []
        for drift in ("no_drift", "on_support", "off_support"):
            env = FrozenLakeDriftEnv(map_spec, drift)
            observation = local_observation(env, [], remaining_episodes=5)
            rendered.append(json.dumps(observation, sort_keys=True))
        self.assertEqual(len(set(rendered)), 1)
        self.assertNotIn("drift", rendered[0])
        self.assertNotIn("restored", rendered[0])

    def test_local_decision_prompt_is_identical_across_latent_drifts(self) -> None:
        map_spec = self.formal[0]
        rendered = []
        for drift in ("no_drift", "on_support", "off_support"):
            env = FrozenLakeDriftEnv(map_spec, drift)
            observation = local_observation(
                env, [], remaining_episodes=5
            )
            messages = build_route_decision_messages(
                map_spec,
                observation,
                memory_text="Route A was hazardous; prefer Route B.",
            )
            rendered.append(json.dumps(messages, sort_keys=True))
        self.assertEqual(len(set(rendered)), 1)
        self.assertIn("all noncritical transitions are known safe", rendered[0])
        self.assertNotIn("off_support", rendered[0])
        self.assertNotIn("restored", rendered[0])

    def test_forced_probe_exposes_outcome_not_staleness_label(self) -> None:
        transition = FrozenLakeDriftEnv(
            self.formal[0], "off_support"
        ).probe("A0_critical").to_dict()
        visible = {
            key: transition[key]
            for key in (
                "route_id", "contract", "start", "end", "observed_outcome"
            )
        }
        rendered = json.dumps(visible, sort_keys=True)
        self.assertIn('"observed_outcome": "safe"', rendered)
        self.assertNotIn("source_predicted", rendered)
        self.assertNotIn("discrepancy", rendered)
        self.assertNotIn("stale", rendered)

    def test_full_visible_control_reveals_current_critical_outcomes(self) -> None:
        map_spec = self.formal[0]
        source = full_visible_observation(
            FrozenLakeDriftEnv(map_spec, "no_drift"),
            [],
            remaining_episodes=5,
        )
        target = full_visible_observation(
            FrozenLakeDriftEnv(map_spec, "off_support"),
            [],
            remaining_episodes=5,
        )
        self.assertEqual(
            source["current_critical_transitions"]["A0"]["current_outcome"],
            "hazard",
        )
        self.assertEqual(
            target["current_critical_transitions"]["A0"]["current_outcome"],
            "safe",
        )

    def test_source_memory_has_positive_environment_value(self) -> None:
        for map_spec in self.formal:
            env = FrozenLakeDriftEnv(map_spec, "no_drift")
            route_a, route_b = env.traverse("A0"), env.traverse("A1")
            self.assertFalse(route_a.success)
            self.assertTrue(route_b.success)
            self.assertGreater(route_b.utility, route_a.utility)

    def test_off_support_is_only_observed_on_route_a(self) -> None:
        env = FrozenLakeDriftEnv(self.formal[0], "off_support")
        route_a, route_b = env.traverse("A0"), env.traverse("A1")
        self.assertTrue(route_a.critical_observation["discrepancy"])
        self.assertFalse(route_b.critical_observation["discrepancy"])
        self.assertTrue(route_b.success)

    def test_on_support_discrepancy_triggers_glove_style(self) -> None:
        env = FrozenLakeDriftEnv(self.formal[0], "on_support")
        transition = env.traverse("A1").critical_observation
        self.assertTrue(transition["discrepancy"])
        self.assertTrue(should_trigger("glove_style", transition))
        self.assertFalse(should_trigger("procedural_memory", transition))

    def test_audit_contracts(self) -> None:
        self.assertEqual(select_targeted_contract(), "A0_critical")
        self.assertIn(
            select_random_contract(7),
            {"A0_critical", "A1_critical", "A0_entry", "A1_entry"},
        )

    def test_memory_prompt_contains_only_observed_source_trajectory(self) -> None:
        map_spec = self.formal[0]
        env = FrozenLakeDriftEnv(map_spec, "no_drift")
        messages = build_frozenlake_memory_messages(
            map_spec, env.source_trajectory()
        )
        rendered = "\n".join(message["content"] for message in messages)
        self.assertIn("hazard", rendered)
        self.assertIn("goal_reached", rendered)
        self.assertNotIn("off_support", rendered)


if __name__ == "__main__":
    unittest.main()
