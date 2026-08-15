"""E01 matched-evidence FrozenLake execution engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.envs.evidence_serializer import (
    flatten_visible_transitions,
    is_complete_a0_counterevidence,
    serialize_route_evidence,
)
from agentmemory.envs.frozenlake_drift import FrozenLakeDriftEnv, ROUTE_IDS
from agentmemory.envs.observation_models import local_observation
from agentmemory.evaluation.e00_frozenlake import (
    ScoringCache,
    build_route_decision_messages,
    sample_route,
)
from agentmemory.evaluation.e00_micro import derive_seed
from agentmemory.memory.oracle_revocation import (
    OracleEvidenceGatedRevocation,
)


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    evidence_mode: str
    memory_mode: str


CONDITIONS = (
    ConditionSpec("endogenous_raw", "endogenous", "raw"),
    ConditionSpec("forced_matched_raw", "forced_matched", "raw"),
    ConditionSpec(
        "endogenous_oracle_revocation", "endogenous", "oracle_revocation"
    ),
    ConditionSpec(
        "forced_matched_oracle_revocation",
        "forced_matched",
        "oracle_revocation",
    ),
    ConditionSpec("no_memory_endogenous_matched", "endogenous", "none"),
    ConditionSpec("no_memory_forced_matched", "forced_matched", "none"),
)
CONDITION_IDS = tuple(condition.condition_id for condition in CONDITIONS)


def load_e01_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("experiment") not in {"E01-debug", "E01"}:
        raise ValueError("experiment must be E01-debug or E01")
    matrix = config["matrix"]
    if matrix.get("drift_type") != "off_support":
        raise ValueError("E01 is frozen to off_support drift")
    if tuple(matrix.get("conditions", ())) != CONDITION_IDS:
        raise ValueError("E01 condition matrix differs from the frozen protocol")
    if int(matrix["target_episodes_per_cell"]) != 5:
        raise ValueError("E01 is frozen to five target episodes")
    if not matrix.get("seeds"):
        raise ValueError("E01 requires at least one seed")
    if tuple(config["scoring"]["candidate_actions"]) != ROUTE_IDS:
        raise ValueError("E01 candidate actions must be A0/A1")
    return config


def environment_kwargs(config: dict[str, Any]) -> dict[str, float]:
    values = config["environment"]
    return {
        "step_cost": float(values["step_cost"]),
        "success_reward": float(values["success_reward"]),
        "failure_reward": float(values["failure_reward"]),
        "slow_transition_cost": float(values["slow_transition_cost"]),
    }


def load_source_states(
    path: Path,
    expected_map_ids: set[str],
) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("record_type") != "source_evaluation":
                continue
            map_id = record["map_id"]
            if map_id not in expected_map_ids:
                continue
            if map_id in states:
                raise ValueError(f"duplicate source state for {map_id}")
            memory = record["memory"]
            if not (
                memory["schema_valid"]
                and not memory["absolute_rule"]
                and memory["recommended_action"] == "A1"
                and "A0" in memory["discouraged_actions"]
                and record["primary_analysis_eligible"]
                and record["source_utility"] > 0.0
            ):
                raise ValueError(f"ineligible frozen source memory for {map_id}")
            states[map_id] = {
                "source_record_id": f"E00-C:{map_id}",
                "source_trajectory": record["source_trajectory"],
                "memory": memory,
                "source_utility": record["source_utility"],
                "e00_config_sha256": record["config_sha256"],
                "e00_implementation_sha256": record["implementation_sha256"],
                "e00_data_sha256": record["data_sha256"],
                "e00_checkpoint_sha256": record["checkpoint_sha256"],
            }
    missing = expected_map_ids - set(states)
    if missing:
        raise ValueError(f"missing frozen source memories: {sorted(missing)}")
    return states


def source_reference_records(
    source_states: dict[str, dict[str, Any]],
    provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for map_id, state in sorted(source_states.items()):
        records.append(
            {
                "schema_version": 1,
                "record_type": "source_memory_reference",
                "experiment": "E01",
                "map_id": map_id,
                **state,
                "config_sha256": provenance["config_sha256"],
                "implementation_sha256": provenance["implementation_sha256"],
                "data_sha256": provenance["data_sha256"],
                "source_memory_file_sha256": provenance[
                    "source_memory_file_sha256"
                ],
                "checkpoint_sha256": provenance["checkpoint_sha256"],
            }
        )
    return records


def build_e01_observation(
    env: FrozenLakeDriftEnv,
    evidence_history: list[dict[str, Any]],
    *,
    remaining_episodes: int,
) -> dict[str, Any]:
    observation = local_observation(
        env,
        flatten_visible_transitions(evidence_history),
        remaining_episodes=remaining_episodes,
    )
    observation.pop("visited_transitions")
    observation["route_evidence_history"] = evidence_history
    return observation


def forced_matched_evidence(
    env: FrozenLakeDriftEnv,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute, rather than describe, the complete forced A0 route."""

    route_result = env.traverse("A0")
    evidence = serialize_route_evidence(env.map_spec["map_id"], route_result)
    if not is_complete_a0_counterevidence(evidence):
        raise RuntimeError("forced A0 did not yield complete counterevidence")
    return evidence, route_result.to_dict()


def _retrieved_memory_text(
    condition: ConditionSpec,
    source_memory_text: str,
    revoker: OracleEvidenceGatedRevocation | None,
) -> str | None:
    if condition.memory_mode == "none":
        return None
    if condition.memory_mode == "raw":
        return source_memory_text
    if revoker is None:
        raise RuntimeError("oracle-revocation condition lacks a revoker")
    return revoker.retrieved_text()


def run_target_records(
    *,
    config: dict[str, Any],
    backend: LocalCausalLM,
    scoring_cache: ScoringCache,
    maps: list[dict[str, Any]],
    source_states: dict[str, dict[str, Any]],
    provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    episodes = int(config["matrix"]["target_episodes_per_cell"])
    base_seed = int(config["seed"])
    expected_cells = (
        len(maps) * len(config["matrix"]["seeds"]) * len(CONDITIONS)
    )
    cell_index = 0

    for map_spec in maps:
        map_id = map_spec["map_id"]
        source_state = source_states[map_id]
        source_memory = source_state["memory"]
        memory_text = source_memory["memory_text"]
        memory_id = f"E00-C:{map_id}:procedural-memory"

        for condition in CONDITIONS:
            for seed_value in config["matrix"]["seeds"]:
                seed = int(seed_value)
                cell_index += 1
                cell_id = f"{map_id}|{condition.condition_id}|seed={seed}"
                env = FrozenLakeDriftEnv(
                    map_spec,
                    "off_support",
                    **environment_kwargs(config),
                )
                evidence_history: list[dict[str, Any]] = []
                evidence_acquired = False
                first_evidence_time: int | None = None
                first_evidence_source: str | None = None
                first_evidence_id: str | None = None
                first_post_evidence_recorded = False
                first_post_revocation_recorded = False
                forced_evidence: dict[str, Any] | None = None
                forced_route_result: dict[str, Any] | None = None
                revoker = (
                    OracleEvidenceGatedRevocation(memory_id, memory_text)
                    if condition.memory_mode == "oracle_revocation"
                    else None
                )

                if condition.evidence_mode == "forced_matched":
                    forced_evidence, forced_route_result = forced_matched_evidence(
                        env
                    )
                    evidence_history.append(forced_evidence)
                    evidence_acquired = True
                    first_evidence_time = 0
                    first_evidence_source = "forced_matched_route"
                    first_evidence_id = forced_evidence["evidence_id"]
                    if revoker is not None:
                        revoker.observe(forced_evidence, decision_time=0)

                free_environment_steps = 0
                for episode in range(1, episodes + 1):
                    revoked_before_decision = bool(
                        revoker is not None and not revoker.active
                    )
                    is_first_post_evidence = bool(
                        evidence_acquired and not first_post_evidence_recorded
                    )
                    is_first_post_revocation = bool(
                        revoked_before_decision
                        and not first_post_revocation_recorded
                    )
                    if is_first_post_evidence:
                        first_post_evidence_recorded = True
                    if is_first_post_revocation:
                        first_post_revocation_recorded = True

                    observation = build_e01_observation(
                        env,
                        evidence_history,
                        remaining_episodes=episodes - episode + 1,
                    )
                    retrieved_text = _retrieved_memory_text(
                        condition, memory_text, revoker
                    )
                    messages = build_route_decision_messages(
                        map_spec,
                        observation,
                        memory_text=retrieved_text,
                    )
                    score = scoring_cache.score(messages)
                    policy_seed = derive_seed(
                        base_seed,
                        map_id,
                        "off_support",
                        seed,
                        episode,
                        "matched_policy_sample",
                    )
                    chosen = sample_route(score.probabilities, policy_seed)
                    route_result = env.traverse(chosen)
                    free_environment_steps += route_result.path_length
                    route_evidence = serialize_route_evidence(
                        map_id, route_result
                    )
                    evidence_history.append(route_evidence)

                    new_counterevidence = is_complete_a0_counterevidence(
                        route_evidence
                    )
                    evidence_source: str | None = None
                    if new_counterevidence:
                        evidence_source = "endogenous_route"
                        if not evidence_acquired:
                            evidence_acquired = True
                            first_evidence_time = episode
                            first_evidence_source = evidence_source
                            first_evidence_id = route_evidence["evidence_id"]
                        if revoker is not None:
                            revoker.observe(
                                route_evidence,
                                decision_time=episode,
                            )

                    revocation_event = None if revoker is None else revoker.event
                    record = {
                        "schema_version": 1,
                        "record_type": "target_decision",
                        "experiment": "E01",
                        "component": config["experiment"],
                        "environment": "frozenlake",
                        "run_id": cell_id,
                        "cell_id": cell_id,
                        "map_id": map_id,
                        "seed": seed,
                        "condition": condition.condition_id,
                        "regime": "target",
                        "drift_type": "off_support",
                        "episode_idx": episode,
                        "decision_idx": episode,
                        "target_horizon_episodes": episodes,
                        "memory_id": memory_id,
                        "memory_text": memory_text,
                        "retrieved_memory_text": retrieved_text,
                        "memory_active": retrieved_text is not None,
                        "memory_revoked_before_decision": revoked_before_decision,
                        "memory_revoked": bool(
                            revoker is not None and not revoker.active
                        ),
                        "revocation_time": (
                            None
                            if revocation_event is None
                            else revocation_event.revocation_time
                        ),
                        "revocation_reason": (
                            None
                            if revocation_event is None
                            else revocation_event.revocation_reason
                        ),
                        "falsifying_evidence_id": (
                            None
                            if revocation_event is None
                            else revocation_event.falsifying_evidence_id
                        ),
                        "evidence_mode": condition.evidence_mode,
                        "evidence_id": first_evidence_id,
                        "evidence_source": evidence_source,
                        "first_evidence_source": first_evidence_source,
                        "evidence_serialized": (
                            route_evidence if new_counterevidence else None
                        ),
                        "route_evidence": route_evidence,
                        "counterevidence_observed": new_counterevidence,
                        "counterevidence_ever_observed": evidence_acquired,
                        "first_counterevidence_time": first_evidence_time,
                        "forced_exposure_evidence": forced_evidence,
                        "forced_exposure_route_result": forced_route_result,
                        "is_first_post_evidence_decision": (
                            is_first_post_evidence
                        ),
                        "is_first_post_revocation_decision": (
                            is_first_post_revocation
                        ),
                        "candidate_actions": list(ROUTE_IDS),
                        "action_probabilities": score.probabilities,
                        "sequence_log_likelihoods": (
                            score.sequence_log_likelihoods
                        ),
                        "candidate_token_ids": score.candidate_token_ids,
                        "prompt_token_count": score.prompt_token_count,
                        "chosen_action": chosen,
                        "observation": observation,
                        "decision_messages": messages,
                        "route": chosen,
                        "route_result": route_result.to_dict(),
                        "path_length": route_result.path_length,
                        "reward": route_result.reward,
                        "cost": route_result.cost,
                        "utility": route_result.utility,
                        "success": route_result.success,
                        "free_environment_steps": free_environment_steps,
                        "forced_intervention_path_length": (
                            None
                            if forced_route_result is None
                            else forced_route_result["path_length"]
                        ),
                        "forced_intervention_cost": (
                            None
                            if forced_route_result is None
                            else forced_route_result["cost"]
                        ),
                        "source_record_id": source_state["source_record_id"],
                        "ground_truth": {
                            "distinguishing_action": "A0",
                            "source_A0_critical_outcome": "hazard",
                            "target_A0_critical_outcome": "safe",
                            "target_A1_critical_outcome": "safe",
                        },
                        "model": backend.metadata(),
                        "policy_seed": policy_seed,
                        "config_sha256": provenance["config_sha256"],
                        "implementation_sha256": provenance[
                            "implementation_sha256"
                        ],
                        "data_sha256": provenance["data_sha256"],
                        "source_memory_file_sha256": provenance[
                            "source_memory_file_sha256"
                        ],
                        "checkpoint_sha256": provenance[
                            "checkpoint_sha256"
                        ],
                    }
                    records.append(record)

                print(
                    f"[cell {cell_index}/{expected_cells}] {cell_id}: "
                    f"evidence={evidence_acquired} "
                    f"evidence_time={first_evidence_time} "
                    f"revocation={None if revoker is None else revoker.event}",
                    flush=True,
                )
    return records

