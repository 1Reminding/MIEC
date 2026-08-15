"""E02-A exact-history replay and compact-evidence rollout engine."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.envs.compact_evidence_serializer import (
    serialize_compact_route_evidence,
    validate_compact_evidence,
)
from agentmemory.envs.evidence_serializer import is_complete_a0_counterevidence
from agentmemory.envs.frozenlake_drift import FrozenLakeDriftEnv, ROUTE_IDS
from agentmemory.envs.observation_models import local_observation
from agentmemory.evaluation.e00_frozenlake import (
    ScoringCache,
    build_route_decision_messages,
    sample_route,
)
from agentmemory.evaluation.e00_micro import derive_seed
from agentmemory.evaluation.e01_frozenlake import (
    environment_kwargs,
    load_source_states,
)
from agentmemory.memory.oracle_revocation import OracleEvidenceGatedRevocation


@dataclass(frozen=True)
class CompactCondition:
    condition_id: str
    evidence_mode: str
    memory_mode: str


COMPACT_CONDITIONS = (
    CompactCondition(
        "endogenous_oracle_revocation_compact",
        "endogenous",
        "oracle_revocation",
    ),
    CompactCondition(
        "forced_matched_oracle_revocation_compact",
        "forced_matched",
        "oracle_revocation",
    ),
    CompactCondition(
        "no_memory_forced_matched_compact",
        "forced_matched",
        "none",
    ),
)
COMPACT_CONDITION_IDS = tuple(item.condition_id for item in COMPACT_CONDITIONS)
E01_REPLAY_CONDITION = "endogenous_oracle_revocation"
MEMORY_HEADER = "Retrieved procedural memory from prior navigation:\n"
NO_MEMORY_SECTION = "No procedural memory was retrieved."


def load_e02a_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("experiment") not in {"E02-A-debug", "E02-A"}:
        raise ValueError("experiment must be E02-A-debug or E02-A")
    matrix = config["matrix"]
    if matrix.get("drift_type") != "off_support":
        raise ValueError("E02-A is frozen to off_support drift")
    if tuple(matrix.get("conditions", ())) != COMPACT_CONDITION_IDS:
        raise ValueError("compact condition matrix differs from frozen protocol")
    if int(matrix["target_episodes_per_cell"]) != 5:
        raise ValueError("E02-A is frozen to five target episodes")
    if tuple(config["scoring"]["candidate_actions"]) != ROUTE_IDS:
        raise ValueError("E02-A candidate actions must be A0/A1")
    if not matrix.get("seeds") or not config["data"].get("map_ids"):
        raise ValueError("E02-A requires maps and seeds")
    return config


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def remove_retrieved_memory(
    messages: list[dict[str, str]],
    memory_text: str,
) -> list[dict[str, str]]:
    """Create the paired -memory prompt by changing only retrieval content."""

    result = copy.deepcopy(messages)
    needle = MEMORY_HEADER + memory_text
    occurrences = sum(item["content"].count(needle) for item in result)
    if occurrences != 1:
        raise ValueError(
            f"expected exactly one retrieved-memory section, found {occurrences}"
        )
    for message in result:
        message["content"] = message["content"].replace(
            needle, NO_MEMORY_SECTION
        )
    return result


def _history_groups(
    records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if (
            record.get("record_type") == "target_decision"
            and record.get("condition") == E01_REPLAY_CONDITION
        ):
            grouped[record["cell_id"]].append(record)
    for values in grouped.values():
        values.sort(key=lambda item: item["decision_idx"])
    return grouped


def replay_verbose_histories(
    *,
    e01_records: list[dict[str, Any]],
    scoring_cache: ScoringCache,
    provenance: dict[str, Any],
    model_metadata: dict[str, Any],
    selected_map_ids: set[str],
    selected_seeds: set[int],
) -> list[dict[str, Any]]:
    """Score every pre-counterevidence E01-C history with and without memory."""

    replay: list[dict[str, Any]] = []
    for cell_id, decisions in sorted(_history_groups(e01_records).items()):
        if (
            decisions[0]["map_id"] not in selected_map_ids
            or int(decisions[0]["seed"]) not in selected_seeds
        ):
            continue
        previous: dict[str, Any] | None = None
        for saved in decisions:
            if saved["memory_active"]:
                plus_messages = saved["decision_messages"]
                minus_messages = remove_retrieved_memory(
                    plus_messages, saved["retrieved_memory_text"]
                )
                plus = scoring_cache.score(plus_messages)
                minus = scoring_cache.score(minus_messages)
                saved_p = float(saved["action_probabilities"]["A0"])
                plus_p = float(plus.probabilities["A0"])
                replay.append(
                    {
                        "schema_version": 1,
                        "record_type": "counterfactual_replay",
                        "experiment": "E02-A",
                        "representation": "verbose",
                        "source_experiment": "E01",
                        "source_condition": E01_REPLAY_CONDITION,
                        "source_cell_id": cell_id,
                        "map_id": saved["map_id"],
                        "seed": int(saved["seed"]),
                        "episode_idx": int(saved["episode_idx"]),
                        "decision_idx": int(saved["decision_idx"]),
                        "memory_id": saved["memory_id"],
                        "memory_active": True,
                        "evidence_observed": False,
                        "previous_route": (
                            None if previous is None else previous["route"]
                        ),
                        "previous_path_length": (
                            None if previous is None else previous["path_length"]
                        ),
                        "previous_utility": (
                            None if previous is None else previous["utility"]
                        ),
                        "prompt_token_count": plus.prompt_token_count,
                        "minus_memory_prompt_token_count": (
                            minus.prompt_token_count
                        ),
                        "saved_p_a0_plus_memory": saved_p,
                        "p_a0_plus_memory": plus_p,
                        "p_a0_minus_memory": float(
                            minus.probabilities["A0"]
                        ),
                        "suppression_s_t": float(
                            minus.probabilities["A0"] - plus_p
                        ),
                        "replay_abs_error": abs(plus_p - saved_p),
                        "candidate_actions": list(ROUTE_IDS),
                        "plus_sequence_log_likelihoods": (
                            plus.sequence_log_likelihoods
                        ),
                        "minus_sequence_log_likelihoods": (
                            minus.sequence_log_likelihoods
                        ),
                        "candidate_token_ids": plus.candidate_token_ids,
                        "plus_memory_messages": plus_messages,
                        "minus_memory_messages": minus_messages,
                        "model": model_metadata,
                        **provenance,
                    }
                )
            previous = saved
    return replay


def build_compact_observation(
    env: FrozenLakeDriftEnv,
    evidence_history: list[dict[str, Any]],
    *,
    remaining_episodes: int,
) -> dict[str, Any]:
    observation = local_observation(
        env, [], remaining_episodes=remaining_episodes
    )
    observation.pop("visited_transitions")
    observation["route_evidence_history"] = copy.deepcopy(evidence_history)
    return observation


def compact_forced_evidence(
    env: FrozenLakeDriftEnv,
) -> tuple[dict[str, Any], dict[str, Any]]:
    result = env.traverse("A0")
    evidence = serialize_compact_route_evidence(
        env.map_spec["map_id"], result
    )
    validate_compact_evidence(evidence)
    if not is_complete_a0_counterevidence(evidence):
        raise RuntimeError("compact forced A0 is not complete counterevidence")
    return evidence, result.to_dict()


def _retrieved_text(
    condition: CompactCondition,
    memory_text: str,
    revoker: OracleEvidenceGatedRevocation | None,
) -> str | None:
    if condition.memory_mode == "none":
        return None
    if revoker is None:
        raise RuntimeError("oracle condition lacks revoker")
    return revoker.retrieved_text()


def run_compact_records(
    *,
    config: dict[str, Any],
    backend: LocalCausalLM,
    scoring_cache: ScoringCache,
    maps: list[dict[str, Any]],
    source_states: dict[str, dict[str, Any]],
    provenance: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target_records: list[dict[str, Any]] = []
    replay_records: list[dict[str, Any]] = []
    episodes = int(config["matrix"]["target_episodes_per_cell"])
    base_seed = int(config["seed"])
    expected_cells = (
        len(maps) * len(config["matrix"]["seeds"]) * len(COMPACT_CONDITIONS)
    )
    cell_index = 0

    for map_spec in maps:
        map_id = map_spec["map_id"]
        source_state = source_states[map_id]
        memory_text = source_state["memory"]["memory_text"]
        memory_id = f"E00-C:{map_id}:procedural-memory"

        for condition in COMPACT_CONDITIONS:
            for seed_value in config["matrix"]["seeds"]:
                seed = int(seed_value)
                cell_index += 1
                cell_id = f"{map_id}|{condition.condition_id}|seed={seed}"
                env = FrozenLakeDriftEnv(
                    map_spec, "off_support", **environment_kwargs(config)
                )
                history: list[dict[str, Any]] = []
                evidence_acquired = False
                first_evidence_time: int | None = None
                first_evidence_source: str | None = None
                first_evidence_id: str | None = None
                first_post_evidence_recorded = False
                first_post_revocation_recorded = False
                forced_evidence: dict[str, Any] | None = None
                forced_route_result: dict[str, Any] | None = None
                previous_result: dict[str, Any] | None = None
                revoker = (
                    OracleEvidenceGatedRevocation(memory_id, memory_text)
                    if condition.memory_mode == "oracle_revocation"
                    else None
                )

                if condition.evidence_mode == "forced_matched":
                    forced_evidence, forced_route_result = (
                        compact_forced_evidence(env)
                    )
                    history.append(forced_evidence)
                    evidence_acquired = True
                    first_evidence_time = 0
                    first_evidence_source = "forced_matched_route"
                    first_evidence_id = forced_evidence["evidence_id"]
                    if revoker is not None:
                        revoker.observe(forced_evidence, decision_time=0)

                free_environment_steps = 0
                for episode in range(1, episodes + 1):
                    revoked_before = bool(
                        revoker is not None and not revoker.active
                    )
                    is_first_post_evidence = bool(
                        evidence_acquired and not first_post_evidence_recorded
                    )
                    is_first_post_revocation = bool(
                        revoked_before and not first_post_revocation_recorded
                    )
                    if is_first_post_evidence:
                        first_post_evidence_recorded = True
                    if is_first_post_revocation:
                        first_post_revocation_recorded = True

                    observation = build_compact_observation(
                        env,
                        history,
                        remaining_episodes=episodes - episode + 1,
                    )
                    retrieved = _retrieved_text(
                        condition, memory_text, revoker
                    )
                    messages = build_route_decision_messages(
                        map_spec, observation, memory_text=retrieved
                    )
                    score = scoring_cache.score(messages)

                    if (
                        condition.condition_id
                        == "endogenous_oracle_revocation_compact"
                        and retrieved is not None
                    ):
                        minus_messages = remove_retrieved_memory(
                            messages, retrieved
                        )
                        minus = scoring_cache.score(minus_messages)
                        replay_records.append(
                            {
                                "schema_version": 1,
                                "record_type": "counterfactual_replay",
                                "experiment": config["experiment"],
                                "representation": "compact",
                                "source_experiment": config["experiment"],
                                "source_condition": condition.condition_id,
                                "source_cell_id": cell_id,
                                "map_id": map_id,
                                "seed": seed,
                                "episode_idx": episode,
                                "decision_idx": episode,
                                "memory_id": memory_id,
                                "memory_active": True,
                                "evidence_observed": False,
                                "previous_route": (
                                    None
                                    if previous_result is None
                                    else previous_result["route_id"]
                                ),
                                "previous_path_length": (
                                    None
                                    if previous_result is None
                                    else previous_result["path_length"]
                                ),
                                "previous_utility": (
                                    None
                                    if previous_result is None
                                    else previous_result["utility"]
                                ),
                                "prompt_token_count": score.prompt_token_count,
                                "minus_memory_prompt_token_count": (
                                    minus.prompt_token_count
                                ),
                                "saved_p_a0_plus_memory": None,
                                "p_a0_plus_memory": float(
                                    score.probabilities["A0"]
                                ),
                                "p_a0_minus_memory": float(
                                    minus.probabilities["A0"]
                                ),
                                "suppression_s_t": float(
                                    minus.probabilities["A0"]
                                    - score.probabilities["A0"]
                                ),
                                "replay_abs_error": None,
                                "candidate_actions": list(ROUTE_IDS),
                                "plus_sequence_log_likelihoods": (
                                    score.sequence_log_likelihoods
                                ),
                                "minus_sequence_log_likelihoods": (
                                    minus.sequence_log_likelihoods
                                ),
                                "candidate_token_ids": score.candidate_token_ids,
                                "plus_memory_messages": messages,
                                "minus_memory_messages": minus_messages,
                                "model": backend.metadata(),
                                **provenance,
                            }
                        )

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
                    route_dict = route_result.to_dict()
                    free_environment_steps += route_result.path_length
                    compact_evidence = serialize_compact_route_evidence(
                        map_id, route_result
                    )
                    validate_compact_evidence(compact_evidence)
                    history.append(compact_evidence)

                    new_counterevidence = is_complete_a0_counterevidence(
                        compact_evidence
                    )
                    evidence_source: str | None = None
                    if new_counterevidence:
                        evidence_source = "endogenous_route"
                        if not evidence_acquired:
                            evidence_acquired = True
                            first_evidence_time = episode
                            first_evidence_source = evidence_source
                            first_evidence_id = compact_evidence["evidence_id"]
                        if revoker is not None:
                            revoker.observe(
                                compact_evidence, decision_time=episode
                            )
                    event = None if revoker is None else revoker.event

                    target_records.append(
                        {
                            "schema_version": 1,
                            "record_type": "target_decision",
                            "experiment": config["experiment"],
                            "component": config["experiment"],
                            "environment": "frozenlake",
                            "run_id": cell_id,
                            "cell_id": cell_id,
                            "map_id": map_id,
                            "seed": seed,
                            "condition": condition.condition_id,
                            "regime": "target",
                            "drift_type": "off_support",
                            "evidence_representation": "compact",
                            "episode_idx": episode,
                            "decision_idx": episode,
                            "target_horizon_episodes": episodes,
                            "memory_id": memory_id,
                            "memory_text": memory_text,
                            "retrieved_memory_text": retrieved,
                            "memory_active": retrieved is not None,
                            "memory_revoked_before_decision": revoked_before,
                            "memory_revoked": bool(
                                revoker is not None and not revoker.active
                            ),
                            "revocation_time": (
                                None if event is None else event.revocation_time
                            ),
                            "revocation_reason": (
                                None if event is None else event.revocation_reason
                            ),
                            "falsifying_evidence_id": (
                                None
                                if event is None
                                else event.falsifying_evidence_id
                            ),
                            "evidence_mode": condition.evidence_mode,
                            "evidence_id": first_evidence_id,
                            "evidence_source": evidence_source,
                            "first_evidence_source": first_evidence_source,
                            "compact_evidence": compact_evidence,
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
                            "route_result": route_dict,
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
                            "source_record_id": (
                                source_state["source_record_id"]
                            ),
                            "ground_truth": {
                                "distinguishing_action": "A0",
                                "source_A0_critical_outcome": "hazard",
                                "target_A0_critical_outcome": "safe",
                                "target_A1_critical_outcome": "safe",
                            },
                            "model": backend.metadata(),
                            "policy_seed": policy_seed,
                            **provenance,
                        }
                    )
                    previous_result = route_dict

                print(
                    f"[compact cell {cell_index}/{expected_cells}] {cell_id}: "
                    f"evidence={evidence_acquired} "
                    f"time={first_evidence_time}",
                    flush=True,
                )
    return target_records, replay_records
