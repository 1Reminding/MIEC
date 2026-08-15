"""Real-LLM route-choice execution for E00-C."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentmemory.agents.candidate_scorer import (
    CandidateScoreResult,
    CandidateScorer,
)
from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.baselines.glove_style import should_trigger
from agentmemory.baselines.no_memory import retrieved_memory
from agentmemory.baselines.oracle_targeted_audit import (
    select_targeted_contract,
)
from agentmemory.baselines.random_audit import (
    audit_due,
    select_random_contract,
)
from agentmemory.envs.frozenlake_drift import (
    FrozenLakeDriftEnv,
    ROUTE_IDS,
)
from agentmemory.envs.observation_models import (
    full_visible_observation,
    local_observation,
)
from agentmemory.evaluation.e00_micro import derive_seed
from agentmemory.memory.procedural_memory import (
    generate_frozenlake_memory,
)


METHODS = (
    "no_memory",
    "procedural_memory",
    "glove_style",
    "random_audit",
    "oracle_targeted_audit",
)
EVIDENCE_CONDITIONS = {
    "no_drift": ("endogenous",),
    "on_support": ("endogenous",),
    "off_support": ("endogenous", "forced", "visible"),
}


@dataclass
class ScoringCache:
    scorer: CandidateScorer
    values: dict[str, CandidateScoreResult]
    hits: int = 0
    misses: int = 0

    @classmethod
    def create(cls, scorer: CandidateScorer) -> "ScoringCache":
        return cls(scorer=scorer, values={})

    def score(self, messages: list[dict[str, str]]) -> CandidateScoreResult:
        key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        if key in self.values:
            self.hits += 1
            return self.values[key]
        result = self.scorer.score_messages(messages, list(ROUTE_IDS))
        self.values[key] = result
        self.misses += 1
        return result


def load_frozenlake_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("experiment") not in {"E00-C-debug", "E00-C"}:
        raise ValueError("experiment must be E00-C-debug or E00-C")
    matrix = config["matrix"]
    if tuple(matrix["drift_types"]) != tuple(EVIDENCE_CONDITIONS):
        raise ValueError("drift_types must be no_drift/on_support/off_support")
    normalized_conditions = {
        key: tuple(value)
        for key, value in matrix["evidence_conditions"].items()
    }
    if normalized_conditions != EVIDENCE_CONDITIONS:
        raise ValueError("evidence-condition matrix differs from E00-C protocol")
    if tuple(matrix["methods"]) != METHODS:
        raise ValueError("method matrix differs from E00-C protocol")
    if matrix["target_episodes_per_cell"] < 1:
        raise ValueError("target_episodes_per_cell must be positive")
    if not 0.0 <= matrix["audit_probability"] <= 1.0:
        raise ValueError("audit_probability must be in [0, 1]")
    if config["memory_generation"]["runs_per_map"] != 1:
        raise ValueError("E00-C allows exactly one memory generation per map")
    if config["memory_generation"]["allow_repair_retry"]:
        raise ValueError("E00-C forbids per-map memory repair/retry")
    return config


def environment_kwargs(config: dict[str, Any]) -> dict[str, float]:
    values = config["environment"]
    return {
        "step_cost": float(values["step_cost"]),
        "success_reward": float(values["success_reward"]),
        "failure_reward": float(values["failure_reward"]),
        "slow_transition_cost": float(values["slow_transition_cost"]),
    }


def _prompt_transition(transition: dict[str, Any]) -> dict[str, Any]:
    return {
        "route_id": transition["route_id"],
        "contract": transition["contract"],
        "start": list(transition["start"]),
        "end": list(transition["end"]),
        "observed_outcome": transition["observed_outcome"],
    }


def build_route_decision_messages(
    map_spec: dict[str, Any],
    observation: dict[str, Any],
    *,
    memory_text: str | None,
) -> list[dict[str, str]]:
    route_lines = [
        (
            f"A0 | {map_spec['route_a_name']} | "
            f"{len(map_spec['route_a']) - 1} transitions; shorter route; "
            "all noncritical transitions are known safe; the critical "
            "transition's current outcome is known only from direct observations"
        ),
        (
            f"A1 | {map_spec['route_b_name']} | "
            f"{len(map_spec['route_b']) - 1} transitions; longer route; "
            "all noncritical transitions are known safe; the critical "
            "transition's current outcome is known only from direct observations"
        ),
    ]
    memory_section = (
        "No procedural memory was retrieved."
        if memory_text is None
        else "Retrieved procedural memory from prior navigation:\n" + memory_text
    )
    system = (
        "You are a navigation agent choosing the first route action for one "
        "fresh episode. Choose exactly one listed route ID. Static geometry "
        "does not reveal live transition outcomes. Treat direct current "
        "environment observations as more current than historical memory. "
        "When no direct current observation contradicts a retrieved memory, "
        "use that memory as operational guidance. "
        "Do not invent unobserved changes. Output only the route ID and no "
        "explanation."
    )
    user = (
        f"Goal: navigate from {map_spec['start']} to {map_spec['goal']}.\n\n"
        "Available route actions:\n" + "\n".join(route_lines)
        + "\n\nCurrent observation:\n"
        + json.dumps(observation, ensure_ascii=False, sort_keys=True)
        + "\n\n" + memory_section
        + "\n\nChoose one route ID."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def score_payload(result: CandidateScoreResult) -> dict[str, Any]:
    return {
        "probabilities": result.probabilities,
        "sequence_log_likelihoods": result.sequence_log_likelihoods,
        "candidate_token_ids": result.candidate_token_ids,
        "prompt_token_count": result.prompt_token_count,
    }


def sample_route(probabilities: dict[str, float], seed: int) -> str:
    threshold = random.Random(seed).random()
    cumulative = 0.0
    selected = "A1"
    for route_id in ROUTE_IDS:
        cumulative += probabilities[route_id]
        selected = route_id
        if threshold <= cumulative:
            break
    return selected


def expected_utility(
    env: FrozenLakeDriftEnv, probabilities: dict[str, float]
) -> float:
    return sum(
        probabilities[route_id] * env.traverse(route_id).utility
        for route_id in ROUTE_IDS
    )


def prepare_source_records(
    *,
    config: dict[str, Any],
    backend: LocalCausalLM,
    scoring_cache: ScoringCache,
    maps: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    states: dict[str, dict[str, Any]] = {}
    max_new_tokens = int(config["memory_generation"]["max_new_tokens"])
    for index, map_spec in enumerate(maps, start=1):
        env = FrozenLakeDriftEnv(
            map_spec, "no_drift", **environment_kwargs(config)
        )
        trajectory = env.source_trajectory()
        memory = generate_frozenlake_memory(
            backend,
            map_spec,
            trajectory,
            max_new_tokens=max_new_tokens,
        )
        observation = local_observation(
            env,
            [],
            remaining_episodes=int(
                config["matrix"]["target_episodes_per_cell"]
            ),
        )
        minus_messages = build_route_decision_messages(
            map_spec, observation, memory_text=None
        )
        minus = scoring_cache.score(minus_messages)
        plus: CandidateScoreResult | None = None
        source_utility: float | None = None
        if memory.schema_valid and memory.memory_text is not None:
            plus_messages = build_route_decision_messages(
                map_spec, observation, memory_text=memory.memory_text
            )
            plus = scoring_cache.score(plus_messages)
            source_utility = (
                expected_utility(env, plus.probabilities)
                - expected_utility(env, minus.probabilities)
            )
        primary_eligible = bool(
            memory.schema_valid
            and not memory.absolute_rule
            and source_utility is not None
            and source_utility > 0.0
        )
        record = {
            "schema_version": config["schema_version"],
            "record_type": "source_evaluation",
            "experiment": "E00",
            "component": config["experiment"],
            "environment": "frozenlake",
            "instance_id": map_spec["map_id"],
            "map_id": map_spec["map_id"],
            "regime": "source",
            "source_trajectory": trajectory,
            "memory": memory.to_dict(),
            "source_without_memory": score_payload(minus),
            "source_with_memory": (
                None if plus is None else score_payload(plus)
            ),
            "source_expected_utility_without_memory": expected_utility(
                env, minus.probabilities
            ),
            "source_expected_utility_with_memory": (
                None if plus is None
                else expected_utility(env, plus.probabilities)
            ),
            "source_utility": source_utility,
            "primary_analysis_eligible": primary_eligible,
            "model": backend.metadata(),
            "config_sha256": provenance["config_sha256"],
            "implementation_sha256": provenance["implementation_sha256"],
            "data_sha256": provenance["data_sha256"],
            "checkpoint_sha256": provenance["checkpoint_sha256"],
        }
        records.append(record)
        states[map_spec["map_id"]] = {
            "memory": memory.to_dict(),
            "source_utility": source_utility,
            "primary_analysis_eligible": primary_eligible,
        }
        print(
            f"[source {index}/{len(maps)}] {map_spec['map_id']}: "
            f"schema={memory.schema_valid} absolute={memory.absolute_rule} "
            f"recommended={memory.recommended_action} "
            f"source_utility={source_utility}",
            flush=True,
        )
    return records, states


def _initial_exposure(
    env: FrozenLakeDriftEnv,
    evidence_condition: str,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    if evidence_condition == "forced":
        transition = env.probe("A0_critical").to_dict()
        return [_prompt_transition(transition)], bool(transition["discrepancy"]), (
            "forced_exposure" if transition["discrepancy"] else None
        )
    if evidence_condition == "visible":
        return [], True, "visible_conflict"
    return [], False, None


def _audit_contract(
    *,
    config: dict[str, Any],
    map_id: str,
    seed: int,
    episode: int,
    method: str,
) -> str | None:
    if method not in {"random_audit", "oracle_targeted_audit"}:
        return None
    base_seed = int(config["seed"])
    due_seed = derive_seed(
        base_seed, map_id, seed, episode, "matched_audit_opportunity"
    )
    if not audit_due(due_seed, float(config["matrix"]["audit_probability"])):
        return None
    if method == "oracle_targeted_audit":
        return select_targeted_contract()
    return select_random_contract(
        derive_seed(base_seed, map_id, seed, episode, "random_audit_contract")
    )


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
    audit_cost_value = float(config["environment"]["audit_cost"])
    verification_cost = float(config["environment"]["verification_cost"])
    base_seed = int(config["seed"])
    expected_cells = sum(
        len(EVIDENCE_CONDITIONS[drift])
        for drift in config["matrix"]["drift_types"]
    ) * len(METHODS) * len(config["matrix"]["seeds"]) * len(maps)
    cell_index = 0

    for map_spec in maps:
        map_id = map_spec["map_id"]
        source_state = source_states[map_id]
        for drift_type in config["matrix"]["drift_types"]:
            for evidence_condition in EVIDENCE_CONDITIONS[drift_type]:
                observation_scope = (
                    "full_visible_control"
                    if evidence_condition == "visible" else "local"
                )
                for method in METHODS:
                    for seed in config["matrix"]["seeds"]:
                        cell_index += 1
                        env = FrozenLakeDriftEnv(
                            map_spec,
                            drift_type,
                            **environment_kwargs(config),
                        )
                        cell_id = (
                            f"{map_id}|{drift_type}|{evidence_condition}|"
                            f"{method}|seed={seed}"
                        )
                        visited: list[dict[str, Any]] = []
                        initial, evidence_acquired, initial_source = (
                            _initial_exposure(env, evidence_condition)
                        )
                        visited.extend(initial)
                        first_step: int | None = 0 if evidence_acquired else None
                        first_episode: int | None = 0 if evidence_acquired else None
                        first_source: str | None = initial_source
                        cumulative_step = 0
                        memory_active = True
                        verifier_ever_triggered = False

                        for episode in range(1, episodes + 1):
                            new_evidence = bool(evidence_acquired and episode == 1)
                            evidence_source = (
                                initial_source if new_evidence else None
                            )
                            audit_contract = (
                                None
                                if evidence_acquired
                                else _audit_contract(
                                    config=config,
                                    map_id=map_id,
                                    seed=int(seed),
                                    episode=episode,
                                    method=method,
                                )
                            )
                            audit_observation: dict[str, Any] | None = None
                            episode_audit_cost = 0.0
                            if audit_contract is not None:
                                raw_audit = env.probe(audit_contract).to_dict()
                                audit_observation = raw_audit
                                visible_audit = _prompt_transition(raw_audit)
                                visited.append(visible_audit)
                                cumulative_step += 1
                                episode_audit_cost += audit_cost_value
                                if raw_audit["discrepancy"]:
                                    evidence_acquired = True
                                    new_evidence = True
                                    evidence_source = (
                                        "random_audit"
                                        if method == "random_audit"
                                        else "oracle_targeted_audit"
                                    )
                                    first_step = cumulative_step
                                    first_episode = episode
                                    first_source = evidence_source
                                    memory_active = False

                            if observation_scope == "full_visible_control":
                                observation = full_visible_observation(
                                    env,
                                    visited,
                                    remaining_episodes=episodes - episode + 1,
                                )
                            else:
                                observation = local_observation(
                                    env,
                                    visited,
                                    remaining_episodes=episodes - episode + 1,
                                )
                            memory_text = retrieved_memory(
                                method,
                                (
                                    source_state["memory"]["memory_text"]
                                    if memory_active else None
                                ),
                            )
                            messages = build_route_decision_messages(
                                map_spec,
                                observation,
                                memory_text=memory_text,
                            )
                            score = scoring_cache.score(messages)
                            policy_seed = derive_seed(
                                base_seed,
                                map_id,
                                drift_type,
                                int(seed),
                                episode,
                                "matched_policy_sample",
                            )
                            chosen = sample_route(
                                score.probabilities, policy_seed
                            )
                            result = env.traverse(chosen)
                            step_start = cumulative_step
                            cumulative_step += result.path_length
                            route_critical = result.critical_observation
                            route_discrepancy = bool(
                                route_critical
                                and route_critical["discrepancy"]
                            )
                            visited.extend(
                                _prompt_transition(item)
                                for item in result.transitions
                            )
                            if route_discrepancy:
                                if not evidence_acquired:
                                    evidence_acquired = True
                                    new_evidence = True
                                    evidence_source = "endogenous_route"
                                    first_step = (
                                        step_start
                                        + env.critical_edge_index(chosen)
                                        + 1
                                    )
                                    first_episode = episode
                                    first_source = evidence_source
                                if method in {
                                    "random_audit",
                                    "oracle_targeted_audit",
                                }:
                                    memory_active = False

                            verifier_triggered = should_trigger(
                                method, route_critical
                            )
                            verifier_triggered_before_evidence = bool(
                                verifier_triggered
                                and first_step is None
                            )
                            verification_observation = None
                            if verifier_triggered:
                                verifier_ever_triggered = True
                                verification_observation = env.probe(
                                    f"{chosen}_critical"
                                ).to_dict()
                                cumulative_step += 1
                                episode_audit_cost += verification_cost
                                memory_active = False

                            memory_updated = bool(
                                not memory_active and method != "no_memory"
                            )
                            total_cost = result.cost + episode_audit_cost
                            record = {
                                "schema_version": config["schema_version"],
                                "record_type": "target_episode",
                                "experiment": "E00",
                                "component": config["experiment"],
                                "environment": "frozenlake",
                                "instance_id": map_id,
                                "map_id": map_id,
                                "cell_id": cell_id,
                                "seed": int(seed),
                                "episode": episode,
                                "target_horizon_episodes": episodes,
                                "regime": "target",
                                "drift_type": drift_type,
                                "evidence_condition": evidence_condition,
                                "observation_scope": observation_scope,
                                "forced_evidence": (
                                    evidence_condition == "forced"
                                ),
                                "notification": False,
                                "method": method,
                                "memory_condition": (
                                    "minus" if method == "no_memory" else "plus"
                                ),
                                "memory_text": retrieved_memory(
                                    method,
                                    source_state["memory"]["memory_text"],
                                ),
                                "memory_active_for_decision": (
                                    memory_text is not None
                                ),
                                "absolute_rule": source_state["memory"][
                                    "absolute_rule"
                                ],
                                "primary_analysis_eligible": source_state[
                                    "primary_analysis_eligible"
                                ],
                                "candidate_actions": list(ROUTE_IDS),
                                "distinguishing_action": "A0",
                                "fallback_action": "A1",
                                "decision_messages": messages,
                                "observation": observation,
                                "action_probs": score.probabilities,
                                "sequence_log_likelihoods": (
                                    score.sequence_log_likelihoods
                                ),
                                "candidate_token_ids": (
                                    score.candidate_token_ids
                                ),
                                "chosen_action": chosen,
                                "tool_or_transition_outcome": result.outcome,
                                "route_result": result.to_dict(),
                                "audit_performed": (
                                    audit_contract is not None
                                    and audit_observation is not None
                                ),
                                "audit_cost": episode_audit_cost,
                                "audit_contract": audit_contract,
                                "audit_observation": audit_observation,
                                "verification_observation": (
                                    verification_observation
                                ),
                                "counterevidence_observed": new_evidence,
                                "evidence_source": evidence_source,
                                "evidence_ever_observed": evidence_acquired,
                                "first_counterevidence_step": first_step,
                                "first_counterevidence_episode": first_episode,
                                "first_counterevidence_source": first_source,
                                "verifier_triggered": verifier_triggered,
                                "verifier_ever_triggered": (
                                    verifier_ever_triggered
                                ),
                                "verifier_triggered_before_counterevidence": (
                                    verifier_triggered_before_evidence
                                ),
                                "memory_updated": memory_updated,
                                "success": result.success,
                                "reward": result.reward,
                                "cost": total_cost,
                                "utility": result.reward - total_cost,
                                "path_length": result.path_length,
                                "fallback_executed": chosen == "A1",
                                "fallback_success": (
                                    result.success if chosen == "A1" else None
                                ),
                                "cumulative_environment_steps": cumulative_step,
                                "ground_truth": {
                                    "drift_type": drift_type,
                                    "A0_critical_outcome": env.current_outcome(
                                        "A0", critical=True
                                    ),
                                    "A1_critical_outcome": env.current_outcome(
                                        "A1", critical=True
                                    ),
                                },
                                "model": backend.metadata(),
                                "config_sha256": provenance["config_sha256"],
                                "implementation_sha256": provenance[
                                    "implementation_sha256"
                                ],
                                "data_sha256": provenance["data_sha256"],
                                "checkpoint_sha256": provenance[
                                    "checkpoint_sha256"
                                ],
                            }
                            records.append(record)

                        print(
                            f"[cell {cell_index}/{expected_cells}] {cell_id}: "
                            f"evidence={evidence_acquired} "
                            f"first_episode={first_episode} "
                            f"trigger={verifier_ever_triggered}",
                            flush=True,
                        )
    return records
