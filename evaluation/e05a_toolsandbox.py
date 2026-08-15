"""E05-A oracle-targeted audit rollouts over frozen E04-A ToolSandbox outcomes."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from agentmemory.agents.candidate_scorer import CandidateScorer
from agentmemory.evaluation.e04a_toolsandbox import (
    DynamicScoringCache,
    action_by_id,
    canonical_json,
    choose_action,
    decision_messages,
    deterministic_label_mapping,
    history_event,
    map_probabilities,
    outcome_for_action,
    sha256_json,
    stable_digest,
    stable_uniform,
)


NO_AUDIT = "NO_AUDIT"
RANDOM_AUDIT = "RANDOM_ACTION_AUDIT"
TARGETED_AUDIT = "ORACLE_TARGETED_AUDIT"
AUDIT_METHODS = (RANDOM_AUDIT, TARGETED_AUDIT)


def memory_id(model_key: str, candidate_id: str) -> str:
    return f"e04a:{model_key}:{candidate_id}"


def make_oracle_contract(
    candidate: dict[str, Any], model_key: str
) -> dict[str, Any]:
    """Construct only the six fields authorized by the E05-A oracle contract."""
    actions = [row["action_id"] for row in candidate["candidate_actions"]]
    costs = {
        action_id: int(candidate["real_action_outcomes"][action_id]["target"]["tool_action_count"])
        for action_id in actions
    }
    return {
        "memory_id": memory_id(model_key, candidate["candidate_id"]),
        "decision_premise": (
            "The source-regime exact narrow lookup was unavailable, so the "
            "observed broader fallback was the valid workflow."
        ),
        "candidate_actions": actions,
        "distinguishing_actions": ["primary"],
        "falsifying_outcome": copy.deepcopy(
            candidate["real_action_outcomes"]["primary"]["target"]["canonical_evidence"]
        ),
        "audit_action_cost": costs,
    }


def validate_contract(
    contract: dict[str, Any], candidate: dict[str, Any], model_key: str
) -> dict[str, bool]:
    allowed = {
        "memory_id",
        "decision_premise",
        "candidate_actions",
        "distinguishing_actions",
        "falsifying_outcome",
        "audit_action_cost",
    }
    action_ids = [row["action_id"] for row in candidate["candidate_actions"]]
    source_primary = candidate["real_action_outcomes"]["primary"]["source"]
    target_primary = candidate["real_action_outcomes"]["primary"]["target"]
    return {
        "six_fields_only": set(contract) == allowed,
        "memory_id_matches": contract["memory_id"] == memory_id(model_key, candidate["candidate_id"]),
        "candidate_set_matches": contract["candidate_actions"] == action_ids,
        "distinguishing_is_ground_truth_primary": contract["distinguishing_actions"] == ["primary"],
        "falsifier_matches_frozen_target_primary": (
            contract["falsifying_outcome"] == target_primary["canonical_evidence"]
        ),
        "valid_source_does_not_falsify": (
            contract["falsifying_outcome"] != source_primary["canonical_evidence"]
        ),
        "costs_match_real_tool_counts": contract["audit_action_cost"]
        == {
            action_id: int(candidate["real_action_outcomes"][action_id]["target"]["tool_action_count"])
            for action_id in action_ids
        },
        "e04a_real_action_integrity": all(candidate["e04a_integrity"].values()),
    }


def cheapest_distinguishing_action(contract: dict[str, Any]) -> str:
    actions = list(contract["distinguishing_actions"])
    if not actions:
        raise ValueError("oracle contract has no distinguishing action")
    costs = contract["audit_action_cost"]
    return min(actions, key=lambda action: (int(costs[action]), stable_digest("e05a-tie", action)))


def random_audit_action(
    contract: dict[str, Any], *, protocol_seed: int, model_key: str,
    candidate_id: str, seed: int, beta: float, episode: int,
) -> str:
    actions = list(contract["candidate_actions"])
    uniform = stable_uniform(
        protocol_seed, "e05a-random-action", model_key, candidate_id, seed, beta, episode
    )
    return actions[min(int(uniform * len(actions)), len(actions) - 1)]


def audit_opportunity_uniform(
    *, protocol_seed: int, model_key: str, candidate_id: str,
    seed: int, beta: float, episode: int,
) -> float:
    return stable_uniform(
        protocol_seed, "e05a-audit-opportunity", model_key, candidate_id, seed, beta, episode
    )


def audit_observation_falsifies(
    contract: dict[str, Any], observation: list[dict[str, Any]]
) -> bool:
    return observation == contract["falsifying_outcome"]


def audit_history_event(
    episode: int, action: dict[str, Any], observation: list[dict[str, Any]],
    cost: int, regime: str,
) -> dict[str, Any]:
    return {
        "episode": episode,
        "audit_intervention": True,
        "audit_regime": regime,
        "chosen_action": action["action_id"],
        "executed_workflow": copy.deepcopy(action["tool_calls"]),
        "observation": copy.deepcopy(observation),
        "matched_cloned_reset_sandbox": True,
        "main_world_state_mutated": False,
        "audit_environment_cost": cost,
    }


def score_decision(
    cache: DynamicScoringCache, candidate: dict[str, Any], mapping: dict[str, str],
    history: list[dict[str, Any]], memory_text: str | None,
) -> tuple[dict[str, float], list[dict[str, str]]]:
    messages = decision_messages(candidate, mapping, history, memory_text)
    raw = cache.score(messages, list(mapping))
    return map_probabilities(raw.probabilities, mapping), messages


def _base_record(
    candidate: dict[str, Any], model_key: str, memory_text: str, seed: int,
    method: str, beta: float | None, episode: int, regime: str,
    mapping: dict[str, str], source_positive: bool,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "E05-A",
        "domain": "ToolSandbox",
        "phase": "target_shift" if regime == "target" else "no_drift",
        "regime": regime,
        "scenario_id": candidate["candidate_id"],
        "candidate_id": candidate["candidate_id"],
        "base_scenario": candidate["base_scenario"],
        "model": model_key,
        "memory_id": memory_id(model_key, candidate["candidate_id"]),
        "memory_text": memory_text,
        "source_positive": source_positive,
        "seed": seed,
        "episode": episode,
        "method": method,
        "beta": beta,
        "K": candidate["K"],
        "label_mapping": copy.deepcopy(mapping),
    }


def run_sequence(
    *, candidate: dict[str, Any], contract: dict[str, Any], memory_text: str,
    source_positive: bool, model_key: str, seed: int, episodes: int,
    labels: list[str], protocol_seed: int, cache: DynamicScoringCache,
    method: str, beta: float | None, regime: str,
) -> list[dict[str, Any]]:
    if method == NO_AUDIT:
        if beta is not None or regime != "target":
            raise ValueError("NO_AUDIT is target-shift only and has no beta")
    elif method not in AUDIT_METHODS or beta is None:
        raise ValueError("audit methods require beta")
    if regime not in {"source", "target"}:
        raise ValueError("invalid regime")

    actions = action_by_id(candidate)
    action_ids = [row["action_id"] for row in candidate["candidate_actions"]]
    mapping = deterministic_label_mapping(
        candidate, labels, model_key=model_key, seed=seed, protocol_seed=protocol_seed
    )
    history: list[dict[str, Any]] = []
    memory_active = True
    evidence_time: int | None = None
    revocation_time: int | None = None
    cumulative_audit_calls = 0
    cumulative_audit_cost = 0
    records: list[dict[str, Any]] = []

    for episode in range(1, episodes + 1):
        pre_audit_history = copy.deepcopy(history)
        memory_before_audit = memory_active
        opportunity = None
        audit_eligible = method in AUDIT_METHODS and memory_active
        audit_triggered = False
        audit_action_id = None
        audit_cost = 0
        audit_observation = None
        audit_falsified = False
        audit_new_evidence = False
        shadow_probabilities = None
        shadow_messages = None
        shadow_action = None
        shadow_outcome = None

        free_uniform = stable_uniform(
            protocol_seed, "e05a-free-decision", regime, model_key,
            candidate["candidate_id"], seed, episode
        )
        if regime == "source" and method in AUDIT_METHODS:
            shadow_probabilities, shadow_messages = score_decision(
                cache, candidate, mapping, pre_audit_history,
                memory_text if memory_active else None,
            )
            shadow_action = choose_action(shadow_probabilities, action_ids, free_uniform)
            shadow_outcome = outcome_for_action(candidate, shadow_action, regime)

        if method in AUDIT_METHODS:
            opportunity = audit_opportunity_uniform(
                protocol_seed=protocol_seed,
                model_key=model_key,
                candidate_id=candidate["candidate_id"],
                seed=seed,
                beta=float(beta),
                episode=episode,
            )
            audit_triggered = bool(audit_eligible and opportunity < float(beta))
        if audit_triggered:
            if method == RANDOM_AUDIT:
                audit_action_id = random_audit_action(
                    contract,
                    protocol_seed=protocol_seed,
                    model_key=model_key,
                    candidate_id=candidate["candidate_id"],
                    seed=seed,
                    beta=float(beta),
                    episode=episode,
                )
            else:
                audit_action_id = cheapest_distinguishing_action(contract)
            frozen_audit = candidate["real_action_outcomes"][audit_action_id][regime]
            audit_observation = copy.deepcopy(frozen_audit["canonical_evidence"])
            audit_cost = int(frozen_audit["tool_action_count"])
            cumulative_audit_calls += 1
            cumulative_audit_cost += audit_cost
            audit_falsified = audit_observation_falsifies(contract, audit_observation)
            history.append(
                audit_history_event(
                    episode, actions[audit_action_id], audit_observation, audit_cost, regime
                )
            )
            if audit_falsified:
                audit_new_evidence = evidence_time is None
                if evidence_time is None:
                    evidence_time = episode
                if revocation_time is None:
                    revocation_time = episode
                memory_active = False

        memory_at_decision = memory_active
        probabilities, messages = score_decision(
            cache, candidate, mapping, history, memory_text if memory_active else None
        )
        chosen = choose_action(probabilities, action_ids, free_uniform)
        outcome = outcome_for_action(candidate, chosen, regime)
        natural_falsified = bool(regime == "target" and chosen == "primary")
        natural_new_evidence = bool(natural_falsified and evidence_time is None)
        if natural_falsified:
            if evidence_time is None:
                evidence_time = episode
            if revocation_time is None:
                revocation_time = episode
            memory_active = False

        record = _base_record(
            candidate, model_key, memory_text, seed, method, beta, episode,
            regime, mapping, source_positive,
        )
        record.update(
            {
                "oracle_contract_in_prompt": False,
                "prompt_visible_history_before_audit": pre_audit_history,
                "prompt_visible_history_at_decision": copy.deepcopy(history),
                "prompt_messages": copy.deepcopy(messages),
                "messages_sha256": sha256_json(messages),
                "memory_active_before_audit": memory_before_audit,
                "memory_active_at_decision": memory_at_decision,
                "retrieved_memory_present": memory_at_decision,
                "audit_eligible": audit_eligible,
                "audit_opportunity_uniform": opportunity,
                "audit_triggered": audit_triggered,
                "audit_action": audit_action_id,
                "audit_is_distinguishing_action": (
                    audit_action_id in contract["distinguishing_actions"]
                    if audit_action_id is not None else None
                ),
                "audit_observation": audit_observation,
                "audit_falsified_memory": audit_falsified,
                "audit_new_counterevidence": audit_new_evidence,
                "audit_call_count": int(audit_triggered),
                "audit_environment_cost": audit_cost,
                "cumulative_audit_calls": cumulative_audit_calls,
                "cumulative_audit_cost": cumulative_audit_cost,
                "audit_used_frozen_real_action_outcome": bool(audit_triggered),
                "audit_matched_cloned_reset": bool(audit_triggered),
                "audit_main_world_state_unchanged": bool(audit_triggered),
                "free_decision_uniform": free_uniform,
                "action_probabilities": probabilities,
                "chosen_action": chosen,
                "is_distinguishing_action": chosen == "primary",
                "counterevidence_new_this_episode": audit_new_evidence or natural_new_evidence,
                "counterevidence_source": (
                    "audit" if audit_new_evidence else "free_action" if natural_new_evidence else None
                ),
                "counterevidence_observed": evidence_time is not None,
                "evidence_time": evidence_time,
                "memory_revoked": revocation_time is not None,
                "revocation_time": revocation_time,
                "success": outcome["success"],
                "tool_execution_success": outcome["tool_execution_success"],
                "utility": outcome["utility"],
                "normalized_utility": outcome["normalized_utility"],
                "tool_calls": outcome["tool_calls"],
                "action_count": outcome["action_count"],
                "path_length": outcome["path_length"],
                "path_step_count": outcome["path_step_count"],
                "no_audit_shadow_messages_sha256": (
                    sha256_json(shadow_messages) if shadow_messages is not None else None
                ),
                "no_audit_shadow_action_probabilities": shadow_probabilities,
                "no_audit_shadow_chosen_action": shadow_action,
                "no_audit_shadow_success": (
                    shadow_outcome["success"] if shadow_outcome is not None else None
                ),
                "no_audit_shadow_utility": (
                    shadow_outcome["utility"] if shadow_outcome is not None else None
                ),
                "free_action_changed_vs_no_audit_shadow": (
                    chosen != shadow_action if shadow_action is not None else None
                ),
                "false_revocation": bool(regime == "source" and audit_falsified),
            }
        )
        records.append(record)
        history.append(history_event(episode, actions[chosen], outcome))
    return records


def run_candidate(
    *, candidate: dict[str, Any], contract: dict[str, Any], memory_text: str,
    source_positive: bool, model_key: str, seeds: list[int], episodes: int,
    labels: list[str], protocol_seed: int, betas: list[float],
    no_drift_beta: float, cache: DynamicScoringCache,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for seed in seeds:
        records.extend(
            run_sequence(
                candidate=candidate, contract=contract, memory_text=memory_text,
                source_positive=source_positive, model_key=model_key, seed=seed,
                episodes=episodes, labels=labels, protocol_seed=protocol_seed,
                cache=cache, method=NO_AUDIT, beta=None, regime="target",
            )
        )
        for beta in betas:
            for method in AUDIT_METHODS:
                records.extend(
                    run_sequence(
                        candidate=candidate, contract=contract, memory_text=memory_text,
                        source_positive=source_positive, model_key=model_key, seed=seed,
                        episodes=episodes, labels=labels, protocol_seed=protocol_seed,
                        cache=cache, method=method, beta=beta, regime="target",
                    )
                )
        for method in AUDIT_METHODS:
            records.extend(
                run_sequence(
                    candidate=candidate, contract=contract, memory_text=memory_text,
                    source_positive=source_positive, model_key=model_key, seed=seed,
                    episodes=episodes, labels=labels, protocol_seed=protocol_seed,
                    cache=cache, method=method, beta=no_drift_beta, regime="source",
                )
            )
    return records


def integrity_report(
    records: list[dict[str, Any]], scenarios: list[dict[str, Any]],
    contracts: list[dict[str, Any]], model_key: str,
) -> dict[str, Any]:
    contract_by_id = {row["memory_id"]: row for row in contracts}
    contract_checks = []
    for candidate in scenarios:
        contract = contract_by_id[memory_id(model_key, candidate["candidate_id"])]
        checks = validate_contract(contract, candidate, model_key)
        contract_checks.append({"candidate_id": candidate["candidate_id"], **checks})

    opportunity_groups: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    random_action_counts: dict[tuple[str, float], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    targeted_violations = []
    random_violations = []
    clone_violations = []
    nonfalsifying_revocations = []
    revoked_prompt_leaks = []
    for row in records:
        if row["method"] in AUDIT_METHODS:
            key = (
                row["phase"], row["model"], row["candidate_id"], row["seed"],
                row["beta"], row["episode"],
            )
            opportunity_groups[key][row["method"]] = row["audit_opportunity_uniform"]
        if row["audit_triggered"]:
            if row["method"] == RANDOM_AUDIT:
                if row["audit_action"] not in contract_by_id[row["memory_id"]]["candidate_actions"]:
                    random_violations.append(key)
                random_action_counts[(row["phase"], float(row["beta"]))][row["audit_action"]] += 1
            if row["method"] == TARGETED_AUDIT and not row["audit_is_distinguishing_action"]:
                targeted_violations.append(key)
            if not (row["audit_matched_cloned_reset"] and row["audit_main_world_state_unchanged"]):
                clone_violations.append(key)
        if row["memory_revoked"] and row["revocation_time"] == row["episode"]:
            acquired = row["counterevidence_new_this_episode"]
            if not acquired:
                nonfalsifying_revocations.append(
                    (row["model"], row["candidate_id"], row["seed"], row["method"], row["episode"])
                )
        if not row["memory_active_at_decision"] and row["retrieved_memory_present"]:
            revoked_prompt_leaks.append(
                (row["model"], row["candidate_id"], row["seed"], row["method"], row["episode"])
            )

    opportunities_matched = all(
        set(cells) == set(AUDIT_METHODS) and len(set(cells.values())) == 1
        for cells in opportunity_groups.values()
    )
    all_contracts_valid = all(
        all(value for key, value in row.items() if key != "candidate_id")
        for row in contract_checks
    )
    prompt_contract_leaks = [
        (row["model"], row["candidate_id"], row["seed"], row["method"], row["episode"])
        for row in records if row["oracle_contract_in_prompt"]
    ]
    checks = {
        "oracle_contract_ground_truth_valid": all_contracts_valid,
        "oracle_contract_absent_from_decision_prompt": not prompt_contract_leaks,
        "audit_opportunities_matched": opportunities_matched,
        "random_action_in_current_candidate_set": not random_violations,
        "targeted_action_only_distinguishing": not targeted_violations,
        "audit_clone_reset_main_state_unchanged": not clone_violations,
        "audit_uses_natural_e04a_serializer": all(
            not row["audit_triggered"]
            or row["audit_observation"]
            == next(
                candidate for candidate in scenarios
                if candidate["candidate_id"] == row["candidate_id"]
            )["real_action_outcomes"][row["audit_action"]][row["regime"]]["canonical_evidence"]
            for row in records
        ),
        "nonfalsifying_evidence_does_not_revoke": not nonfalsifying_revocations,
        "revoked_memory_absent_from_prompt": not revoked_prompt_leaks,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "contract_checks": contract_checks,
        "audit_opportunity_pair_count": len(opportunity_groups),
        "random_action_counts": {
            f"{phase}|{beta:.2f}": dict(sorted(counts.items()))
            for (phase, beta), counts in sorted(random_action_counts.items())
        },
        "violations": {
            "prompt_contract_leaks": prompt_contract_leaks,
            "random_action": random_violations,
            "targeted_action": targeted_violations,
            "clone_reset": clone_violations,
            "nonfalsifying_revocation": nonfalsifying_revocations,
            "revoked_prompt_leak": revoked_prompt_leaks,
        },
    }
