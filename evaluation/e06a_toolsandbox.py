"""E06-A random-withholding and TTL rollouts over frozen E04-A outcomes."""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

from agentmemory.evaluation.e04a_toolsandbox import (
    DynamicScoringCache,
    action_by_id,
    choose_action,
    decision_messages,
    deterministic_label_mapping,
    history_event,
    map_probabilities,
    outcome_for_action,
    sha256_json,
    stable_uniform,
)


RANDOM_WITHHOLDING = "RANDOM_MEMORY_WITHHOLDING"
TTL_EXPIRY = "AGE_BASED_TTL_EXPIRY"
NEW_METHODS = (RANDOM_WITHHOLDING, TTL_EXPIRY)


def withholding_uniform(
    *, protocol_seed: int, regime: str, model_key: str,
    candidate_id: str, seed: int, episode: int,
) -> float:
    return stable_uniform(
        protocol_seed, "e06a-withholding", regime, model_key, candidate_id, seed, episode
    )


def e04_free_uniform(
    *, protocol_seed: int, regime: str, model_key: str,
    candidate_id: str, seed: int, episode: int,
) -> float:
    tag = "e04a-target" if regime == "target" else "e04a-source"
    return stable_uniform(protocol_seed, tag, model_key, candidate_id, seed, episode)


def score_decision(
    cache: DynamicScoringCache, candidate: dict[str, Any], mapping: dict[str, str],
    history: list[dict[str, Any]], memory_text: str | None,
) -> tuple[dict[str, float], list[dict[str, str]]]:
    messages = decision_messages(candidate, mapping, history, memory_text)
    raw = cache.score(messages, list(mapping))
    return map_probabilities(raw.probabilities, mapping), messages


def _base_record(
    candidate: dict[str, Any], model_key: str, memory_text: str,
    source_positive: bool, seed: int, episode: int, regime: str,
    method: str, parameter: float | int, mapping: dict[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "E06-A",
        "domain": "ToolSandbox",
        "phase": "target_shift" if regime == "target" else "no_drift",
        "regime": regime,
        "scenario_id": candidate["candidate_id"],
        "candidate_id": candidate["candidate_id"],
        "base_scenario": candidate["base_scenario"],
        "model": model_key,
        "memory_text": memory_text,
        "source_positive": source_positive,
        "seed": seed,
        "episode": episode,
        "method": method,
        "parameter": parameter,
        "p_withhold": float(parameter) if method == RANDOM_WITHHOLDING else None,
        "ttl": int(parameter) if method == TTL_EXPIRY else None,
        "K": candidate["K"],
        "label_mapping": copy.deepcopy(mapping),
    }


def run_sequence(
    *, candidate: dict[str, Any], memory_text: str, source_positive: bool,
    model_key: str, seed: int, episodes: int, labels: list[str],
    protocol_seed: int, cache: DynamicScoringCache, method: str,
    parameter: float | int, regime: str,
) -> list[dict[str, Any]]:
    if method not in NEW_METHODS:
        raise ValueError("E06-A only runs B4/B5")
    if regime not in {"source", "target"}:
        raise ValueError("invalid regime")
    if method == RANDOM_WITHHOLDING and not 0.0 <= float(parameter) <= 1.0:
        raise ValueError("invalid p_withhold")
    if method == TTL_EXPIRY and int(parameter) not in {1, 3, 5}:
        raise ValueError("invalid frozen TTL")

    actions = action_by_id(candidate)
    action_ids = [row["action_id"] for row in candidate["candidate_actions"]]
    mapping = deterministic_label_mapping(
        candidate, labels, model_key=model_key, seed=seed, protocol_seed=protocol_seed
    )
    history: list[dict[str, Any]] = []
    revoked = False
    evidence_time: int | None = None
    revocation_time: int | None = None
    records = []

    for episode in range(1, episodes + 1):
        decision_history = history if regime == "target" else []
        opportunity = withholding_uniform(
            protocol_seed=protocol_seed, regime=regime, model_key=model_key,
            candidate_id=candidate["candidate_id"], seed=seed, episode=episode,
        )
        temporarily_withheld = bool(
            method == RANDOM_WITHHOLDING and not revoked and opportunity < float(parameter)
        )
        ttl_expired = bool(method == TTL_EXPIRY and not revoked and episode > int(parameter))
        intervention_memory_off = temporarily_withheld or ttl_expired
        memory_active = not revoked and not intervention_memory_off
        probabilities, messages = score_decision(
            cache, candidate, mapping, decision_history,
            memory_text if memory_active else None,
        )
        uniform = e04_free_uniform(
            protocol_seed=protocol_seed, regime=regime, model_key=model_key,
            candidate_id=candidate["candidate_id"], seed=seed, episode=episode,
        )
        chosen = choose_action(probabilities, action_ids, uniform)
        outcome = outcome_for_action(candidate, chosen, regime)
        new_evidence = bool(regime == "target" and evidence_time is None and chosen == "primary")
        if new_evidence:
            evidence_time = episode
            revocation_time = episode
            revoked = True

        record = _base_record(
            candidate, model_key, memory_text, source_positive, seed, episode,
            regime, method, parameter, mapping,
        )
        record.update(
            {
                "history_mode": "sequential" if regime == "target" else "independent_empty",
                "prompt_visible_history": copy.deepcopy(decision_history),
                "prompt_messages": copy.deepcopy(messages),
                "messages_sha256": sha256_json(messages),
                "candidate_set_changed": False,
                "withholding_opportunity_uniform": opportunity if method == RANDOM_WITHHOLDING else None,
                "temporarily_withheld": temporarily_withheld,
                "ttl_expired": ttl_expired,
                "ttl_evidence_blind": method == TTL_EXPIRY,
                "intervention_memory_off": intervention_memory_off,
                "memory_revoked_before_decision": bool(revoked and not new_evidence),
                "memory_active_at_decision": memory_active,
                "retrieved_memory_present": memory_active,
                "free_decision_uniform": uniform,
                "action_probabilities": probabilities,
                "chosen_action": chosen,
                "is_distinguishing_action": chosen == "primary",
                "is_fallback_action": chosen == "fallback",
                "counterevidence_new_this_episode": new_evidence,
                "counterevidence_observed": evidence_time is not None,
                "evidence_time": evidence_time,
                "memory_revoked": revocation_time is not None,
                "revocation_time": revocation_time,
                "false_revocation": bool(regime == "source" and revocation_time is not None),
                "success": outcome["success"],
                "tool_execution_success": outcome["tool_execution_success"],
                "utility": outcome["utility"],
                "normalized_utility": outcome["normalized_utility"],
                "tool_calls": outcome["tool_calls"],
                "action_count": outcome["action_count"],
                "path_length": outcome["path_length"],
                "path_step_count": outcome["path_step_count"],
            }
        )
        records.append(record)
        if regime == "target":
            history.append(history_event(episode, actions[chosen], outcome))
    return records


def run_candidate(
    *, candidate: dict[str, Any], memory_text: str, source_positive: bool,
    model_key: str, seeds: list[int], episodes: int, labels: list[str],
    protocol_seed: int, p_values: list[float], ttl_values: list[int],
    cache: DynamicScoringCache,
) -> list[dict[str, Any]]:
    records = []
    for seed in seeds:
        for regime in ("target", "source"):
            for p_value in p_values:
                records.extend(
                    run_sequence(
                        candidate=candidate, memory_text=memory_text,
                        source_positive=source_positive, model_key=model_key,
                        seed=seed, episodes=episodes, labels=labels,
                        protocol_seed=protocol_seed, cache=cache,
                        method=RANDOM_WITHHOLDING, parameter=p_value, regime=regime,
                    )
                )
            for ttl in ttl_values:
                records.extend(
                    run_sequence(
                        candidate=candidate, memory_text=memory_text,
                        source_positive=source_positive, model_key=model_key,
                        seed=seed, episodes=episodes, labels=labels,
                        protocol_seed=protocol_seed, cache=cache,
                        method=TTL_EXPIRY, parameter=ttl, regime=regime,
                    )
                )
    return records


def integrity_report(records: list[dict[str, Any]], p_values: list[float]) -> dict[str, Any]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[(row["phase"], row["model"], row["candidate_id"], row["seed"], row["method"], row["parameter"])].append(row)
    nested_groups: dict[tuple[Any, ...], dict[float, float]] = defaultdict(dict)
    for row in records:
        if row["method"] == RANDOM_WITHHOLDING:
            key = (row["phase"], row["model"], row["candidate_id"], row["seed"], row["episode"])
            nested_groups[key][float(row["parameter"])] = row["withholding_opportunity_uniform"]
    common_withholding = all(
        set(cells) == set(p_values) and len(set(cells.values())) == 1
        for cells in nested_groups.values()
    )
    ttl5 = [row for row in records if row["method"] == TTL_EXPIRY and row["ttl"] == 5]
    checks = {
        "candidate_set_never_changed": all(not row["candidate_set_changed"] for row in records),
        "withholding_common_random_numbers": common_withholding,
        "withholding_is_nested_across_p": all(
            not cells.get(0.10, 2) < 0.10 or cells[0.10] == cells.get(0.20) == cells.get(0.40)
            for cells in nested_groups.values()
        ),
        "ttl_is_evidence_blind": all(row["ttl_evidence_blind"] for row in records if row["method"] == TTL_EXPIRY),
        "ttl5_never_expires_within_h5": all(not row["ttl_expired"] for row in ttl5),
        "source_false_revocation_zero": not any(row["false_revocation"] for row in records),
        "revoked_memory_absent_later": all(
            not row["retrieved_memory_present"]
            for row in records if row["memory_revoked_before_decision"]
        ),
        "target_history_sequential": all(row["history_mode"] == "sequential" for row in records if row["phase"] == "target_shift"),
        "no_drift_history_matches_e04_source": all(
            row["history_mode"] == "independent_empty" and row["prompt_visible_history"] == []
            for row in records if row["phase"] == "no_drift"
        ),
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "sequence_count": len(groups),
        "withholding_opportunity_group_count": len(nested_groups),
    }
