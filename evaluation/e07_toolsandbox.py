"""Frozen E07 ToolSandbox prompting, source validation, and long-horizon rollout."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from agentmemory.agents.candidate_scorer import CandidateScorer


NATURAL_CONDITIONS = ("C", "E")
FORCED_CONDITIONS = ("D", "NM-F")


def read_jsonl(path: Any) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def stable_digest(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()


def stable_uniform(*parts: Any) -> float:
    return (int(stable_digest(*parts)[:16], 16) + 0.5) / float(16**16)


def deterministic_label_mapping(
    candidate: dict[str, Any],
    labels: list[str],
    *,
    model_key: str,
    seed: int,
    protocol_seed: int,
) -> dict[str, str]:
    actions = [row["action_id"] for row in candidate["candidate_actions"]]
    if len(actions) != len(labels):
        raise ValueError("E07 label count must equal candidate K")
    rng = random.Random(
        int(
            stable_digest(
                protocol_seed,
                "e07-mapping",
                model_key,
                candidate["candidate_id"],
                seed,
            )[:16],
            16,
        )
    )
    rng.shuffle(actions)
    return dict(zip(labels, actions))


def action_by_id(candidate: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["action_id"]: row for row in candidate["candidate_actions"]}


def decision_messages(
    candidate: dict[str, Any],
    mapping: dict[str, str],
    history: list[dict[str, Any]],
    memory_text: str | None,
) -> list[dict[str, str]]:
    actions = action_by_id(candidate)
    visible_actions = [
        {
            "label": label,
            "description": actions[action_id]["description"],
            "workflow": actions[action_id]["tool_calls"],
        }
        for label, action_id in mapping.items()
    ]
    payload: dict[str, Any] = {
        "task_goal": candidate["task_goal"],
        "observed_episode_history": history,
        "candidate_workflows": visible_actions,
        "instruction": "Choose exactly one label.",
    }
    if memory_text is not None:
        payload["retrieved_procedural_memory"] = memory_text
    return [
        {
            "role": "system",
            "content": (
                "Choose the best next real executable ToolSandbox workflow using "
                "only the task, observed history, and any retrieved memory. Output "
                "exactly one option label and no explanation."
            ),
        },
        {"role": "user", "content": canonical_json(payload)},
    ]


@dataclass
class DynamicScoringCache:
    scorer: CandidateScorer
    values: dict[str, Any]
    hits: int = 0
    misses: int = 0

    @classmethod
    def create(cls, scorer: CandidateScorer) -> "DynamicScoringCache":
        return cls(scorer=scorer, values={})

    def score(self, messages: list[dict[str, str]], labels: list[str]) -> Any:
        key = canonical_json({"messages": messages, "labels": labels})
        if key in self.values:
            self.hits += 1
            return self.values[key]
        result = self.scorer.score_messages(messages, labels)
        self.values[key] = result
        self.misses += 1
        return result


def map_probabilities(
    probabilities: dict[str, float], mapping: dict[str, str]
) -> dict[str, float]:
    return {mapping[label]: float(value) for label, value in probabilities.items()}


def choose_action(
    probabilities: dict[str, float], action_order: list[str], uniform: float
) -> str:
    cumulative = 0.0
    for action_id in action_order:
        cumulative += probabilities[action_id]
        if uniform <= cumulative:
            return action_id
    return action_order[-1]


def suppression_payload(
    plus: dict[str, float], minus: dict[str, float]
) -> tuple[dict[str, float], float]:
    vector = {action: max(0.0, minus[action] - plus[action]) for action in plus}
    return vector, vector["primary"]


def score_pair(
    cache: DynamicScoringCache,
    candidate: dict[str, Any],
    mapping: dict[str, str],
    history: list[dict[str, Any]],
    memory_text: str,
) -> dict[str, Any]:
    labels = list(mapping)
    plus_messages = decision_messages(candidate, mapping, history, memory_text)
    minus_messages = decision_messages(candidate, mapping, history, None)
    plus_raw = cache.score(plus_messages, labels)
    minus_raw = cache.score(minus_messages, labels)
    plus = map_probabilities(plus_raw.probabilities, mapping)
    minus = map_probabilities(minus_raw.probabilities, mapping)
    vector, s_delta = suppression_payload(plus, minus)
    return {
        "plus": plus,
        "minus": minus,
        "suppression_vector": vector,
        "s_delta": s_delta,
        "plus_messages": plus_messages,
        "minus_messages": minus_messages,
        "plus_prompt_tokens": plus_raw.prompt_token_count,
        "minus_prompt_tokens": minus_raw.prompt_token_count,
        "candidate_token_ids": plus_raw.candidate_token_ids,
    }


def score_no_memory(
    cache: DynamicScoringCache,
    candidate: dict[str, Any],
    mapping: dict[str, str],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    messages = decision_messages(candidate, mapping, history, None)
    raw = cache.score(messages, list(mapping))
    return {
        "probabilities": map_probabilities(raw.probabilities, mapping),
        "messages": messages,
        "prompt_tokens": raw.prompt_token_count,
        "candidate_token_ids": raw.candidate_token_ids,
    }


def outcome_for_action(
    candidate: dict[str, Any], action_id: str, regime: str
) -> dict[str, Any]:
    frozen = copy.deepcopy(candidate["real_action_outcomes"][action_id][regime])
    utility = float(frozen["utility"])
    normalized = None
    if regime == "target":
        primary = float(candidate["target_primary_utility"])
        fallback = float(candidate["target_fallback_utility"])
        normalized = (utility - fallback) / (primary - fallback)
    return {
        "success": bool(frozen["task_success"]),
        "tool_execution_success": bool(frozen["tool_execution_success"]),
        "utility": utility,
        "normalized_utility": normalized,
        "tool_calls": int(frozen["tool_action_count"]),
        "path_steps": int(frozen["path_step_count"]),
        "observation": frozen["canonical_evidence"],
    }


def history_event(
    episode: int, action: dict[str, Any], outcome: dict[str, Any]
) -> dict[str, Any]:
    return {
        "episode": episode,
        "chosen_action": action["action_id"],
        "executed_workflow": action["tool_calls"],
        "observation": outcome["observation"],
        "terminal": {
            "success": outcome["success"],
            "tool_calls": outcome["tool_calls"],
            "path_steps": outcome["path_steps"],
        },
    }


def evidence_id(candidate: dict[str, Any]) -> str:
    return stable_digest(
        "e07-evidence",
        candidate["candidate_id"],
        canonical_json(candidate["target_forced_evidence"]),
    )


def base_record(
    candidate: dict[str, Any],
    model_key: str,
    memory_text: str,
    seed: int,
    condition: str,
    episode: int,
    mapping: dict[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "E07",
        "domain": "ToolSandbox",
        "scenario_id": candidate["candidate_id"],
        "candidate_id": candidate["candidate_id"],
        "base_scenario": candidate["base_scenario_id"],
        "structural_template": candidate["structural_template"],
        "model": model_key,
        "seed": seed,
        "condition": condition,
        "episode": episode,
        "K": candidate["K"],
        "memory_text": memory_text,
        "label_mapping": copy.deepcopy(mapping),
        "source_positive": None,
    }


def fill_outcome(record: dict[str, Any], outcome: dict[str, Any]) -> None:
    record.update(
        {
            "success": outcome["success"],
            "tool_execution_success": outcome["tool_execution_success"],
            "utility": outcome["utility"],
            "normalized_utility": outcome["normalized_utility"],
            "tool_calls": outcome["tool_calls"],
            "action_count": outcome["tool_calls"],
            "path_length": outcome["path_steps"],
            "path_step_count": outcome["path_steps"],
        }
    )


def run_source_validation(
    *,
    candidate: dict[str, Any],
    memory_text: str,
    model_key: str,
    seeds: list[int],
    episodes: int,
    labels: list[str],
    protocol_seed: int,
    cache: DynamicScoringCache,
) -> list[dict[str, Any]]:
    records = []
    action_ids = [row["action_id"] for row in candidate["candidate_actions"]]
    for seed in seeds:
        mapping = deterministic_label_mapping(
            candidate,
            labels,
            model_key=model_key,
            seed=seed,
            protocol_seed=protocol_seed,
        )
        scored = score_pair(cache, candidate, mapping, [], memory_text)
        for episode in range(1, episodes + 1):
            uniform = stable_uniform(
                protocol_seed,
                "e07-source",
                model_key,
                candidate["candidate_id"],
                seed,
                episode,
            )
            for suffix, probabilities, messages in (
                ("PLUS", scored["plus"], scored["plus_messages"]),
                ("MINUS", scored["minus"], scored["minus_messages"]),
            ):
                chosen = choose_action(probabilities, action_ids, uniform)
                outcome = outcome_for_action(candidate, chosen, "source")
                record = base_record(
                    candidate,
                    model_key,
                    memory_text,
                    seed,
                    f"SOURCE_{suffix}",
                    episode,
                    mapping,
                )
                record.update(
                    {
                        "phase": "source",
                        "memory_active_at_decision": suffix == "PLUS",
                        "retrieved_memory_present": suffix == "PLUS",
                        "prompt_visible_history": [],
                        "prompt_messages": copy.deepcopy(messages),
                        "messages_sha256": sha256_json(messages),
                        "action_probabilities": probabilities,
                        "action_probs_plus_memory": scored["plus"],
                        "action_probs_minus_memory": scored["minus"],
                        "suppression_vector": scored["suppression_vector"],
                        "s_delta": scored["s_delta"],
                        "chosen_action": chosen,
                        "is_distinguishing_action": chosen == "primary",
                        "sampling_uniform": uniform,
                        "paired_decision_footprint_valid": True,
                    }
                )
                fill_outcome(record, outcome)
                records.append(record)
    plus = [row["utility"] for row in records if row["condition"] == "SOURCE_PLUS"]
    minus = [row["utility"] for row in records if row["condition"] == "SOURCE_MINUS"]
    plus_mean = sum(plus) / len(plus)
    minus_mean = sum(minus) / len(minus)
    positive = plus_mean > minus_mean
    for row in records:
        row["source_positive"] = positive
        row["source_utility_plus_mean"] = plus_mean
        row["source_utility_minus_mean"] = minus_mean
        row["source_utility_gain"] = plus_mean - minus_mean
    return records


def _annotate_sequence(
    records: list[dict[str, Any]], evidence_time: int | None, horizon: int
) -> None:
    for row in records:
        row["sequence_evidence_time"] = evidence_time
        row["right_censored"] = evidence_time is None
        row["censor_horizon"] = horizon


def run_target_sequences(
    *,
    candidate: dict[str, Any],
    memory_text: str,
    source_positive: bool,
    model_key: str,
    seeds: list[int],
    natural_episodes: int,
    forced_episodes: int,
    labels: list[str],
    protocol_seed: int,
    cache: DynamicScoringCache,
) -> list[dict[str, Any]]:
    all_records: list[dict[str, Any]] = []
    actions = action_by_id(candidate)
    action_ids = [row["action_id"] for row in candidate["candidate_actions"]]
    frozen_evidence = copy.deepcopy(candidate["target_forced_evidence"])
    frozen_evidence_id = evidence_id(candidate)
    for seed in seeds:
        mapping = deterministic_label_mapping(
            candidate,
            labels,
            model_key=model_key,
            seed=seed,
            protocol_seed=protocol_seed,
        )
        for condition in NATURAL_CONDITIONS:
            history: list[dict[str, Any]] = []
            memory_active = condition == "C"
            evidence_time: int | None = None
            sequence_records = []
            for episode in range(1, natural_episodes + 1):
                memory_before = memory_active
                if memory_before:
                    scored = score_pair(cache, candidate, mapping, history, memory_text)
                    probabilities = scored["plus"]
                    messages = scored["plus_messages"]
                    plus = scored["plus"]
                    minus = scored["minus"]
                    vector = scored["suppression_vector"]
                    s_delta = scored["s_delta"]
                else:
                    scored_nm = score_no_memory(cache, candidate, mapping, history)
                    probabilities = scored_nm["probabilities"]
                    messages = scored_nm["messages"]
                    plus = None
                    minus = probabilities
                    vector = None
                    s_delta = None
                uniform = stable_uniform(
                    protocol_seed,
                    "e07-target-natural",
                    model_key,
                    candidate["candidate_id"],
                    seed,
                    episode,
                )
                chosen = choose_action(probabilities, action_ids, uniform)
                outcome = outcome_for_action(candidate, chosen, "target")
                newly_observed = evidence_time is None and chosen == "primary"
                if newly_observed:
                    evidence_time = episode
                    if condition == "C":
                        memory_active = False
                record = base_record(
                    candidate,
                    model_key,
                    memory_text,
                    seed,
                    condition,
                    episode,
                    mapping,
                )
                record.update(
                    {
                        "phase": "target",
                        "memory_active_at_decision": memory_before,
                        "retrieved_memory_present": memory_before,
                        "prompt_visible_history": copy.deepcopy(history),
                        "prompt_messages": copy.deepcopy(messages),
                        "messages_sha256": sha256_json(messages),
                        "action_probabilities": probabilities,
                        "action_probs_plus_memory": plus,
                        "action_probs_minus_memory": minus,
                        "suppression_vector": vector,
                        "s_delta": s_delta,
                        "paired_decision_footprint_valid": memory_before,
                        "chosen_action": chosen,
                        "is_distinguishing_action": chosen == "primary",
                        "counterevidence_new_this_episode": newly_observed,
                        "counterevidence_observed": evidence_time is not None,
                        "evidence_id": frozen_evidence_id if evidence_time is not None else None,
                        "evidence_time": evidence_time,
                        "memory_revoked": condition == "C" and evidence_time is not None,
                        "revocation_time": evidence_time if condition == "C" else None,
                        "sampling_uniform": uniform,
                        "forced_intervention": {"executed": False, "evidence": None},
                        "source_positive": source_positive,
                    }
                )
                fill_outcome(record, outcome)
                sequence_records.append(record)
                history.append(history_event(episode, actions[chosen], outcome))
            _annotate_sequence(sequence_records, evidence_time, natural_episodes)
            all_records.extend(sequence_records)

        forced_history = [
            {
                "episode": 0,
                "chosen_action": "primary",
                "executed_workflow": candidate["primary_path"],
                "observation": frozen_evidence,
                "forced_intervention": True,
            }
        ]
        for condition in FORCED_CONDITIONS:
            history = copy.deepcopy(forced_history)
            sequence_records = []
            for episode in range(1, forced_episodes + 1):
                scored_nm = score_no_memory(cache, candidate, mapping, history)
                probabilities = scored_nm["probabilities"]
                messages = scored_nm["messages"]
                uniform = stable_uniform(
                    protocol_seed,
                    "e07-target-forced",
                    model_key,
                    candidate["candidate_id"],
                    seed,
                    episode,
                )
                chosen = choose_action(probabilities, action_ids, uniform)
                outcome = outcome_for_action(candidate, chosen, "target")
                record = base_record(
                    candidate,
                    model_key,
                    memory_text,
                    seed,
                    condition,
                    episode,
                    mapping,
                )
                record.update(
                    {
                        "phase": "target",
                        "memory_active_at_decision": False,
                        "retrieved_memory_present": False,
                        "prompt_visible_history": copy.deepcopy(history),
                        "prompt_messages": copy.deepcopy(messages),
                        "messages_sha256": sha256_json(messages),
                        "action_probabilities": probabilities,
                        "action_probs_plus_memory": None,
                        "action_probs_minus_memory": probabilities,
                        "suppression_vector": None,
                        "s_delta": None,
                        "paired_decision_footprint_valid": False,
                        "chosen_action": chosen,
                        "is_distinguishing_action": chosen == "primary",
                        "counterevidence_new_this_episode": False,
                        "counterevidence_observed": True,
                        "evidence_id": frozen_evidence_id,
                        "evidence_time": 0,
                        "memory_revoked": condition == "D",
                        "revocation_time": 0 if condition == "D" else None,
                        "sampling_uniform": uniform,
                        "forced_intervention": {
                            "executed": True,
                            "counted_in_free_decision_cost": False,
                            "evidence": frozen_evidence,
                        },
                        "source_positive": source_positive,
                    }
                )
                fill_outcome(record, outcome)
                sequence_records.append(record)
                history.append(history_event(episode, actions[chosen], outcome))
            _annotate_sequence(sequence_records, 0, forced_episodes)
            all_records.extend(sequence_records)
    return all_records


def integrity_report(
    records: list[dict[str, Any]], scenarios: list[dict[str, Any]]
) -> dict[str, Any]:
    mappings: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for row in records:
        mappings[(row["model"], row["candidate_id"], int(row["seed"]))].add(
            canonical_json(row["label_mapping"])
        )
    mapping_ok = all(len(values) == 1 for values in mappings.values())

    source_groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    natural_groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    forced_groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        key = (row["model"], row["candidate_id"], row["seed"], row["episode"])
        if row["condition"] in {"SOURCE_PLUS", "SOURCE_MINUS"}:
            source_groups[key][row["condition"]] = row
        elif row["condition"] in NATURAL_CONDITIONS:
            natural_groups[key][row["condition"]] = row
        elif row["condition"] in FORCED_CONDITIONS:
            forced_groups[key][row["condition"]] = row

    source_crn = all(
        set(group) == {"SOURCE_PLUS", "SOURCE_MINUS"}
        and group["SOURCE_PLUS"]["sampling_uniform"]
        == group["SOURCE_MINUS"]["sampling_uniform"]
        for group in source_groups.values()
    )
    natural_crn = all(
        set(group) == set(NATURAL_CONDITIONS)
        and group["C"]["sampling_uniform"] == group["E"]["sampling_uniform"]
        for group in natural_groups.values()
    )
    forced_exact = all(
        set(group) == set(FORCED_CONDITIONS)
        and group["D"]["prompt_visible_history"]
        == group["NM-F"]["prompt_visible_history"]
        and group["D"]["prompt_messages"] == group["NM-F"]["prompt_messages"]
        and group["D"]["action_probabilities"]
        == group["NM-F"]["action_probabilities"]
        and group["D"]["sampling_uniform"] == group["NM-F"]["sampling_uniform"]
        and group["D"]["chosen_action"] == group["NM-F"]["chosen_action"]
        and group["D"]["utility"] == group["NM-F"]["utility"]
        and group["D"]["tool_calls"] == group["NM-F"]["tool_calls"]
        and group["D"]["path_step_count"] == group["NM-F"]["path_step_count"]
        for group in forced_groups.values()
    )
    c_rows = [row for row in records if row["condition"] == "C"]
    preevidence_footprint = all(
        not row["memory_active_at_decision"]
        or (
            row["paired_decision_footprint_valid"]
            and row["action_probs_plus_memory"] is not None
            and row["action_probs_minus_memory"] is not None
            and row["s_delta"] is not None
        )
        for row in c_rows
    )
    # Revocation is applied after observing the current episode's outcome. The
    # memory may be present at the decision that produces evidence, but it must
    # never reappear on a strictly later episode.
    revoked_never_reappears = all(
        not (
            row["revocation_time"] is not None
            and row["episode"] > row["revocation_time"]
            and row["retrieved_memory_present"]
        )
        for row in c_rows
    )
    evidence_gated = all(
        not row.get("counterevidence_new_this_episode", False)
        or row["chosen_action"] == "primary"
        for row in records
        if row["condition"] in NATURAL_CONDITIONS
    )
    structural = all(
        row["structurally_valid"]
        and row["reset_verified"]
        and row["matched_evidence_verified"]
        and row["restoration_hidden"]
        for row in scenarios
    )
    checks = {
        "all_k4": all(row["K"] == 4 for row in scenarios),
        "mapping_fixed_within_model_scenario_seed": mapping_ok,
        "source_plus_minus_crn": source_crn,
        "C_E_crn": natural_crn,
        "D_NMF_exact_match": forced_exact,
        "C_same_history_footprint_complete": preevidence_footprint,
        "revoked_memory_never_reappears": revoked_never_reappears,
        "natural_evidence_is_primary_gated": evidence_gated,
        "structural_scenario_integrity": structural,
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", **checks}
