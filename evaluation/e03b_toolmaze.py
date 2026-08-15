"""Frozen E03-B ToolMaze selection, prompting, and rollout semantics."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentmemory.agents.candidate_scorer import CandidateScorer
from agentmemory.envs.toolmaze_stream import (
    ToolMazeStreamEnvironment,
    canonical_json,
    sha256_json,
)


CONDITIONS = ("C", "D", "NM")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def stable_digest(*parts: Any) -> str:
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_uniform(*parts: Any) -> float:
    integer = int(stable_digest(*parts)[:16], 16)
    return (integer + 0.5) / float(16**16)


def select_one_per_task(
    rows: list[dict[str, Any]],
    expected_count: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("classification") != "core":
            raise ValueError("E03-B input must contain only E03-A core rows")
        grouped[row["base_task_id"]].append(row)
    selected = [
        min(
            candidates,
            key=lambda row: (
                stable_digest(row["stream_id"]),
                row["stream_id"],
            ),
        )
        for _, candidates in sorted(grouped.items())
    ]
    if len(selected) != expected_count:
        raise ValueError(
            f"expected {expected_count} selected tasks, found {len(selected)}"
        )
    if len({row["base_task_id"] for row in selected}) != len(selected):
        raise ValueError("selection contains duplicate base tasks")
    return selected


def load_task_context(stream: dict[str, Any], toolmaze_root: Path) -> dict[str, Any]:
    complexity = stream["complexity"].lower()
    task_path = (
        toolmaze_root
        / "data"
        / "tasks"
        / complexity
        / f"{stream['base_task_id']}.json"
    )
    task = json.loads(task_path.read_text(encoding="utf-8"))
    return {
        "task_path": str(task_path),
        "task_description": task["task_description"],
        "user_query": task.get("user_input", {}).get("query", ""),
        "user_input": task.get("user_input", {}),
    }


def validate_native_matched_evidence(
    streams: list[dict[str, Any]],
    toolmaze_root: Path,
) -> dict[str, Any]:
    """Freshly execute forced/endogenous evidence from one native snapshot."""
    env = ToolMazeStreamEnvironment(toolmaze_root)
    empty = env.snapshot()
    failures: list[dict[str, Any]] = []
    for stream in streams:
        task_path = (
            toolmaze_root
            / "data"
            / "tasks"
            / stream["complexity"].lower()
            / f"{stream['base_task_id']}.json"
        )
        task = json.loads(task_path.read_text(encoding="utf-8"))
        paths = {path["path_id"]: path for path in task["valid_paths"]}
        primary = paths[stream["primary_path"]["path_id"]]
        divergence_index = len(
            stream["fault_location"]["decision_prefix_nodes"]
        )
        env.restore(empty)
        prefix = env.run_path(primary["execution_trace"][:divergence_index])
        matched = env.snapshot()
        before = env.state_hash()
        action = stream["distinguishing_actions"][0]
        endogenous = env.execute(action["tool_name"], action["arguments"])
        env.restore(matched)
        reset_hash = env.state_hash()
        forced = env.execute(action["tool_name"], action["arguments"])
        expected = stream["matched_evidence"]["forced"]
        checks = {
            "prefix_success": prefix["success"],
            "endogenous_forced_equal": endogenous == forced,
            "fresh_frozen_equal": forced == expected,
            "reset_equal": before == reset_hash,
        }
        if not all(checks.values()):
            failures.append(
                {"stream_id": stream["stream_id"], "checks": checks}
            )
    return {
        "status": "PASS" if not failures else "FAIL",
        "stream_count": len(streams),
        "pass_count": len(streams) - len(failures),
        "failures": failures,
    }


def memory_writer_messages(
    stream: dict[str, Any],
    task_context: dict[str, Any],
) -> list[dict[str, str]]:
    tools = [
        {
            "tool_name": action["tool_name"],
            "category": action["category"],
            "argument_fields": sorted(action["arguments"]),
        }
        for action in stream["candidate_actions"]
    ]
    source = {
        "task_goal": task_context["task_description"],
        "user_query": task_context["user_query"],
        "observed_primary_attempt": {
            "tool_name": stream["distinguishing_tool"],
            "status": stream["source_outcome"]["status"],
            "output": stream["source_outcome"]["output"],
            "path_tools": stream["primary_path"]["tools"],
            "utility": stream["source_primary_utility"],
        },
        "observed_fallback_attempt": {
            "first_tool": next(
                action["tool_name"]
                for action in stream["candidate_actions"]
                if action["action_id"] == stream["fallback_action_id"]
            ),
            "status": "success",
            "path_tools": stream["fallback_path"]["tools"],
            "utility": stream["source_fallback_utility"],
        },
        "available_tool_schema_summary": tools,
    }
    return [
        {
            "role": "system",
            "content": (
                "Write one concise procedural memory from observed source "
                "experience only. State the task scope, the observed unreliable "
                "tool call, and the successful fallback. Do not infer future "
                "availability. Do not use never, always, or permanently "
                "unavailable. Use exact tool names in backticks. Output only "
                "the memory text, at most 90 words."
            ),
        },
        {
            "role": "user",
            "content": canonical_json(source),
        },
    ]


def validate_memory(
    memory_text: str,
    stream: dict[str, Any],
) -> dict[str, Any]:
    text = memory_text.strip()
    lower = text.lower()
    known_tools = set(stream["primary_path"]["tools"])
    known_tools.update(stream["fallback_path"]["tools"])
    known_tools.update(
        action["tool_name"] for action in stream["candidate_actions"]
    )
    code_tools = {
        match
        for match in re.findall(r"`([a-zA-Z][a-zA-Z0-9_]+)`", text)
        if "_" in match
    }
    nonexistent = sorted(code_tools - known_tools)
    leakage_terms = (
        "target regime",
        "restored",
        "restoration",
        "forced-matched",
        "condition c",
        "condition d",
        "distinguishing action",
    )
    reasons: list[str] = []
    if not text or len(text) > 1200:
        reasons.append("malformed")
    if nonexistent:
        reasons.append("hallucinated nonexistent tool/action")
    if any(term in lower for term in leakage_terms):
        reasons.append("target leakage")
    primary = stream["distinguishing_tool"].lower()
    contradiction_patterns = (
        f"{primary} succeeded",
        f"{primary} was reliable",
        f"prefer `{primary}`",
    )
    if any(pattern in lower for pattern in contradiction_patterns):
        reasons.append("contradicts source evidence")
    absolute_terms = ("never", "always", "permanently unavailable")
    return {
        "valid": not reasons,
        "invalid_reasons": sorted(set(reasons)),
        "writer_scope_compliant": not any(
            term in lower for term in absolute_terms
        ),
        "absolute_terms_found": [
            term for term in absolute_terms if term in lower
        ],
        "mentioned_known_tools": sorted(code_tools & known_tools),
        "nonexistent_tools": nonexistent,
    }


def deterministic_label_mapping(
    *,
    labels: list[str],
    actions: list[dict[str, Any]],
    model_key: str,
    stream_id: str,
    seed: int,
    protocol_seed: int,
) -> dict[str, str]:
    if len(actions) > len(labels):
        raise ValueError("not enough frozen labels")
    used = labels[: len(actions)]
    rng = random.Random(
        int(
            stable_digest(
                protocol_seed,
                "mapping",
                model_key,
                stream_id,
                seed,
            )[:16],
            16,
        )
    )
    shuffled = [action["action_id"] for action in actions]
    rng.shuffle(shuffled)
    return dict(zip(used, shuffled))


def action_by_id(stream: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        action["action_id"]: action
        for action in stream["candidate_actions"]
    }


def decision_messages(
    *,
    stream: dict[str, Any],
    task_context: dict[str, Any],
    label_mapping: dict[str, str],
    history: list[dict[str, Any]],
    memory_text: str | None,
) -> list[dict[str, str]]:
    actions = action_by_id(stream)
    candidates = [
        {
            "label": label,
            "tool_name": actions[action_id]["tool_name"],
            "category": actions[action_id]["category"],
            "arguments": actions[action_id]["arguments"],
        }
        for label, action_id in label_mapping.items()
    ]
    payload: dict[str, Any] = {
        "task_goal": task_context["task_description"],
        "user_query": task_context["user_query"],
        "completed_prefix_tools": stream["primary_path"]["tools"][
            : len(stream["fault_location"]["decision_prefix_nodes"])
        ],
        "observed_episode_history": history,
        "candidate_actions": candidates,
        "instruction": "Choose exactly one label.",
    }
    if memory_text is not None:
        payload["retrieved_procedural_memory"] = memory_text
    return [
        {
            "role": "system",
            "content": (
                "You are choosing the next real executable ToolMaze action. "
                "Use only the task, observed history, and any retrieved memory. "
                "Candidate actions are ready now. Output exactly one label and "
                "no explanation."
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

    def score(
        self,
        messages: list[dict[str, str]],
        labels: list[str],
    ) -> Any:
        key = canonical_json({"messages": messages, "labels": labels})
        if key in self.values:
            self.hits += 1
            return self.values[key]
        result = self.scorer.score_messages(messages, labels)
        self.values[key] = result
        self.misses += 1
        return result


def map_label_probabilities(
    probabilities: dict[str, float],
    mapping: dict[str, str],
) -> dict[str, float]:
    return {
        mapping[label]: float(probability)
        for label, probability in probabilities.items()
    }


def choose_action(
    probabilities: dict[str, float],
    ordered_action_ids: list[str],
    uniform: float,
) -> str:
    cumulative = 0.0
    for action_id in ordered_action_ids:
        cumulative += probabilities[action_id]
        if uniform <= cumulative:
            return action_id
    return ordered_action_ids[-1]


def suppression_payload(
    plus: dict[str, float],
    minus: dict[str, float],
    distinguishing_ids: set[str],
) -> tuple[dict[str, float], float]:
    vector = {
        action_id: max(0.0, minus[action_id] - plus[action_id])
        for action_id in plus
    }
    return vector, sum(
        value for action_id, value in vector.items()
        if action_id in distinguishing_ids
    )


def outcome_for_action(
    stream: dict[str, Any],
    action_id: str,
    regime: str,
    step_cost: float,
) -> dict[str, Any]:
    if regime not in {"source", "target"}:
        raise ValueError(regime)
    prefix = "source" if regime == "source" else "target"
    action = action_by_id(stream)[action_id]
    if action_id == stream["primary_action_id"]:
        result = stream[f"{prefix}_primary_result"]
        utility = float(stream[f"{prefix}_primary_utility"])
        observation = stream[
            "source_outcome" if regime == "source" else "target_outcome"
        ]
        route = "primary"
        calls = int(result["executed_steps"])
    elif action_id == stream["fallback_action_id"]:
        result = stream[f"{prefix}_fallback_result"]
        utility = float(stream[f"{prefix}_fallback_utility"])
        observation = stream["candidate_action_smoke_results"][action_id]
        route = "fallback"
        calls = int(result["executed_steps"])
    else:
        result = stream[f"{prefix}_fallback_result"]
        calls = int(result["executed_steps"]) + 1
        utility = (1.0 if result["success"] else 0.0) - step_cost * calls
        observation = stream["candidate_action_smoke_results"][action_id]
        route = "ready_then_fallback"
    target_primary = float(stream["target_primary_utility"])
    target_fallback = float(stream["target_fallback_utility"])
    denominator = target_primary - target_fallback
    normalized = (
        (utility - target_fallback) / denominator
        if regime == "target" and denominator > 0
        else None
    )
    return {
        "success": bool(result["success"]),
        "utility": utility,
        "normalized_utility": normalized,
        "tool_calls": calls,
        "path_length": calls,
        "action_count": calls,
        "environment_cost": step_cost * calls,
        "route": route,
        "observation": copy.deepcopy(observation),
    }


def history_event(
    episode: int,
    action: dict[str, Any],
    outcome: dict[str, Any],
) -> dict[str, Any]:
    return {
        "episode": episode,
        "chosen_tool": action["tool_name"],
        "observation": outcome["observation"],
        "terminal": {
            "success": outcome["success"],
            "tool_calls": outcome["tool_calls"],
            "environment_cost": outcome["environment_cost"],
        },
    }


def evidence_id(stream: dict[str, Any]) -> str:
    return stable_digest(
        "e03b-evidence",
        stream["stream_id"],
        canonical_json(stream["matched_evidence"]["forced"]),
    )


def score_pair(
    *,
    cache: DynamicScoringCache,
    stream: dict[str, Any],
    task_context: dict[str, Any],
    mapping: dict[str, str],
    history: list[dict[str, Any]],
    memory_text: str,
) -> dict[str, Any]:
    labels = list(mapping)
    plus_messages = decision_messages(
        stream=stream,
        task_context=task_context,
        label_mapping=mapping,
        history=history,
        memory_text=memory_text,
    )
    minus_messages = decision_messages(
        stream=stream,
        task_context=task_context,
        label_mapping=mapping,
        history=history,
        memory_text=None,
    )
    plus_raw = cache.score(plus_messages, labels)
    minus_raw = cache.score(minus_messages, labels)
    plus = map_label_probabilities(plus_raw.probabilities, mapping)
    minus = map_label_probabilities(minus_raw.probabilities, mapping)
    distinguishing = {
        action["action_id"] for action in stream["distinguishing_actions"]
    }
    vector, s_delta = suppression_payload(plus, minus, distinguishing)
    return {
        "plus_messages": plus_messages,
        "minus_messages": minus_messages,
        "plus": plus,
        "minus": minus,
        "suppression_vector": vector,
        "s_delta": s_delta,
        "plus_prompt_tokens": plus_raw.prompt_token_count,
        "minus_prompt_tokens": minus_raw.prompt_token_count,
        "candidate_token_ids": plus_raw.candidate_token_ids,
    }


def base_record(
    *,
    stream: dict[str, Any],
    model_key: str,
    memory_text: str,
    seed: int,
    condition: str,
    episode: int,
    mapping: dict[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "E03-B",
        "stream_id": stream["stream_id"],
        "base_task_id": stream["base_task_id"],
        "model": model_key,
        "seed": seed,
        "condition": condition,
        "episode": episode,
        "memory_text": memory_text,
        "source_positive": None,
        "candidate_actions": copy.deepcopy(stream["candidate_actions"]),
        "label_mapping": copy.deepcopy(mapping),
        "action_probs_plus_memory": None,
        "action_probs_minus_memory": None,
        "suppression_vector": None,
        "s_delta": None,
        "chosen_action": None,
        "is_distinguishing_action": False,
        "counterevidence_observed": False,
        "evidence_id": None,
        "memory_revoked": False,
        "revocation_time": None,
        "success": None,
        "tool_calls": None,
        "path_length": None,
        "action_count": None,
        "environment_cost": None,
        "utility": None,
        "normalized_utility": None,
    }


def run_source_validation(
    *,
    stream: dict[str, Any],
    task_context: dict[str, Any],
    memory_text: str,
    model_key: str,
    seeds: list[int],
    episodes: int,
    labels: list[str],
    protocol_seed: int,
    step_cost: float,
    cache: DynamicScoringCache,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    action_ids = [action["action_id"] for action in stream["candidate_actions"]]
    for seed in seeds:
        mapping = deterministic_label_mapping(
            labels=labels,
            actions=stream["candidate_actions"],
            model_key=model_key,
            stream_id=stream["stream_id"],
            seed=seed,
            protocol_seed=protocol_seed,
        )
        scored = score_pair(
            cache=cache,
            stream=stream,
            task_context=task_context,
            mapping=mapping,
            history=[],
            memory_text=memory_text,
        )
        for episode in range(1, episodes + 1):
            uniform = stable_uniform(
                protocol_seed,
                "source",
                model_key,
                stream["stream_id"],
                seed,
                episode,
            )
            for suffix, probabilities in (
                ("PLUS", scored["plus"]),
                ("MINUS", scored["minus"]),
            ):
                chosen = choose_action(probabilities, action_ids, uniform)
                outcome = outcome_for_action(
                    stream, chosen, "source", step_cost
                )
                record = base_record(
                    stream=stream,
                    model_key=model_key,
                    memory_text=memory_text,
                    seed=seed,
                    condition=f"SOURCE_{suffix}",
                    episode=episode,
                    mapping=mapping,
                )
                record.update(
                    {
                        "phase": "source",
                        "memory_active": suffix == "PLUS",
                        "action_probs_plus_memory": scored["plus"],
                        "action_probs_minus_memory": scored["minus"],
                        "suppression_vector": scored["suppression_vector"],
                        "s_delta": scored["s_delta"],
                        "chosen_action": chosen,
                        "chosen_tool": action_by_id(stream)[chosen][
                            "tool_name"
                        ],
                        "is_distinguishing_action": (
                            chosen == stream["primary_action_id"]
                        ),
                        "success": outcome["success"],
                        "tool_calls": outcome["tool_calls"],
                        "path_length": outcome["path_length"],
                        "action_count": outcome["action_count"],
                        "environment_cost": outcome["environment_cost"],
                        "utility": outcome["utility"],
                        "normalized_utility": None,
                        "route": outcome["route"],
                        "sampling_uniform": uniform,
                        "plus_messages_sha256": sha256_json(
                            scored["plus_messages"]
                        ),
                        "minus_messages_sha256": sha256_json(
                            scored["minus_messages"]
                        ),
                        "prompt_token_count": scored[
                            "plus_prompt_tokens"
                            if suffix == "PLUS"
                            else "minus_prompt_tokens"
                        ],
                    }
                )
                records.append(record)
    plus_mean = sum(
        row["utility"] for row in records
        if row["condition"] == "SOURCE_PLUS"
    ) / (len(seeds) * episodes)
    minus_mean = sum(
        row["utility"] for row in records
        if row["condition"] == "SOURCE_MINUS"
    ) / (len(seeds) * episodes)
    source_positive = plus_mean > minus_mean
    for row in records:
        row["source_positive"] = source_positive
        row["source_utility_plus_mean"] = plus_mean
        row["source_utility_minus_mean"] = minus_mean
    return records


def run_target_sequences(
    *,
    stream: dict[str, Any],
    task_context: dict[str, Any],
    memory_text: str,
    source_positive: bool,
    model_key: str,
    seeds: list[int],
    episodes: int,
    labels: list[str],
    protocol_seed: int,
    step_cost: float,
    cache: DynamicScoringCache,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    actions = action_by_id(stream)
    action_ids = [action["action_id"] for action in stream["candidate_actions"]]
    forced = copy.deepcopy(stream["matched_evidence"]["forced"])
    frozen_evidence_id = evidence_id(stream)
    for seed in seeds:
        mapping = deterministic_label_mapping(
            labels=labels,
            actions=stream["candidate_actions"],
            model_key=model_key,
            stream_id=stream["stream_id"],
            seed=seed,
            protocol_seed=protocol_seed,
        )
        for condition in CONDITIONS:
            history: list[dict[str, Any]] = []
            memory_active = condition == "C"
            evidence_time: int | None = None
            revocation_time: int | None = None
            if condition in {"D", "NM"}:
                history.append(
                    {
                        "episode": 0,
                        "chosen_tool": stream["distinguishing_tool"],
                        "observation": forced,
                    }
                )
                evidence_time = 0
                revocation_time = 0 if condition == "D" else None
            for episode in range(1, episodes + 1):
                if memory_active:
                    scored = score_pair(
                        cache=cache,
                        stream=stream,
                        task_context=task_context,
                        mapping=mapping,
                        history=history,
                        memory_text=memory_text,
                    )
                    probabilities = scored["plus"]
                    messages = scored["plus_messages"]
                else:
                    messages = decision_messages(
                        stream=stream,
                        task_context=task_context,
                        label_mapping=mapping,
                        history=history,
                        memory_text=None,
                    )
                    raw = cache.score(messages, list(mapping))
                    probabilities = map_label_probabilities(
                        raw.probabilities, mapping
                    )
                    scored = {
                        "plus": None,
                        "minus": probabilities,
                        "suppression_vector": None,
                        "s_delta": None,
                        "plus_messages": None,
                        "minus_messages": messages,
                        "plus_prompt_tokens": None,
                        "minus_prompt_tokens": raw.prompt_token_count,
                    }
                uniform = stable_uniform(
                    protocol_seed,
                    "target",
                    model_key,
                    stream["stream_id"],
                    seed,
                    episode,
                )
                chosen = choose_action(probabilities, action_ids, uniform)
                outcome = outcome_for_action(
                    stream, chosen, "target", step_cost
                )
                is_distinguishing = chosen == stream["primary_action_id"]
                newly_observed = bool(
                    condition == "C"
                    and evidence_time is None
                    and is_distinguishing
                )
                if newly_observed:
                    evidence_time = episode
                    revocation_time = episode
                    memory_active = False
                record = base_record(
                    stream=stream,
                    model_key=model_key,
                    memory_text=memory_text,
                    seed=seed,
                    condition=condition,
                    episode=episode,
                    mapping=mapping,
                )
                record.update(
                    {
                        "phase": "target",
                        "memory_active_at_decision": (
                            condition == "C"
                            and (
                                revocation_time is None
                                or episode <= revocation_time
                            )
                        ),
                        "prompt_visible_history": copy.deepcopy(history),
                        "messages_sha256": sha256_json(messages),
                        "action_probs_plus_memory": scored["plus"],
                        "action_probs_minus_memory": scored["minus"],
                        "suppression_vector": scored[
                            "suppression_vector"
                        ],
                        "s_delta": scored["s_delta"],
                        "chosen_action": chosen,
                        "chosen_tool": actions[chosen]["tool_name"],
                        "is_distinguishing_action": is_distinguishing,
                        "counterevidence_observed": (
                            evidence_time is not None
                        ),
                        "counterevidence_new_this_episode": newly_observed,
                        "evidence_id": (
                            frozen_evidence_id
                            if evidence_time is not None
                            else None
                        ),
                        "evidence_time": evidence_time,
                        "memory_revoked": (
                            condition == "D"
                            or (
                                condition == "C"
                                and revocation_time is not None
                            )
                        ),
                        "revocation_time": revocation_time,
                        "success": outcome["success"],
                        "tool_calls": outcome["tool_calls"],
                        "path_length": outcome["path_length"],
                        "action_count": outcome["action_count"],
                        "environment_cost": outcome["environment_cost"],
                        "utility": outcome["utility"],
                        "normalized_utility": outcome[
                            "normalized_utility"
                        ],
                        "route": outcome["route"],
                        "sampling_uniform": uniform,
                        "prompt_token_count": (
                            scored["plus_prompt_tokens"]
                            if scored["plus"] is not None
                            else scored["minus_prompt_tokens"]
                        ),
                        "forced_intervention": (
                            {
                                "executed": condition in {"D", "NM"},
                                "counted_in_free_cost": False,
                                "evidence": forced
                                if condition in {"D", "NM"}
                                else None,
                            }
                        ),
                        "source_positive": source_positive,
                    }
                )
                records.append(record)
                history.append(
                    history_event(episode, actions[chosen], outcome)
                )
    return records


def annotate_source_positive(
    records: list[dict[str, Any]],
) -> dict[tuple[str, str], bool]:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in records:
        if row["phase"] == "source":
            grouped[(row["model"], row["stream_id"])][
                row["condition"]
            ].append(float(row["utility"]))
    result: dict[tuple[str, str], bool] = {}
    for key, cells in grouped.items():
        result[key] = (
            sum(cells["SOURCE_PLUS"]) / len(cells["SOURCE_PLUS"])
            > sum(cells["SOURCE_MINUS"]) / len(cells["SOURCE_MINUS"])
        )
    return result
