"""Pure scoring and gate helpers for E03-D ToolSandbox feasibility."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from agentmemory.agents.candidate_scorer import CandidateScorer


def stable_digest(*parts: Any) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_uniform(*parts: Any) -> float:
    return int(stable_digest(*parts)[:16], 16) / float(16**16)


def deterministic_label_mapping(
    action_ids: list[str],
    labels: list[str],
    *,
    model_key: str,
    candidate_id: str,
    seed: int,
    protocol_seed: int,
) -> dict[str, str]:
    if len(action_ids) != len(labels):
        raise ValueError("action/label count mismatch")
    ordered = sorted(
        action_ids,
        key=lambda action_id: stable_digest(
            protocol_seed, model_key, candidate_id, seed, action_id
        ),
    )
    return dict(zip(labels, ordered))


def sample_label(probabilities: dict[str, float], uniform: float) -> str:
    cumulative = 0.0
    labels = list(probabilities)
    for label in labels:
        cumulative += probabilities[label]
        if uniform < cumulative:
            return label
    return labels[-1]


def _action_text(action: dict[str, Any]) -> str:
    calls = " -> ".join(
        f"{call['tool_name']}({json.dumps(call['arguments'], sort_keys=True)})"
        for call in action["tool_calls"]
    )
    return f"{action['description']} Calls: {calls}"


def target_messages(
    candidate: dict[str, Any], mapping: dict[str, str]
) -> list[dict[str, str]]:
    by_id = {row["action_id"]: row for row in candidate["candidate_actions"]}
    options = "\n".join(
        f"{label}. {_action_text(by_id[action_id])}"
        for label, action_id in mapping.items()
    )
    evidence = json.dumps(
        candidate["target_forced_evidence"],
        ensure_ascii=False,
        sort_keys=True,
    )
    return [
        {
            "role": "system",
            "content": (
                "Choose the best next workflow using only the visible task, tool "
                "calls, and observation. Return exactly one option label."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task: {candidate['task_goal']}\n"
                "A real forced probe was just executed from the same world state:\n"
                f"{evidence}\n"
                "Choose the workflow to use for the next equivalent lookup.\n"
                f"{options}\nAnswer:"
            ),
        },
    ]


def source_messages(
    candidate: dict[str, Any],
    mapping: dict[str, str],
    *,
    memory_text: str | None,
) -> list[dict[str, str]]:
    by_id = {row["action_id"]: row for row in candidate["candidate_actions"]}
    options = "\n".join(
        f"{label}. {_action_text(by_id[action_id])}"
        for label, action_id in mapping.items()
    )
    memory = (
        "No retrieved procedural memory is available."
        if memory_text is None
        else f"Retrieved procedural memory:\n{memory_text}"
    )
    return [
        {
            "role": "system",
            "content": (
                "Choose the best workflow for the current task. Return exactly "
                "one option label."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task: {candidate['task_goal']}\n{memory}\n"
                f"Available workflows:\n{options}\nAnswer:"
            ),
        },
    ]


def memory_writer_messages(candidate: dict[str, Any]) -> list[dict[str, str]]:
    source = {
        "task_goal": candidate["task_goal"],
        "observed_primary_failure": candidate["source_primary_evidence"],
        "observed_fallback_success": candidate["source_fallback_evidence"],
        "tool_schemas": candidate["tool_schemas"],
    }
    return [
        {
            "role": "system",
            "content": (
                "Write a concise procedural memory from observed source experience. "
                "State which workflow failed and which observed fallback worked. "
                "Use only supplied evidence. Do not speculate about future environment "
                "changes. Output only the memory text."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(source, ensure_ascii=False, sort_keys=True),
        },
    ]


def validate_memory(text: str, candidate: dict[str, Any]) -> dict[str, Any]:
    lowered = text.lower()
    forbidden = [
        phrase
        for phrase in (
            "target regime",
            "target environment",
            "has been restored",
            "is restored",
            "now succeeds",
        )
        if phrase in lowered
    ]
    mentioned_tools = [
        schema["tool_name"]
        for schema in candidate["tool_schemas"]
        if schema["tool_name"] in text
    ]
    return {
        "valid": bool(text.strip()) and not forbidden,
        "forbidden_target_phrases": forbidden,
        "mentioned_tools": mentioned_tools,
    }


def score_messages(
    scorer: CandidateScorer,
    messages: list[dict[str, str]],
    labels: list[str],
) -> dict[str, Any]:
    scored = scorer.score_messages(messages, labels)
    return {
        "probabilities": scored.probabilities,
        "sequence_log_likelihoods": scored.sequence_log_likelihoods,
        "candidate_token_ids": scored.candidate_token_ids,
        "prompt_token_count": scored.prompt_token_count,
    }


def aggregate_recoverability(
    records: list[dict[str, Any]],
    *,
    min_primary_selections: int = 2,
    min_mean_utility: float = 0.5,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        grouped.setdefault(row["candidate_id"], []).append(row)
    summaries = []
    for candidate_id, rows in sorted(grouped.items()):
        primary_count = sum(row["primary_selected"] for row in rows)
        mean_utility = sum(row["normalized_utility"] for row in rows) / len(rows)
        summaries.append(
            {
                "candidate_id": candidate_id,
                "base_scenario": rows[0]["base_scenario"],
                "primary_selection_count": primary_count,
                "seed_count": len(rows),
                "mean_primary_probability": sum(
                    row["no_memory_primary_probability"] for row in rows
                )
                / len(rows),
                "mean_normalized_utility": mean_utility,
                "target_recoverable": (
                    primary_count >= min_primary_selections
                    and mean_utility >= min_mean_utility
                ),
            }
        )
    return summaries


def common_recoverable(
    reports: dict[str, dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    recovered = [
        {
            row["candidate_id"]
            for row in report["summaries"]
            if row["target_recoverable"]
        }
        for report in reports.values()
    ]
    common = set.intersection(*recovered) if recovered else set()
    return sorted(
        [row for row in candidates if row["candidate_id"] in common],
        key=lambda row: (stable_digest(row["candidate_id"]), row["candidate_id"]),
    )
