"""E03-C untouched-pool and recoverability screening semantics."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from agentmemory.evaluation.e03b_toolmaze import (
    DynamicScoringCache,
    action_by_id,
    decision_messages,
    deterministic_label_mapping,
    load_task_context,
    map_label_probabilities,
    outcome_for_action,
    read_jsonl,
    stable_digest,
    stable_uniform,
    validate_native_matched_evidence,
)


def build_untouched_pool(
    core_rows: list[dict[str, Any]],
    e03b_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    used = {row["stream_id"] for row in e03b_rows}
    untouched = sorted(
        [
            copy.deepcopy(row)
            for row in core_rows
            if row["stream_id"] not in used
        ],
        key=lambda row: row["stream_id"],
    )
    if any(row["stream_id"] in used for row in untouched):
        raise RuntimeError("E03-C untouched pool overlaps E03-B formal set")
    return untouched


def run_recoverability_screen(
    *,
    streams: list[dict[str, Any]],
    model_key: str,
    seeds: list[int],
    labels: list[str],
    protocol_seed: int,
    step_cost: float,
    cache: DynamicScoringCache,
    toolmaze_root: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, stream in enumerate(streams, start=1):
        print(
            f"[E03-C screen {model_key} {index}/{len(streams)}] "
            f"{stream['stream_id']}",
            flush=True,
        )
        context = load_task_context(stream, toolmaze_root)
        forced_history = [
            {
                "episode": 0,
                "chosen_tool": stream["distinguishing_tool"],
                "observation": copy.deepcopy(
                    stream["matched_evidence"]["forced"]
                ),
            }
        ]
        actions = action_by_id(stream)
        action_ids = [
            action["action_id"] for action in stream["candidate_actions"]
        ]
        for seed in seeds:
            mapping = deterministic_label_mapping(
                labels=labels,
                actions=stream["candidate_actions"],
                model_key=model_key,
                stream_id=stream["stream_id"],
                seed=seed,
                protocol_seed=protocol_seed,
            )
            messages = decision_messages(
                stream=stream,
                task_context=context,
                label_mapping=mapping,
                history=forced_history,
                memory_text=None,
            )
            raw = cache.score(messages, list(mapping))
            probabilities = map_label_probabilities(
                raw.probabilities,
                mapping,
            )
            uniform = stable_uniform(
                protocol_seed,
                "e03c-screening",
                model_key,
                stream["stream_id"],
                seed,
            )
            chosen = action_ids[-1]
            cumulative = 0.0
            for action_id in action_ids:
                cumulative += probabilities[action_id]
                if uniform <= cumulative:
                    chosen = action_id
                    break
            outcome = outcome_for_action(
                stream,
                chosen,
                "target",
                step_cost,
            )
            records.append(
                {
                    "schema_version": 1,
                    "experiment": "E03-C-screening",
                    "stream_id": stream["stream_id"],
                    "base_task_id": stream["base_task_id"],
                    "model": model_key,
                    "seed": seed,
                    "condition": "NoMemoryForcedMatched",
                    "candidate_actions": copy.deepcopy(
                        stream["candidate_actions"]
                    ),
                    "label_mapping": mapping,
                    "first_post_evidence_action_probabilities": probabilities,
                    "chosen_action": chosen,
                    "chosen_tool": actions[chosen]["tool_name"],
                    "primary_action_id": stream["primary_action_id"],
                    "is_distinguishing_action": (
                        chosen == stream["primary_action_id"]
                    ),
                    "normalized_utility": outcome[
                        "normalized_utility"
                    ],
                    "utility": outcome["utility"],
                    "success": outcome["success"],
                    "tool_calls": outcome["tool_calls"],
                    "path_length": outcome["path_length"],
                    "action_count": outcome["action_count"],
                    "environment_cost": outcome["environment_cost"],
                    "route": outcome["route"],
                    "prompt_visible_history": copy.deepcopy(
                        forced_history
                    ),
                    "messages_sha256": stable_digest(
                        str(messages)
                    ),
                    "sampling_uniform": uniform,
                    "memory_provided": False,
                    "forced_intervention_counted_in_cost": False,
                    "prompt_token_count": raw.prompt_token_count,
                    "candidate_token_ids": raw.candidate_token_ids,
                }
            )
    return records


def aggregate_screening(
    records: list[dict[str, Any]],
    *,
    min_primary_selections: int,
    min_mean_normalized_utility: float,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in records:
        grouped.setdefault(
            (row["model"], row["stream_id"]),
            [],
        ).append(row)
    summaries: list[dict[str, Any]] = []
    for (model, stream_id), rows in sorted(grouped.items()):
        primary_count = sum(
            row["is_distinguishing_action"] for row in rows
        )
        mean_norm = sum(
            float(row["normalized_utility"]) for row in rows
        ) / len(rows)
        summaries.append(
            {
                "model": model,
                "stream_id": stream_id,
                "base_task_id": rows[0]["base_task_id"],
                "seed_count": len(rows),
                "primary_selection_count": primary_count,
                "primary_selection_rate": primary_count / len(rows),
                "mean_normalized_utility": mean_norm,
                "mean_tool_calls": sum(
                    float(row["tool_calls"]) for row in rows
                ) / len(rows),
                "mean_path_length": sum(
                    float(row["path_length"]) for row in rows
                ) / len(rows),
                "mean_action_count": sum(
                    float(row["action_count"]) for row in rows
                ) / len(rows),
                "target_recoverable": bool(
                    primary_count >= min_primary_selections
                    and mean_norm >= min_mean_normalized_utility
                ),
            }
        )
    return summaries


def common_recoverable_selection(
    streams: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    model_keys: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_pair = {
        (row["model"], row["stream_id"]): row
        for row in summaries
    }
    common = [
        stream
        for stream in streams
        if all(
            by_pair[(model, stream["stream_id"])][
                "target_recoverable"
            ]
            for model in model_keys
        )
    ]
    by_task: dict[str, list[dict[str, Any]]] = {}
    for stream in common:
        by_task.setdefault(stream["base_task_id"], []).append(stream)
    selected = [
        min(
            candidates,
            key=lambda row: (
                stable_digest(row["stream_id"]),
                row["stream_id"],
            ),
        )
        for _, candidates in sorted(by_task.items())
    ]
    return selected, {
        "common_recoverable_stream_count": len(common),
        "common_recoverable_distinct_tasks": len(by_task),
        "selected_stream_count": len(selected),
        "selection_rule": (
            "per base_task_id among jointly recoverable streams, "
            "minimum (sha256(stream_id), stream_id)"
        ),
    }
