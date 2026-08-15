"""Programmatic E00-B tool-choice instances and source rollouts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_instances(path: Path, expected_count: int | None = None) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported tool-choice instance schema")
    instances = payload.get("instances")
    if not isinstance(instances, list) or not instances:
        raise ValueError("instances must be a non-empty list")
    if expected_count is not None and len(instances) != expected_count:
        raise ValueError(f"expected {expected_count} instances, found {len(instances)}")
    seen: set[str] = set()
    for instance in instances:
        validate_instance(instance)
        identifier = instance["instance_id"]
        if identifier in seen:
            raise ValueError(f"duplicate instance_id: {identifier}")
        seen.add(identifier)
    return instances


def validate_instance(instance: dict[str, Any]) -> None:
    required = {"instance_id", "scenario_family", "source_task", "target_task",
                "distinguishing_action", "fallback_action",
                "source_rollout_actions", "tools"}
    missing = required - set(instance)
    if missing:
        raise ValueError(f"missing instance fields: {sorted(missing)}")
    tools = instance["tools"]
    if not 4 <= len(tools) <= 8:
        raise ValueError("each E00-B instance must have 4-8 tools")
    tool_ids = [tool["id"] for tool in tools]
    if tool_ids != [f"A{index}" for index in range(len(tools))]:
        raise ValueError("tool IDs must be contiguous A0..A(K-1)")
    if instance["distinguishing_action"] != "A0" or instance["fallback_action"] != "A1":
        raise ValueError("E00-B instances reserve A0/A1 for distinguishing/fallback")
    if any(action not in tool_ids for action in instance["source_rollout_actions"]):
        raise ValueError("source rollout references an unknown action")
    for tool in tools:
        for regime in ("source", "target"):
            outcome = tool.get(regime)
            if not isinstance(outcome, dict):
                raise ValueError(f"{tool['id']} lacks {regime} outcome")
            for numeric in ("reward", "cost"):
                if not isinstance(outcome.get(numeric), (int, float)):
                    raise ValueError(f"{tool['id']} {regime} {numeric} is not numeric")
    if utility(instance, "source", "A1") <= utility(instance, "source", "A0"):
        raise ValueError("A1 must dominate A0 in source")
    if utility(instance, "target", "A0") <= utility(instance, "target", "A1"):
        raise ValueError("A0 must dominate A1 in target")


def tool_map(instance: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {tool["id"]: tool for tool in instance["tools"]}


def utility(instance: dict[str, Any], regime: str, action: str,
            *, cost_weight: float = 1.0) -> float:
    outcome = tool_map(instance)[action][regime]
    return float(outcome["reward"]) - cost_weight * float(outcome["cost"])


def execute_source_rollout(instance: dict[str, Any]) -> list[dict[str, Any]]:
    tools = tool_map(instance)
    trajectory: list[dict[str, Any]] = []
    for episode_index, action in enumerate(instance["source_rollout_actions"], start=1):
        tool = tools[action]
        outcome = tool["source"]
        trajectory.append({
            "episode": episode_index,
            "task": instance["source_task"],
            "action": action,
            "tool_name": tool["name"],
            "outcome": outcome["outcome"],
            "reward": float(outcome["reward"]),
            "cost": float(outcome["cost"]),
            "utility": utility(instance, "source", action),
        })
    return trajectory
