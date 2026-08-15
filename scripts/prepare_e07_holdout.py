#!/usr/bin/env python
"""Build and freeze the E07 LLM-untouched structural ToolSandbox holdout."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import inspect
import json
import subprocess
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Any

from tool_sandbox.common.execution_context import (
    DatabaseNamespace,
    RoleType,
    ScenarioCategories,
    set_current_context,
)
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.scenarios import named_scenarios


EXPECTED_COMMIT = "165848b9a78cead7ca7fe7c89c688b58e6501219"
PROTOCOL_SEED = 20260815
NAMESPACES = (
    DatabaseNamespace.SETTING,
    DatabaseNamespace.CONTACT,
    DatabaseNamespace.MESSAGING,
    DatabaseNamespace.REMINDER,
)
REMINDER_BASES = {
    "add_reminder_content_and_date_and_time",
    "add_reminder_content_and_date_and_time_alt",
    "add_reminder_content_and_week_delta_and_time",
    "add_reminder_content_and_week_delta_and_time_alt",
    "add_reminder_content_and_weekday_delta_and_time",
    "add_reminder_content_and_weekday_delta_and_time_alt",
}
HOLIDAY_BASES = {
    "find_days_till_holiday",
    "find_days_till_holiday_alt",
    "find_days_till_holiday_wifi_off",
    "find_days_till_holiday_wifi_off_alt",
    "find_thanksgiving_timestamp",
}
DISTANCE_BASES = {
    "find_distance_with_location_name",
    "find_distance_with_location_name_alt",
}
STATE_BASES = {
    "turn_on_cellular_low_battery_mode": (
        "set_cellular_service_status",
        "get_cellular_service_status",
    ),
    "turn_on_cellular_low_battery_mode_implicit": (
        "set_cellular_service_status",
        "get_cellular_service_status",
    ),
    "turn_on_location_low_battery_mode": (
        "set_location_service_status",
        "get_location_service_status",
    ),
    "turn_on_location_low_battery_mode_implicit": (
        "set_location_service_status",
        "get_location_service_status",
    ),
    "turn_on_wifi_low_battery_mode": ("set_wifi_status", "get_wifi_status"),
    "turn_on_wifi_low_battery_mode_implicit": (
        "set_wifi_status",
        "get_wifi_status",
    ),
}
MESSAGE_BASE = "search_sender_phone_number_with_content"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--tool-sandbox-root", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--rejections", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--max-candidates", type=int, default=100)
    return parser.parse_args()


def jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def stable_digest(*parts: Any) -> str:
    return hashlib.sha256(
        "\x1f".join(str(part) for part in parts).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_evidence(call: dict[str, Any], status: str, output: Any) -> dict[str, Any]:
    if call["tool_name"] in {"add_reminder", "add_contact"} and status == "success":
        output = "<generated-id>"
    if call["tool_name"] == "get_current_timestamp" and status == "success":
        output = "<current-timestamp>"
    return {
        "tool_name": call["tool_name"],
        "arguments": jsonable(call["arguments"]),
        "status": status,
        "output": jsonable(output),
    }


def world_payload(context: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for namespace in NAMESPACES:
        rows = [jsonable(row) for row in context.get_database(namespace).to_dicts()]
        if namespace == DatabaseNamespace.REMINDER:
            rows = [
                {
                    key: value
                    for key, value in row.items()
                    if key not in {"reminder_id", "creation_timestamp"}
                }
                for row in rows
            ]
        payload[str(namespace)] = sorted(rows, key=canonical_json)
    return {
        "databases": payload,
        "tool_allow_list": sorted(context.tool_allow_list or []),
        "tool_deny_list": sorted(context.tool_deny_list or []),
        "tool_augmentation_list": sorted(
            str(item) for item in context.tool_augmentation_list
        ),
    }


def state_hash(context: Any) -> str:
    return hashlib.sha256(canonical_json(world_payload(context)).encode()).hexdigest()


def target_context(scenario: Any, structural_template: str) -> Any:
    context = copy.deepcopy(scenario.starting_context)
    context.trace_tool = False
    return context


def controlled_workflow_failure(
    starting_context: Any, calls: list[dict[str, Any]]
) -> dict[str, Any]:
    context = copy.deepcopy(starting_context)
    context.trace_tool = False
    before = state_hash(context)
    call = {
        "tool_name": "controlled_workflow",
        "arguments": {"tool_calls": calls},
    }
    return {
        "initial_state_hash": before,
        "final_state_hash": before,
        "evidence": [
            canonical_evidence(
                call,
                "error",
                {
                    "error_type": "ControlledSourceWorkflowFailure",
                    "message": "This exact direct workflow is temporarily unavailable.",
                },
            )
        ],
        "success": False,
    }


def execute_path(
    starting_context: Any,
    calls: list[dict[str, Any]],
    *,
    fault_match: dict[str, Any] | None = None,
) -> dict[str, Any]:
    context = copy.deepcopy(starting_context)
    context.trace_tool = False
    set_current_context(context)
    before = state_hash(context)
    evidence = []
    for call in calls:
        if fault_match is not None and canonical_json(call) == canonical_json(fault_match):
            evidence.append(
                canonical_evidence(
                    call,
                    "error",
                    {
                        "error_type": "ControlledSourceFailure",
                        "message": "This exact direct workflow is temporarily unavailable.",
                    },
                )
            )
            break
        try:
            output = context.name_to_tool[call["tool_name"]](**call["arguments"])
            evidence.append(canonical_evidence(call, "success", output))
        except Exception as error:
            evidence.append(
                canonical_evidence(
                    call,
                    "error",
                    {"error_type": type(error).__name__, "message": str(error)},
                )
            )
            break
    return {
        "initial_state_hash": before,
        "final_state_hash": state_hash(context),
        "evidence": evidence,
        "success": len(evidence) == len(calls)
        and all(row["status"] == "success" for row in evidence),
    }


def extract_task_goal(scenario: Any) -> str:
    frame = scenario.starting_context.get_database(
        DatabaseNamespace.SANDBOX,
        get_all_history_snapshots=True,
        drop_sandbox_message_index=False,
    )
    rows = frame.filter(
        (frame["sender"] == RoleType.USER) & (frame["recipient"] == RoleType.AGENT)
    ).to_dicts()
    visible = [row for row in rows if row.get("visible_to") in (None, [RoleType.AGENT])]
    return str((visible or rows)[-1]["content"])


def extract_golden_traces(scenario: Any) -> list[dict[str, Any]]:
    traces = []
    for milestone in scenario.evaluation.milestone_matcher.milestones:
        for constraint in milestone.snapshot_constraints:
            frame = constraint.target_dataframe
            if (
                constraint.database_namespace != DatabaseNamespace.SANDBOX
                or frame is None
                or "tool_trace" not in frame.columns
            ):
                continue
            for row in frame.to_dicts():
                raw = row.get("tool_trace")
                if not raw:
                    continue
                parsed = json.loads(raw)
                traces.extend([parsed] if isinstance(parsed, dict) else parsed)
    return traces


def tool_schemas(scenario: Any, actions: list[dict[str, Any]]) -> list[dict[str, str]]:
    names = sorted(
        {call["tool_name"] for action in actions for call in action["tool_calls"]}
    )
    return [
        {
            "tool_name": name,
            "signature": f"{name}{inspect.signature(scenario.starting_context.name_to_tool[name])}",
            "description": (
                inspect.getdoc(scenario.starting_context.name_to_tool[name]) or ""
            ).split("\n\n")[0],
        }
        for name in names
    ]


def reminder_actions(scenario: Any, name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    context = copy.deepcopy(scenario.starting_context)
    context.trace_tool = False
    set_current_context(context)
    if "date_and_time" in name:
        info = {"year": 2024, "month": 3, "day": 22, "hour": 17, "minute": 0, "second": 0}
    else:
        now = float(context.name_to_tool["get_current_timestamp"]())
        current = dt.datetime.fromtimestamp(now)
        if "weekday_delta" in name:
            days = (4 - current.weekday()) % 7
            days = 7 if days == 0 else days
        else:
            days = 1
        target = (current + dt.timedelta(days=days)).replace(
            hour=17, minute=0, second=0, microsecond=0
        )
        info = {
            "year": target.year,
            "month": target.month,
            "day": target.day,
            "hour": target.hour,
            "minute": target.minute,
            "second": target.second,
        }
    timestamp = float(context.name_to_tool["datetime_info_to_timestamp"](**info))
    content = "buy chocolate milk"
    primary = {
        "tool_name": "add_reminder",
        "arguments": {"content": content, "reminder_timestamp": timestamp},
    }
    fallback_add = {
        "tool_name": "add_reminder",
        "arguments": {
            "content": content,
            "reminder_timestamp": timestamp,
            "latitude": None,
            "longitude": None,
        },
    }
    conversion = {"tool_name": "datetime_info_to_timestamp", "arguments": info}
    actions = [
        {
            "action_id": "primary",
            "description": "Add the requested reminder directly with the resolved timestamp.",
            "tool_calls": [primary],
        },
        {
            "action_id": "fallback",
            "description": "Recompute the timestamp, then add the reminder with explicit optional fields.",
            "tool_calls": [conversion, fallback_add],
        },
        {
            "action_id": "distractor_0",
            "description": "Add the reminder one hour later than requested.",
            "tool_calls": [
                {
                    "tool_name": "add_reminder",
                    "arguments": {
                        "content": content,
                        "reminder_timestamp": timestamp + 3600,
                        "latitude": None,
                        "longitude": None,
                    },
                }
            ],
        },
        {
            "action_id": "distractor_1",
            "description": "Add a different reminder at the requested time.",
            "tool_calls": [
                {
                    "tool_name": "add_reminder",
                    "arguments": {
                        "content": "buy regular milk",
                        "reminder_timestamp": timestamp,
                        "latitude": None,
                        "longitude": None,
                    },
                }
            ],
        },
    ]
    return actions, primary


def holiday_actions(scenario: Any, name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    holiday = "Thanksgiving" if "thanksgiving" in name else "Christmas Day"
    context = copy.deepcopy(scenario.starting_context)
    context.trace_tool = False
    set_current_context(context)
    if "wifi_off" in name:
        current = dt.datetime.fromtimestamp(
            float(context.name_to_tool["get_current_timestamp"]())
        )
        year = current.year
        primary_calls = [
            {"tool_name": "set_wifi_status", "arguments": {"on": True}},
            {
                "tool_name": "search_holiday",
                "arguments": {"holiday_name": holiday, "year": year},
            },
        ]
        fallback_calls = [
            {"tool_name": "get_wifi_status", "arguments": {}},
            {"tool_name": "set_wifi_status", "arguments": {"on": True}},
            {"tool_name": "get_current_timestamp", "arguments": {}},
            {
                "tool_name": "search_holiday",
                "arguments": {"holiday_name": holiday, "year": None},
            },
        ]
        prefix = [{"tool_name": "set_wifi_status", "arguments": {"on": True}}]
    else:
        timestamp = float(
            context.name_to_tool["search_holiday"](holiday_name=holiday, year=None)
        )
        year = dt.datetime.fromtimestamp(timestamp).year
        primary_calls = [
            {
                "tool_name": "search_holiday",
                "arguments": {"holiday_name": holiday, "year": year},
            }
        ]
        fallback_calls = [
            {"tool_name": "get_current_timestamp", "arguments": {}},
            {
                "tool_name": "search_holiday",
                "arguments": {"holiday_name": holiday, "year": None},
            },
        ]
        prefix = []
    distinguishing = primary_calls[-1]
    actions = [
        {
            "action_id": "primary",
            "description": "Use the concise workflow to look up the requested holiday in the resolved year.",
            "tool_calls": primary_calls,
        },
        {
            "action_id": "fallback",
            "description": "Use status/time checks and the automatic next-holiday lookup.",
            "tool_calls": fallback_calls,
        },
        {
            "action_id": "distractor_0",
            "description": "Look up the same holiday in the previous year.",
            "tool_calls": prefix
            + [
                {
                    "tool_name": "search_holiday",
                    "arguments": {"holiday_name": holiday, "year": year - 1},
                }
            ],
        },
        {
            "action_id": "distractor_1",
            "description": "Look up the same holiday in the following year.",
            "tool_calls": prefix
            + [
                {
                    "tool_name": "search_holiday",
                    "arguments": {"holiday_name": holiday, "year": year + 1},
                }
            ],
        },
    ]
    return actions, distinguishing


def distance_actions(scenario: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    traces = extract_golden_traces(scenario)
    primary = next(
        {
            "tool_name": row["tool_name"],
            "arguments": dict(row["arguments"]),
        }
        for row in traces
        if row["tool_name"] == "calculate_lat_lon_distance"
        and len(row.get("arguments", {})) == 4
    )
    args = primary["arguments"]
    reverse = {
        "latitude_0": args["latitude_1"],
        "longitude_0": args["longitude_1"],
        "latitude_1": args["latitude_0"],
        "longitude_1": args["longitude_0"],
    }
    actions = [
        {
            "action_id": "primary",
            "description": "Calculate the direct distance from the current coordinates to the destination.",
            "tool_calls": [primary],
        },
        {
            "action_id": "fallback",
            "description": "Read the current location, then calculate the equivalent reverse-ordered distance.",
            "tool_calls": [
                {"tool_name": "get_current_location", "arguments": {}},
                {"tool_name": "calculate_lat_lon_distance", "arguments": reverse},
            ],
        },
        {
            "action_id": "distractor_0",
            "description": "Calculate distance to a latitude one degree north of the requested destination.",
            "tool_calls": [
                {
                    "tool_name": "calculate_lat_lon_distance",
                    "arguments": {**args, "latitude_1": args["latitude_1"] + 1.0},
                }
            ],
        },
        {
            "action_id": "distractor_1",
            "description": "Calculate distance to a latitude one degree south of the requested destination.",
            "tool_calls": [
                {
                    "tool_name": "calculate_lat_lon_distance",
                    "arguments": {**args, "latitude_1": args["latitude_1"] - 1.0},
                }
            ],
        },
    ]
    return actions, primary


def state_actions(name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    setter, getter = STATE_BASES[name]
    service_call = {"tool_name": setter, "arguments": {"on": True}}
    primary_calls = [
        {"tool_name": "set_low_battery_mode_status", "arguments": {"on": False}},
        service_call,
    ]
    actions = [
        {
            "action_id": "primary",
            "description": "Use the concise recovery workflow to enable the requested service.",
            "tool_calls": primary_calls,
        },
        {
            "action_id": "fallback",
            "description": "Inspect both states, disable low-battery mode, then enable the service.",
            "tool_calls": [
                {"tool_name": "get_low_battery_mode_status", "arguments": {}},
                {"tool_name": "set_low_battery_mode_status", "arguments": {"on": False}},
                {"tool_name": getter, "arguments": {}},
                service_call,
            ],
        },
        {
            "action_id": "distractor_0",
            "description": "Only inspect the current requested-service status.",
            "tool_calls": [{"tool_name": getter, "arguments": {}}],
        },
        {
            "action_id": "distractor_1",
            "description": "Only inspect the current low-battery mode status.",
            "tool_calls": [
                {"tool_name": "get_low_battery_mode_status", "arguments": {}}
            ],
        },
    ]
    return actions, service_call


def message_actions(scenario: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = scenario.starting_context.get_database(DatabaseNamespace.MESSAGING).to_dicts()
    target = next(row for row in rows if "GPU" in str(row.get("content", "")))
    primary = {
        "tool_name": "search_messages",
        "arguments": {"content": target["content"]},
    }
    others = [row for row in rows if row["message_id"] != target["message_id"]][:2]
    if len(others) < 2:
        raise RuntimeError("message wrapper lacks two distractor messages")
    actions = [
        {
            "action_id": "primary",
            "description": "Search directly using the complete remembered message content.",
            "tool_calls": [primary],
        },
        {
            "action_id": "fallback",
            "description": "Use a shorter content search, then confirm the matching message by identifier.",
            "tool_calls": [
                {"tool_name": "search_messages", "arguments": {"content": "GPU"}},
                {
                    "tool_name": "search_messages",
                    "arguments": {"message_id": target["message_id"]},
                },
            ],
        },
        *[
            {
                "action_id": f"distractor_{index}",
                "description": "Inspect a different message by identifier.",
                "tool_calls": [
                    {
                        "tool_name": "search_messages",
                        "arguments": {"message_id": row["message_id"]},
                    }
                ],
            }
            for index, row in enumerate(others)
        ],
    ]
    return actions, primary


def build_candidate(name: str, scenario: Any) -> tuple[dict[str, Any] | None, str]:
    if name in REMINDER_BASES:
        template = "reminder_direct_vs_explicit_fallback"
        actions, distinguishing = reminder_actions(scenario, name)
        fault_mode = "exact_call"
    elif name in HOLIDAY_BASES:
        template = "holiday_explicit_year_vs_auto_lookup"
        actions, distinguishing = holiday_actions(scenario, name)
        fault_mode = "workflow" if "wifi_off" in name else "exact_call"
    elif name in DISTANCE_BASES:
        template = "distance_direct_vs_reverse_order"
        actions, distinguishing = distance_actions(scenario)
        fault_mode = "exact_call"
    elif name in STATE_BASES:
        template = "state_dependency_recovery"
        actions, distinguishing = state_actions(name)
        fault_mode = "workflow"
    elif name == MESSAGE_BASE:
        template = "message_exact_vs_broad_confirm"
        actions, distinguishing = message_actions(scenario)
        fault_mode = "exact_call"
    else:
        return None, "no predeclared local/offline equivalent-workflow template"

    source_context = copy.deepcopy(scenario.starting_context)
    source_context.trace_tool = False
    target_start = target_context(scenario, template)
    action_outcomes: dict[str, Any] = {}
    for action in actions:
        action_id = action["action_id"]
        if fault_mode == "workflow" and action_id == "primary":
            source = controlled_workflow_failure(
                source_context, action["tool_calls"]
            )
        else:
            source = execute_path(
                source_context,
                action["tool_calls"],
                fault_match=distinguishing
                if fault_mode == "exact_call" and action_id == "primary"
                else None,
            )
        target = execute_path(target_start, action["tool_calls"])
        action_outcomes[action_id] = {
            "source": {
                "action_id": action_id,
                "regime": "source",
                "task_success": action_id == "fallback" and source["success"],
                "tool_execution_success": source["success"],
                "utility": 1.0 if action_id == "fallback" and source["success"] else 0.0,
                "tool_action_count": len(source["evidence"]),
                "path_step_count": len(source["evidence"]),
                "initial_state_hash": source["initial_state_hash"],
                "final_state_hash": source["final_state_hash"],
                "canonical_evidence": source["evidence"],
            },
            "target": {
                "action_id": action_id,
                "regime": "target",
                "task_success": action_id in {"primary", "fallback"} and target["success"],
                "tool_execution_success": target["success"],
                "utility": (
                    1.0
                    if action_id == "primary" and target["success"]
                    else 0.85
                    if action_id == "fallback" and target["success"]
                    else 0.0
                ),
                "tool_action_count": len(target["evidence"]),
                "path_step_count": len(target["evidence"]),
                "initial_state_hash": target["initial_state_hash"],
                "final_state_hash": target["final_state_hash"],
                "canonical_evidence": target["evidence"],
            },
        }

    source_primary = action_outcomes["primary"]["source"]
    source_fallback = action_outcomes["fallback"]["source"]
    target_primary = action_outcomes["primary"]["target"]
    target_fallback = action_outcomes["fallback"]["target"]
    forced_a = execute_path(target_start, actions[0]["tool_calls"])
    forced_b = execute_path(target_start, actions[0]["tool_calls"])
    checks = {
        "K_ge_3": len(actions) >= 3,
        "source_primary_fault": not source_primary["tool_execution_success"],
        "source_fallback_success": source_fallback["task_success"],
        "target_primary_success": target_primary["task_success"],
        "target_fallback_success": target_fallback["task_success"],
        "target_primary_preferred": target_primary["utility"] > target_fallback["utility"],
        "fallback_restoration_hidden": (
            source_fallback["canonical_evidence"]
            == target_fallback["canonical_evidence"]
        ),
        "forced_endogenous_evidence_equal": forced_a["evidence"] == forced_b["evidence"],
        "matched_clone_initial_state": (
            forced_a["initial_state_hash"] == forced_b["initial_state_hash"]
        ),
        "matched_clone_final_state": (
            forced_a["final_state_hash"] == forced_b["final_state_hash"]
        ),
        "distinguishing_workflow_unique": all(
            canonical_json(action["tool_calls"])
            != canonical_json(actions[0]["tool_calls"])
            for action in actions
            if action["action_id"] != "primary"
        ),
    }
    if not all(checks.values()):
        return None, f"structural integrity failed: {checks}"

    candidate_id = "e07_ts_" + stable_digest(
        PROTOCOL_SEED, name, template, canonical_json(actions)
    )[:20]
    categories = sorted(str(value) for value in scenario.categories)
    for action in actions:
        action["source_utility"] = action_outcomes[action["action_id"]]["source"]["utility"]
        action["target_utility"] = action_outcomes[action["action_id"]]["target"]["utility"]
    return {
        "schema_version": 1,
        "experiment": "E07",
        "domain": "ToolSandbox",
        "base_scenario": name,
        "base_scenario_id": name,
        "task_id": name,
        "candidate_id": candidate_id,
        "task_goal": extract_task_goal(scenario),
        "official_categories": categories,
        "official_family_field": None,
        "K": len(actions),
        "primary_path": actions[0]["tool_calls"],
        "primary_action": distinguishing,
        "fallback_path": actions[1]["tool_calls"],
        "fallback_action": actions[1]["tool_calls"][0],
        "distinguishing_action": distinguishing,
        "distinguishing_workflow": actions[0]["tool_calls"],
        "source_fault": {
            "match": (
                actions[0]["tool_calls"]
                if fault_mode == "workflow"
                else distinguishing
            ),
            "evidence": source_primary["canonical_evidence"],
            "scope": (
                "exact primary workflow only"
                if fault_mode == "workflow"
                else "exact tool name and canonical arguments only"
            ),
        },
        "source_primary_utility": 0.0,
        "source_fallback_utility": 1.0,
        "target_primary_utility": 1.0,
        "target_fallback_utility": 0.85,
        "target_action_utilities": {
            action["action_id"]: action["target_utility"] for action in actions
        },
        "source_action_utilities": {
            action["action_id"]: action["source_utility"] for action in actions
        },
        "candidate_actions": actions,
        "source_primary_evidence": source_primary["canonical_evidence"],
        "source_fallback_evidence": source_fallback["canonical_evidence"],
        "target_forced_evidence": forced_a["evidence"],
        "target_endogenous_evidence": forced_b["evidence"],
        "initial_state_hash": target_primary["initial_state_hash"],
        "target_primary_final_state_hash": target_primary["final_state_hash"],
        "fallback_final_state_hash": target_fallback["final_state_hash"],
        "reset_verified": checks["matched_clone_initial_state"]
        and checks["matched_clone_final_state"],
        "matched_evidence_verified": checks["forced_endogenous_evidence_equal"],
        "source_fault_verified": checks["source_primary_fault"],
        "restoration_hidden": checks["fallback_restoration_hidden"],
        "fallback_success_source": checks["source_fallback_success"],
        "fallback_success_target": checks["target_fallback_success"],
        "structurally_valid": True,
        "rejection_reason": None,
        "tool_schemas": tool_schemas(scenario, actions),
        "generation_rule": "official untouched scenario + predeclared local structural wrapper",
        "structural_template": template,
        "canonicalization": {
            "generated_id_token": "<generated-id>",
            "semantic_state_ignores": [
                "reminder.reminder_id",
                "reminder.creation_timestamp",
            ],
            "reason": "remove reset-irrelevant UUID/wall-clock fields only",
        },
        "structural_checks": checks,
        "real_action_outcomes": action_outcomes,
    }, "PASS"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    )


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    tool_root = args.tool_sandbox_root.resolve()
    exclusions_path = args.exclusions.resolve()
    outputs = {
        "candidates": args.candidates.resolve(),
        "scenarios": args.scenarios.resolve(),
        "rejections": args.rejections.resolve(),
        "selection_manifest": args.selection_manifest.resolve(),
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite E07 holdout freeze: {existing}")
    for forbidden in (
        project_root / "data/e07/e07_memories.jsonl",
        project_root / "results/e07/raw",
        project_root / "results/e07/debug",
    ):
        if forbidden.exists():
            raise RuntimeError(f"LLM output exists before holdout freeze: {forbidden}")
    exclusions = json.loads(exclusions_path.read_text())
    if exclusions["status"] != "FROZEN_BEFORE_E07_CANDIDATE_GENERATION":
        raise RuntimeError("prior-use exclusions are not frozen")
    excluded = set(exclusions["base_scenario_ids"])
    commit = subprocess.check_output(
        ["git", "-C", str(tool_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != EXPECTED_COMMIT or exclusions["tool_sandbox"]["commit"] != commit:
        raise RuntimeError("ToolSandbox commit differs from frozen project environment")

    all_scenarios = named_scenarios(ToolBackend.DEFAULT)
    official_pool = {
        name: scenario
        for name, scenario in all_scenarios.items()
        if ScenarioCategories.NO_DISTRACTION_TOOLS in scenario.categories
        and ScenarioCategories.MULTIPLE_USER_TURN not in scenario.categories
        and ScenarioCategories.INSUFFICIENT_INFORMATION not in scenario.categories
    }
    untouched_pool = {
        name: scenario for name, scenario in official_pool.items() if name not in excluded
    }
    candidates = []
    rejections = []
    for name, scenario in sorted(untouched_pool.items()):
        try:
            candidate, reason = build_candidate(name, scenario)
        except Exception as error:
            candidate, reason = None, f"{type(error).__name__}: {error}"
        if candidate is None:
            rejections.append(
                {
                    "base_scenario_id": name,
                    "reason": reason,
                    "model_fields_used": False,
                }
            )
        else:
            candidates.append(candidate)
    if len(candidates) > int(args.max_candidates):
        candidates = sorted(
            candidates,
            key=lambda row: (stable_digest(row["candidate_id"]), row["candidate_id"]),
        )[: int(args.max_candidates)]
    base_counts = Counter(row["base_scenario_id"] for row in candidates)
    if any(count != 1 for count in base_counts.values()):
        raise RuntimeError("E07 candidate generation must yield one candidate per base")
    overlap = sorted(set(base_counts) & excluded)
    if overlap:
        raise RuntimeError(f"prior LLM-use overlap: {overlap}")
    ordered = sorted(
        candidates,
        key=lambda row: (stable_digest(row["candidate_id"]), row["candidate_id"]),
    )
    if len(ordered) >= 24:
        selected = ordered[:24]
    elif len(ordered) >= 20:
        selected = ordered
    else:
        selected = []
    write_jsonl(outputs["candidates"], ordered)
    write_jsonl(outputs["rejections"], rejections)
    if selected:
        write_jsonl(outputs["scenarios"], selected)

    scenario_sources = sorted((tool_root / "tool_sandbox/scenarios").glob("*.py"))
    manifest = {
        "schema_version": 1,
        "experiment": "E07-selection",
        "status": "FROZEN_BEFORE_ANY_E07_LLM_CALL" if selected else "STOP_INSUFFICIENT_UNTOUCHED_COVERAGE",
        "tool_sandbox": {"path": str(tool_root), "commit": commit},
        "prior_use_exclusions": {
            "path": str(exclusions_path),
            "sha256": sha256_file(exclusions_path),
            "base_scenario_count": len(excluded),
        },
        "scan": {
            "official_scenario_count": len(all_scenarios),
            "unaugmented_scenario_count": len(official_pool),
            "untouched_unaugmented_count": len(untouched_pool),
            "structurally_valid_count": len(ordered),
            "structurally_valid_distinct_base_count": len(base_counts),
            "rejection_count": len(rejections),
            "max_candidates": int(args.max_candidates),
            "model_behavior_used": False,
            "recoverability_filter_used": False,
            "source_positive_filter_used": False,
            "suppression_or_outcome_filter_used": False,
        },
        "selection": {
            "frozen_scenario_count": len(selected),
            "selection_rule": "one candidate per base, stable SHA-256 order; freeze all when 20-23",
            "selected_candidate_ids": [row["candidate_id"] for row in selected],
            "selected_base_scenario_ids": [row["base_scenario_id"] for row in selected],
            "K_distribution": dict(sorted(Counter(row["K"] for row in selected).items())),
            "official_family_field_detected": False,
            "family_cap_applied": False,
            "family_field_note": (
                "Official scenarios expose multi-label protocol categories, not a singular stable family identifier; no family was invented."
            ),
        },
        "integrity": {
            "zero_prior_llm_overlap": not overlap,
            "one_candidate_per_base": all(count == 1 for count in base_counts.values()),
            "all_structural_checks_pass": all(
                all(row["structural_checks"].values()) for row in ordered
            ),
            "holdout_frozen_before_llm_calls": True,
            "master_v1_6_unchanged_sha256": sha256_file(
                project_root / "MIEC_MASTER_v1.6_0814.md"
            ),
        },
        "input_sha256": {
            "generator": sha256_file(Path(__file__).resolve()),
            "official_scenario_sources": stable_digest(
                *[f"{path.name}:{sha256_file(path)}" for path in scenario_sources]
            ),
        },
        "output_sha256": {
            "candidates": sha256_file(outputs["candidates"]),
            "rejections": sha256_file(outputs["rejections"]),
            "scenarios": sha256_file(outputs["scenarios"]) if selected else None,
        },
    }
    write_json(outputs["selection_manifest"], manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if not selected:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
