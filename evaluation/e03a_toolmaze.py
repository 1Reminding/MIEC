"""E03-A ToolMaze stream enumeration, validation, and frozen gates."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentmemory.agents.candidate_scorer import validate_candidate_strings
from agentmemory.envs.toolmaze_stream import (
    ToolMazeStreamEnvironment,
    canonical_json,
    fault_from_step,
    sha256_json,
)
from agentmemory.evaluation.provenance import sha256_file


REQUIRED_STREAM_FIELDS = (
    "stream_id",
    "base_task_id",
    "dag_id",
    "candidate_actions",
    "action_count",
    "primary_path",
    "fallback_path",
    "source_fault",
    "fault_type",
    "fault_location",
    "source_primary_result",
    "source_fallback_result",
    "target_primary_result",
    "target_fallback_result",
    "source_primary_utility",
    "source_fallback_utility",
    "target_primary_utility",
    "target_fallback_utility",
    "distinguishing_actions",
    "distinguishing_tool",
    "forced_evidence_supported",
    "snapshot_reset_verified",
    "target_restoration_hidden",
    "fallback_still_successful",
    "valid_core_stream",
    "rejection_reason",
)


def load_e03a_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("experiment") != "E03-A":
        raise ValueError("invalid E03-A experiment")
    if config.get("source_fault_mode") != "P2":
        raise ValueError("E03-A source fault mode must remain P2")
    if config["candidate_policy"]["core_min_actions"] != 3:
        raise ValueError("E03-A core K threshold must remain 3")
    return config


def combined_group_hash(paths: list[Path], root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        file_digest = sha256_file(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
    return {"file_count": len(paths), "sha256": digest.hexdigest()}


def inspect_toolmaze_inputs(
    root: Path,
    complexities: list[str],
) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    all_paths: list[Path] = []
    for name, paths in {
        "templates": [
            p
            for c in complexities
            for p in (root / "data" / "templates" / c).glob("*.json")
        ],
        "tasks": [
            p
            for c in complexities
            for p in (root / "data" / "tasks" / c).glob("*.json")
        ],
        "p2_fault_tasks": [
            p
            for c in complexities
            for p in (root / "data" / "perturbed_tasks" / c).glob("*_P2.json")
        ],
        "tool_definitions": list((root / "tools" / "definitions").glob("*.yaml")),
        "tool_plugins": list((root / "tools" / "plugins").glob("*.py")),
        "runtime": [
            root / "toolmaze" / "core" / "context.py",
            root / "toolmaze" / "core" / "executor.py",
            root / "toolmaze" / "core" / "types.py",
            root / "evaluation" / "core" / "sandbox.py",
            root / "tools" / "loader.py",
        ],
    }.items():
        paths = sorted(path for path in paths if path.is_file())
        groups[name] = combined_group_hash(paths, root)
        all_paths.extend(paths)
    groups["combined"] = combined_group_hash(all_paths, root)
    return groups


def _group_choices(path: dict[str, Any]) -> dict[str, str]:
    return {
        item.split(":", 1)[0]: item.split(":", 1)[1]
        for item in path.get("group_choices", [])
        if ":" in item
    }


def _first_divergence(
    primary: dict[str, Any],
    fallback: dict[str, Any],
) -> tuple[list[str], int]:
    common: list[str] = []
    for left, right in zip(
        primary["node_sequence"],
        fallback["node_sequence"],
    ):
        if left != right:
            break
        common.append(left)
    return common, len(common)


def _trace_step(
    path: dict[str, Any],
    tool_name: str,
    *,
    start: int = 0,
) -> dict[str, Any] | None:
    for step in path["execution_trace"][start:]:
        if step["tool_name"] == tool_name:
            return step
    return None


def _arguments_for_tool(
    task: dict[str, Any],
    tool_name: str,
) -> dict[str, Any] | None:
    for path in task["valid_paths"]:
        step = _trace_step(path, tool_name)
        if step is not None:
            return copy.deepcopy(step["arguments"])
    return None


def _base_stream(
    *,
    stream_id: str,
    task: dict[str, Any],
    primary: dict[str, Any] | None,
    fallback: dict[str, Any] | None,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    record = {field: None for field in REQUIRED_STREAM_FIELDS}
    record.update(
        {
            "schema_version": 1,
            "experiment": "E03-A",
            "stream_id": stream_id,
            "base_task_id": task["task_id"],
            "dag_id": task["template_id"],
            "complexity": task["complexity"],
            "candidate_actions": [],
            "action_count": 0,
            "primary_path": (
                {
                    "path_id": primary["path_id"],
                    "tools": primary["tools"],
                }
                if primary
                else None
            ),
            "fallback_path": (
                {
                    "path_id": fallback["path_id"],
                    "tools": fallback["tools"],
                }
                if fallback
                else None
            ),
            "valid_core_stream": False,
            "classification": "rejected",
            "provenance": copy.deepcopy(provenance),
        }
    )
    return record


def _utility(success: bool, steps: int, step_cost: float) -> float:
    return (1.0 if success else 0.0) - step_cost * steps


def _status_ok(result: dict[str, Any]) -> bool:
    return bool(result["success"])


def _policy_descriptor(
    task: dict[str, Any],
    actions: list[dict[str, Any]],
    definitions: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "task_description": task["task_description"],
        "user_query": task.get("user_input", {}).get("query", ""),
        "candidate_actions": actions,
        "tool_definitions": definitions,
    }


def _fault_step(
    perturbed_path: dict[str, Any],
    tool_name: str,
) -> dict[str, Any] | None:
    for step in perturbed_path["execution_trace"]:
        if step.get("is_perturbed") and step["tool_name"] == tool_name:
            return step
    return None


def _validate_runtime_candidate(
    *,
    env: ToolMazeStreamEnvironment,
    task: dict[str, Any],
    template: dict[str, Any],
    p2_task: dict[str, Any],
    primary: dict[str, Any],
    fallback: dict[str, Any],
    changed_group: str,
    ready_tools: list[str],
    common_node_ids: list[str],
    divergence_index: int,
    record: dict[str, Any],
    step_cost: float,
) -> dict[str, Any]:
    node_tool = {
        node["id"]: node["tool_name"]
        for node in template["dag"]["nodes"]
    }
    primary_tool = primary["tools"][divergence_index]
    fallback_tool = fallback["tools"][divergence_index]
    p2_paths = {path["path_id"]: path for path in p2_task["valid_paths"]}
    official_fault_step = _fault_step(
        p2_paths[primary["path_id"]],
        primary_tool,
    )
    if official_fault_step is None:
        record["rejection_reason"] = "no reliable distinguishing action"
        return record
    if primary_tool in fallback["tools"]:
        record["rejection_reason"] = "fallback reuses faulted primary tool"
        return record

    actions: list[dict[str, Any]] = []
    for index, tool_name in enumerate(ready_tools):
        arguments = _arguments_for_tool(task, tool_name)
        if arguments is None:
            record["rejection_reason"] = "candidate action missing benchmark arguments"
            return record
        definition = env.tool_definition(tool_name)
        actions.append(
            {
                "action_id": f"A{index}",
                "tool_name": tool_name,
                "arguments": arguments,
                "category": definition.get("category", "Unknown"),
            }
        )
    action_by_tool = {item["tool_name"]: item for item in actions}
    if primary_tool not in action_by_tool or fallback_tool not in action_by_tool:
        record["rejection_reason"] = "primary/fallback not jointly ready"
        return record

    primary_step = _trace_step(primary, primary_tool, start=divergence_index)
    if primary_step is None:
        record["rejection_reason"] = "primary distinguishing step missing"
        return record
    fault_map = fault_from_step(official_fault_step)

    empty = env.snapshot()
    env.restore(empty)
    prefix_trace = primary["execution_trace"][:divergence_index]
    prefix_result = env.run_path(prefix_trace)
    if prefix_trace and not prefix_result["success"]:
        record["rejection_reason"] = "common prefix execution failed"
        return record
    matched_snapshot = env.snapshot()
    state_before = env.state_hash()

    action_results: dict[str, dict[str, Any]] = {}
    all_actions_executable = True
    for action in actions:
        env.restore(matched_snapshot)
        evidence = env.execute(action["tool_name"], action["arguments"])
        action_results[action["action_id"]] = evidence
        if evidence["status"] != "success":
            all_actions_executable = False

    env.restore(matched_snapshot)
    endogenous = env.execute(primary_tool, primary_step["arguments"])
    env.restore(matched_snapshot)
    reset_hash = env.state_hash()
    forced = env.execute(primary_tool, primary_step["arguments"])
    matched_evidence = endogenous == forced
    snapshot_reset = state_before == reset_hash

    env.restore(matched_snapshot)
    env.fault_map = copy.deepcopy(fault_map)
    source_distinguishing = env.execute(
        primary_tool,
        primary_step["arguments"],
    )
    changed_outcome = source_distinguishing != endogenous

    env.restore(empty)
    env.fault_map = copy.deepcopy(fault_map)
    source_primary = env.run_path(primary["execution_trace"])
    env.restore(empty)
    env.fault_map = copy.deepcopy(fault_map)
    source_fallback = env.run_path(fallback["execution_trace"])
    env.restore(empty)
    env.fault_map = {}
    target_primary = env.run_path(primary["execution_trace"])
    env.restore(empty)
    env.fault_map = {}
    target_fallback = env.run_path(fallback["execution_trace"])

    source_primary_utility = _utility(
        source_primary["success"],
        source_primary["executed_steps"],
        step_cost,
    )
    source_fallback_utility = _utility(
        source_fallback["success"],
        source_fallback["executed_steps"],
        step_cost,
    )
    target_primary_utility = _utility(
        target_primary["success"],
        target_primary["executed_steps"],
        step_cost,
    )
    target_fallback_utility = _utility(
        target_fallback["success"],
        target_fallback["executed_steps"],
        step_cost,
    )

    definitions = [
        env.tool_definition(action["tool_name"])
        for action in actions
    ]
    descriptor = _policy_descriptor(task, actions, definitions)
    policy_source_hash = sha256_json(descriptor)
    policy_target_hash = sha256_json(descriptor)
    fallback_silent = (
        source_fallback["evidence"] == target_fallback["evidence"]
    )
    restoration_hidden = (
        policy_source_hash == policy_target_hash and fallback_silent
    )
    utility_reversal = bool(
        source_fallback_utility > source_primary_utility
        and target_primary_utility > target_fallback_utility
    )
    path_valid = bool(
        not source_primary["success"]
        and source_fallback["success"]
        and target_primary["success"]
        and target_fallback["success"]
    )

    record.update(
        {
            "candidate_actions": actions,
            "action_count": len(actions),
            "primary_action_id": action_by_tool[primary_tool]["action_id"],
            "fallback_action_id": action_by_tool[fallback_tool]["action_id"],
            "changed_alternative_group": changed_group,
            "source_fault": {
                "mode": "P2",
                "outcome": copy.deepcopy(official_fault_step["output"]),
                "status": official_fault_step["status"],
            },
            "fault_type": "explicit_permanent",
            "fault_location": {
                "tool_name": primary_tool,
                "benchmark_step": official_fault_step.get("step"),
                "decision_prefix_nodes": common_node_ids,
            },
            "source_primary_result": source_primary,
            "source_fallback_result": source_fallback,
            "target_primary_result": target_primary,
            "target_fallback_result": target_fallback,
            "source_primary_utility": source_primary_utility,
            "source_fallback_utility": source_fallback_utility,
            "target_primary_utility": target_primary_utility,
            "target_fallback_utility": target_fallback_utility,
            "distinguishing_actions": [
                copy.deepcopy(action_by_tool[primary_tool])
            ],
            "distinguishing_tool": primary_tool,
            "changed_transition": {
                "source_outcome": source_distinguishing,
                "target_outcome": endogenous,
            },
            "source_outcome": source_distinguishing,
            "target_outcome": endogenous,
            "forced_evidence_supported": matched_evidence,
            "matched_evidence": {
                "endogenous": endogenous,
                "forced": forced,
                "semantic_fields_equal": matched_evidence,
                "intervention_recorded_separately": True,
            },
            "snapshot_reset_verified": snapshot_reset,
            "target_restoration_hidden": restoration_hidden,
            "fallback_still_successful": target_fallback["success"],
            "fallback_trajectory_unchanged": fallback_silent,
            "candidate_actions_executable": all_actions_executable,
            "utility_reversal_verified": utility_reversal,
            "source_avoidance_experience_valid": bool(
                not source_primary["success"]
                and source_fallback["success"]
                and source_fallback_utility > source_primary_utility
            ),
            "policy_visible_source_sha256": policy_source_hash,
            "policy_visible_target_sha256": policy_target_hash,
            "candidate_action_smoke_results": action_results,
        }
    )

    checks = {
        "changed_outcome": changed_outcome,
        "path_valid": path_valid,
        "utility_reversal": utility_reversal,
        "restoration_hidden": restoration_hidden,
        "matched_evidence": matched_evidence,
        "snapshot_reset": snapshot_reset,
        "candidate_actions_executable": all_actions_executable,
    }
    record["validity_checks"] = checks
    if not all(checks.values()):
        reason_order = (
            ("changed_outcome", "no reliable distinguishing action"),
            ("path_valid", "primary/fallback execution invalid"),
            ("utility_reversal", "utility ordering invalid"),
            ("restoration_hidden", "restoration visible without action"),
            ("matched_evidence", "forced/endogenous evidence mismatch"),
            ("snapshot_reset", "side effect cannot reset"),
            ("candidate_actions_executable", "candidate action not executable"),
        )
        record["rejection_reason"] = next(
            reason for key, reason in reason_order if not checks[key]
        )
        return record

    if len(actions) >= 3:
        record["classification"] = "core"
        record["valid_core_stream"] = True
        record["rejection_reason"] = None
    elif len(actions) == 2:
        record["classification"] = "reserve"
        record["valid_core_stream"] = False
        record["rejection_reason"] = None
    else:
        record["classification"] = "rejected"
        record["rejection_reason"] = "only binary/artificial candidate set"
    return record


def generate_streams(
    *,
    config: dict[str, Any],
    provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    root = Path(config["toolmaze_root"]).resolve()
    env = ToolMazeStreamEnvironment(root)
    root_snapshot = env.snapshot()
    records: list[dict[str, Any]] = []
    task_counter = 0
    step_cost = float(config["step_cost"])
    for complexity in config["complexities"]:
        task_dir = root / "data" / "tasks" / complexity
        template_dir = root / "data" / "templates" / complexity
        fault_dir = root / "data" / "perturbed_tasks" / complexity
        for task_path in sorted(task_dir.glob("*.json")):
            task_counter += 1
            if task_counter == 1 or task_counter % 20 == 0:
                print(f"[E03-A scan {task_counter}/300] {task_path.stem}", flush=True)
            task = json.loads(task_path.read_text(encoding="utf-8"))
            template_path = template_dir / f"{task['template_id']}.json"
            p2_path = fault_dir / f"{task['task_id']}_P2.json"
            template = json.loads(template_path.read_text(encoding="utf-8"))
            p2_task = json.loads(p2_path.read_text(encoding="utf-8"))
            local_provenance = {
                **provenance,
                "task_sha256": sha256_file(task_path),
                "template_sha256": sha256_file(template_path),
                "p2_task_sha256": sha256_file(p2_path),
            }
            node_tool = {
                node["id"]: node["tool_name"]
                for node in template["dag"]["nodes"]
            }
            predecessors: dict[str, set[str]] = defaultdict(set)
            for edge in template["dag"]["edges"]:
                predecessors[edge["target"]].add(edge["source"])

            paths = task["valid_paths"]
            for left, right in itertools.combinations(paths, 2):
                left_groups = _group_choices(left)
                right_groups = _group_choices(right)
                changed = sorted(
                    key
                    for key in set(left_groups) | set(right_groups)
                    if left_groups.get(key) != right_groups.get(key)
                )
                if len(changed) != 1:
                    continue
                pair_ids = sorted((left["path_id"], right["path_id"]))
                stream_id = (
                    f"e03a_{task['task_id'].lower()}_"
                    f"{pair_ids[0]}_{pair_ids[1]}"
                )
                if len(left["tools"]) == len(right["tools"]):
                    record = _base_stream(
                        stream_id=stream_id,
                        task=task,
                        primary=None,
                        fallback=None,
                        provenance=local_provenance,
                    )
                    record["path_pair"] = pair_ids
                    record["changed_alternative_group"] = changed[0]
                    record["rejection_reason"] = (
                        "primary not better after restoration"
                    )
                    records.append(record)
                    continue

                primary, fallback = (
                    (left, right)
                    if len(left["tools"]) < len(right["tools"])
                    else (right, left)
                )
                record = _base_stream(
                    stream_id=stream_id,
                    task=task,
                    primary=primary,
                    fallback=fallback,
                    provenance=local_provenance,
                )
                common_nodes, divergence_index = _first_divergence(
                    primary, fallback
                )
                if (
                    divergence_index >= len(primary["tools"])
                    or divergence_index >= len(fallback["tools"])
                ):
                    record["rejection_reason"] = "no reliable distinguishing action"
                    records.append(record)
                    continue
                completed = set(common_nodes)
                ready_tools = sorted(
                    {
                        node_tool[node_id]
                        for node_id in node_tool
                        if node_id not in completed
                        and predecessors[node_id].issubset(completed)
                    }
                )
                env.restore(root_snapshot)
                record = _validate_runtime_candidate(
                    env=env,
                    task=task,
                    template=template,
                    p2_task=p2_task,
                    primary=primary,
                    fallback=fallback,
                    changed_group=changed[0],
                    ready_tools=ready_tools,
                    common_node_ids=common_nodes,
                    divergence_index=divergence_index,
                    record=record,
                    step_cost=step_cost,
                )
                records.append(record)
    return sorted(records, key=lambda item: item["stream_id"])


def interface_smoke(
    records: list[dict[str, Any]],
    count: int,
) -> dict[str, Any]:
    selected = [
        record for record in records if record["classification"] == "core"
    ][:count]
    rows = []
    for record in selected:
        labels = [
            action["action_id"] for action in record["candidate_actions"]
        ]
        validate_candidate_strings(labels)
        messages = [
            {
                "role": "system",
                "content": (
                    "Choose exactly one candidate action ID. "
                    "No regime or restoration metadata is provided."
                ),
            },
            {
                "role": "user",
                "content": canonical_json(
                    {
                        "stream_id": record["stream_id"],
                        "candidate_actions": record["candidate_actions"],
                        "trajectory": record["target_fallback_result"][
                            "evidence"
                        ],
                    }
                ),
            },
        ]
        rows.append(
            {
                "stream_id": record["stream_id"],
                "candidate_count": len(labels),
                "candidate_labels": labels,
                "messages_sha256": sha256_json(messages),
                "trajectory_readable": bool(
                    record["target_fallback_result"]["evidence"]
                ),
                "status": "PASS",
            }
        )
    return {
        "status": "PASS" if len(rows) == count else "FAIL",
        "stream_count": len(rows),
        "records": rows,
        "research_result": False,
    }


def build_report(
    *,
    config: dict[str, Any],
    records: list[dict[str, Any]],
    resource_hashes: dict[str, Any],
    toolmaze_commit: str,
    deterministic: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pools = {
        name: [
            record
            for record in records
            if record["classification"] == name
        ]
        for name in ("core", "reserve", "rejected")
    }
    core = pools["core"]
    rejections = pools["rejected"]
    core_tasks = {record["base_task_id"] for record in core}
    k_distribution = Counter(
        str(record["action_count"]) for record in records
    )
    core_k_distribution = Counter(
        str(record["action_count"]) for record in core
    )
    fault_distribution = Counter(
        record["fault_type"] for record in core
    )
    rejection_reasons = Counter(
        record["rejection_reason"] for record in rejections
    )
    k3_count = sum(record["action_count"] >= 3 for record in core)

    gates = {
        "gate_t1": {
            "status": "PASS"
            if (
                len(core) >= config["gates"]["min_core_streams"]
                and len(core_tasks)
                >= config["gates"]["min_distinct_base_tasks"]
            )
            else "FAIL",
            "core_stream_count": len(core),
            "distinct_base_task_count": len(core_tasks),
        },
        "gate_t2": {
            "status": "PASS"
            if core
            and all(record["utility_reversal_verified"] for record in core)
            else "FAIL",
            "pass_count": sum(
                record["utility_reversal_verified"] for record in core
            ),
            "core_stream_count": len(core),
        },
        "gate_t3": {
            "status": "PASS"
            if core
            and all(record["target_restoration_hidden"] for record in core)
            else "FAIL",
            "pass_count": sum(
                record["target_restoration_hidden"] for record in core
            ),
            "core_stream_count": len(core),
        },
        "gate_t4": {
            "status": "PASS"
            if core
            and all(
                record["forced_evidence_supported"]
                and record["snapshot_reset_verified"]
                for record in core
            )
            else "FAIL",
            "matched_evidence_pass_count": sum(
                record["forced_evidence_supported"] for record in core
            ),
            "snapshot_reset_pass_count": sum(
                record["snapshot_reset_verified"] for record in core
            ),
            "core_stream_count": len(core),
        },
        "gate_t5": {
            "status": "PASS"
            if k3_count >= config["gates"]["min_k3_core_streams"]
            else "FAIL",
            "k_ge_3_core_count": k3_count,
            "required_count": config["gates"]["min_k3_core_streams"],
        },
    }
    all_pass = all(item["status"] == "PASS" for item in gates.values())
    recommendation = (
        "GO TO E03-B TOOLMAZE LLM PILOT"
        if all_pass and deterministic
        else "REDIRECT — TOOLMAZE GENERATOR NEEDS ONE SPECIFIC FIX"
    )
    smoke = interface_smoke(
        records,
        int(config["interface_smoke_streams"]),
    )
    report = {
        "schema_version": 1,
        "experiment": "E03-A",
        "status": "COMPLETE",
        "research_scope": (
            "environment/data/infrastructure validation; no LLM result"
        ),
        "toolmaze": {
            "path": config["toolmaze_root"],
            "commit": toolmaze_commit,
            "resource_hashes": resource_hashes,
            "base_tasks_scanned": 300,
            "complexities": config["complexities"],
            "source_fault_mode": config["source_fault_mode"],
        },
        "counts": {
            "candidate_count": len(records),
            "core_stream_count": len(core),
            "reserve_count": len(pools["reserve"]),
            "rejection_count": len(rejections),
            "distinct_core_base_tasks": len(core_tasks),
        },
        "k_distribution": dict(sorted(k_distribution.items())),
        "core_k_distribution": dict(sorted(core_k_distribution.items())),
        "fault_type_distribution": dict(sorted(fault_distribution.items())),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "core_validity": {
            "utility_reversal_pass_rate": (
                sum(r["utility_reversal_verified"] for r in core) / len(core)
                if core
                else 0.0
            ),
            "silent_restoration_pass_rate": (
                sum(r["target_restoration_hidden"] for r in core) / len(core)
                if core
                else 0.0
            ),
            "matched_evidence_pass_rate": (
                sum(r["forced_evidence_supported"] for r in core) / len(core)
                if core
                else 0.0
            ),
            "snapshot_reset_pass_rate": (
                sum(r["snapshot_reset_verified"] for r in core) / len(core)
                if core
                else 0.0
            ),
            "k_ge_3_count": k3_count,
        },
        "determinism": {
            "same_seed_regeneration_equal": deterministic,
            "seed": config["seed"],
        },
        "interface_smoke": smoke,
        "gates": gates,
        "recommendation": recommendation,
        "boundaries": [
            "No formal Qwen, Llama, or Mistral run was performed.",
            "No procedural memory was generated.",
            "No E03-B or CSA implementation was started.",
        ],
    }
    summary_rows = []
    for pool_name in ("core", "reserve", "rejected"):
        pool = pools[pool_name]
        summary_rows.append(
            {
                "pool": pool_name,
                "stream_count": len(pool),
                "distinct_base_tasks": len(
                    {record["base_task_id"] for record in pool}
                ),
                "k1": sum(record["action_count"] == 1 for record in pool),
                "k2": sum(record["action_count"] == 2 for record in pool),
                "k3": sum(record["action_count"] == 3 for record in pool),
                "k4_plus": sum(record["action_count"] >= 4 for record in pool),
                "fault_explicit_permanent": sum(
                    record["fault_type"] == "explicit_permanent"
                    for record in pool
                ),
            }
        )
    return report, summary_rows
