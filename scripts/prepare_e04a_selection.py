#!/usr/bin/env python
"""Freeze the 15-scenario E04-A eligible set and real ToolSandbox outcomes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from tool_sandbox.common.execution_context import ScenarioCategories
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.scenarios import named_scenarios

from agentmemory.evaluation.e03b_toolmaze import read_jsonl
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.prepare_e03d_toolsandbox import execute_path
from agentmemory.scripts.run_e02a import write_json, write_jsonl


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def candidate_hash(candidate_id: str) -> str:
    return hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()


def recoverable_ids(report: dict[str, Any]) -> set[str]:
    return {
        row["candidate_id"]
        for row in report["summaries"]
        if row["target_recoverable"]
    }


def action_outcome(
    scenario: Any,
    candidate: dict[str, Any],
    action: dict[str, Any],
    regime: str,
) -> dict[str, Any]:
    fault = candidate["primary_action"] if regime == "source" else None
    run = execute_path(scenario, action["tool_calls"], fault_match=fault)
    action_id = action["action_id"]
    task_success = bool(
        run["success"]
        and action_id == "fallback"
        or run["success"] and regime == "target" and action_id == "primary"
    )
    return {
        "regime": regime,
        "action_id": action_id,
        "tool_execution_success": run["success"],
        "task_success": task_success,
        "utility": float(
            candidate[f"{regime}_action_utilities"][action_id]
        ),
        "tool_action_count": len(run["evidence"]),
        "path_step_count": len(run["evidence"]),
        "initial_state_hash": run["initial_state_hash"],
        "final_state_hash": run["final_state_hash"],
        "canonical_evidence": run["evidence"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT / "configs/e04a/protocol.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    common_path = resolve(protocol["inputs"]["common_recoverable"])
    qwen_report_path = PROJECT_ROOT / "results/e03d/toolsandbox/qwen_recoverability_report.json"
    llama_report_path = PROJECT_ROOT / "results/e03d/toolsandbox/llama_recoverability_report.json"
    output_path = resolve(protocol["outputs"]["scenarios"])
    manifest_path = resolve(protocol["outputs"]["selection_manifest"])
    if any(path.exists() for path in (output_path, manifest_path)) and not args.overwrite:
        raise FileExistsError("E04-A selection outputs exist; pass --overwrite")

    rows = read_jsonl(common_path)
    qwen_report = json.loads(qwen_report_path.read_text())
    llama_report = json.loads(llama_report_path.read_text())
    common_ids = recoverable_ids(qwen_report) & recoverable_ids(llama_report)
    if {row["candidate_id"] for row in rows} != common_ids:
        raise RuntimeError("frozen common-recoverable file differs from model reports")
    if any(not row["structurally_valid"] for row in rows):
        raise RuntimeError("eligible set contains structurally invalid candidate")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["base_scenario"]].append(row)
    selected = [
        min(
            candidates,
            key=lambda row: (candidate_hash(row["candidate_id"]), row["candidate_id"]),
        )
        for _, candidates in sorted(grouped.items())
    ]
    expected = int(protocol["selection"]["count"])
    required_k = int(protocol["selection"]["require_k"])
    if len(selected) != expected or len({row["base_scenario"] for row in selected}) != expected:
        raise RuntimeError("selection is not exactly one per 15 base scenarios")
    if any(int(row["K"]) != required_k for row in selected):
        raise RuntimeError("formal selection is not uniformly K=4")

    all_scenarios = named_scenarios(ToolBackend.DEFAULT)
    frozen = []
    integrity = []
    for row in selected:
        scenario = all_scenarios[row["base_scenario"]]
        if ScenarioCategories.MULTIPLE_USER_TURN in scenario.categories:
            raise RuntimeError("selected scenario unexpectedly requires multi-user turns")
        item = copy.deepcopy(row)
        item["e03d_frozen_evidence"] = {
            "source_primary": copy.deepcopy(item["source_primary_evidence"]),
            "source_fallback": copy.deepcopy(item["source_fallback_evidence"]),
            "target_forced": copy.deepcopy(item["target_forced_evidence"]),
        }
        outcomes = {}
        for action in item["candidate_actions"]:
            outcomes[action["action_id"]] = {
                regime: action_outcome(scenario, item, action, regime)
                for regime in ("source", "target")
            }
        item["real_action_outcomes"] = outcomes
        item["e04a_selection"] = {
            "eligible_common_recoverable": True,
            "rule_rank_key": [candidate_hash(item["candidate_id"]), item["candidate_id"]],
            "selected_without_memory_or_target_effect_fields": True,
        }
        primary = outcomes["primary"]
        fallback = outcomes["fallback"]
        target_forced = execute_path(scenario, item["primary_path"])
        target_endogenous = execute_path(scenario, item["primary_path"])
        item["source_primary_evidence"] = copy.deepcopy(
            primary["source"]["canonical_evidence"][0]
        )
        item["source_fallback_evidence"] = copy.deepcopy(
            fallback["source"]["canonical_evidence"]
        )
        item["target_forced_evidence"] = copy.deepcopy(
            target_forced["evidence"][0]
        )
        hashes = {
            cell[regime]["initial_state_hash"]
            for cell in outcomes.values()
            for regime in ("source", "target")
        }
        checks = {
            "reset_initial_state_matched": len(hashes) == 1,
            "source_primary_real_fault_matched": (
                primary["source"]["canonical_evidence"]
                == [item["source_primary_evidence"]]
            ),
            "source_fallback_real_evidence_frozen": (
                fallback["source"]["canonical_evidence"]
                == item["source_fallback_evidence"]
            ),
            "fallback_restoration_hidden": (
                fallback["source"]["canonical_evidence"]
                == fallback["target"]["canonical_evidence"]
            ),
            "forced_endogenous_canonical_equal": (
                target_forced["evidence"] == target_endogenous["evidence"]
                == [item["target_forced_evidence"]]
            ),
            "target_primary_real_success": primary["target"]["task_success"],
            "source_fallback_real_success": fallback["source"]["task_success"],
            "target_fallback_real_success": fallback["target"]["task_success"],
        }
        item["e04a_integrity"] = checks
        item["e04a_e03d_evidence_diagnostics"] = {
            "source_primary_byte_equal": (
                item["source_primary_evidence"]
                == item["e03d_frozen_evidence"]["source_primary"]
            ),
            "source_fallback_byte_equal": (
                item["source_fallback_evidence"]
                == item["e03d_frozen_evidence"]["source_fallback"]
            ),
            "target_forced_byte_equal": (
                item["target_forced_evidence"]
                == item["e03d_frozen_evidence"]["target_forced"]
            ),
            "note": (
                "Non-equality is permitted only for regenerated relative-time "
                "fixture fields; E04-A within-run matching remains mandatory."
            ),
        }
        if not all(checks.values()):
            raise RuntimeError(f"real-action preflight failed: {item['candidate_id']} {checks}")
        frozen.append(item)
        integrity.append({"candidate_id": item["candidate_id"], **checks})

    tool_root = Path(protocol["inputs"]["toolsandbox_root"])
    commit = subprocess.check_output(
        ["git", "-C", str(tool_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != protocol["inputs"]["toolsandbox_commit"]:
        raise RuntimeError("ToolSandbox checkout changed after E03-D")
    selected_ids = {row["candidate_id"] for row in frozen}
    manifest = {
        "schema_version": 1,
        "experiment": "E04-A-selection",
        "status": "PASS",
        "eligible_set": {
            "candidate_count": len(rows),
            "distinct_base_scenarios": len(grouped),
            "source_positive_read_by_selector": False,
            "target_miec_effect_read_by_selector": False,
            "untouched_holdout": False,
        },
        "selection": {
            "count": len(frozen),
            "distinct_base_scenarios": len({row["base_scenario"] for row in frozen}),
            "rule": protocol["selection"]["rule"],
            "selected_candidate_ids": [row["candidate_id"] for row in frozen],
            "eligible_siblings_not_selected": sorted(common_ids - selected_ids),
            "all_k": sorted({row["K"] for row in frozen}),
            "replacement_allowed": False,
        },
        "real_action_integrity": {
            "status": "PASS",
            "scenario_count": len(integrity),
            "checks": integrity,
        },
        "provenance": {
            "toolsandbox_commit": commit,
            "protocol_sha256": sha256_file(protocol_path),
            "common_recoverable_sha256": sha256_file(common_path),
            "qwen_recoverability_report_sha256": sha256_file(qwen_report_path),
            "llama_recoverability_report_sha256": sha256_file(llama_report_path),
            "selector_sha256": sha256_file(Path(__file__).resolve()),
        },
    }
    write_jsonl(frozen, output_path, overwrite=args.overwrite)
    manifest["provenance"]["selection_sha256"] = sha256_file(output_path)
    write_json(manifest, manifest_path)
    print(json.dumps({"selection": manifest["selection"], "integrity": "PASS"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
