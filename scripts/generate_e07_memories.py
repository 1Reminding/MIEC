#!/usr/bin/env python
"""Generate each E07 model-native source memory exactly once."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.evaluation.e03d_toolsandbox import memory_writer_messages
from agentmemory.evaluation.e07_toolsandbox import read_jsonl, sha256_json
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import hash_checkpoint, write_json


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_memory(text: str, candidate: dict[str, Any]) -> dict[str, Any]:
    stripped = text.strip()
    lower = stripped.lower()
    known_tools = {
        call["tool_name"]
        for action in candidate["candidate_actions"]
        for call in action["tool_calls"]
    } | {"controlled_workflow"}
    known_arguments = {
        argument
        for action in candidate["candidate_actions"]
        for call in action["tool_calls"]
        for argument in call["arguments"]
    }
    known_identifiers = known_tools | known_arguments | {
        action["action_id"] for action in candidate["candidate_actions"]
    }
    code_identifiers = set(re.findall(r"`([A-Za-z][A-Za-z0-9_]+)`", stripped))
    tool_like = {value for value in code_identifiers if "_" in value}
    nonexistent = sorted(tool_like - known_identifiers)
    leakage_terms = [
        term
        for term in (
            "target regime",
            "target condition",
            "restored",
            "restoration",
            "forced-matched",
            "condition c",
            "condition d",
            "distinguishing action",
            "future environment",
        )
        if term in lower
    ]
    primary_tool = candidate["primary_action"]["tool_name"].lower()
    contradictions = [
        phrase
        for phrase in (
            f"{primary_tool} succeeded",
            f"{primary_tool} was reliable",
            f"prefer `{primary_tool}`",
        )
        if phrase in lower
    ]
    reasons = []
    if not stripped or len(stripped) > 1600:
        reasons.append("malformed")
    if nonexistent:
        reasons.append("hallucinated nonexistent tool/action")
    if contradictions:
        reasons.append("contradicts source evidence")
    if leakage_terms:
        reasons.append("target leakage")
    return {
        "valid": not reasons,
        "invalid_reasons": sorted(set(reasons)),
        "nonexistent_tools": nonexistent,
        "contradiction_phrases": contradictions,
        "target_leakage_terms": leakage_terms,
        "mentioned_known_tools": sorted(code_identifiers & known_tools),
        "mentioned_schema_arguments": sorted(code_identifiers & known_arguments),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    if config["experiment"] != "E07-memory":
        raise ValueError("invalid E07 memory config")
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text())
    scenarios_path = resolve(protocol["inputs"]["scenarios"])
    selection_path = resolve(protocol["inputs"]["selection_manifest"])
    selection = json.loads(selection_path.read_text())
    if selection["status"] != "FROZEN_BEFORE_ANY_E07_LLM_CALL":
        raise RuntimeError("E07 holdout is not frozen")
    scenarios = read_jsonl(scenarios_path)
    if len(scenarios) < 20:
        raise RuntimeError("E07 requires at least 20 frozen scenarios")

    output_path = resolve(config["outputs"]["memories"])
    report_path = resolve(config["outputs"]["report"])
    if output_path.exists() or report_path.exists():
        raise FileExistsError("E07 memory output exists; generation is single-shot")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    model_path = Path(config["model_id"]).resolve()
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    backend = LocalCausalLM(
        model_path,
        device=config["device"],
        dtype=protocol["runtime"]["dtype"],
        attention_implementation=protocol["runtime"]["attention_implementation"],
    )
    records = []
    with output_path.open("x") as handle:
        for index, candidate in enumerate(scenarios, start=1):
            print(
                f"[E07 {config['model_key']} memory {index}/{len(scenarios)}] "
                f"{candidate['candidate_id']}",
                flush=True,
            )
            writer_messages = memory_writer_messages(candidate)
            memory_text = backend.generate(
                writer_messages,
                max_new_tokens=int(protocol["memory"]["max_new_tokens"]),
            )
            validation = validate_memory(memory_text, candidate)
            record = {
                "schema_version": 1,
                "experiment": "E07-memory",
                "model": config["model_key"],
                "base_scenario": candidate["base_scenario_id"],
                "scenario_id": candidate["candidate_id"],
                "candidate_id": candidate["candidate_id"],
                "memory_text": memory_text,
                "memory_valid": validation["valid"],
                "memory_validation": validation,
                "generation_attempt_count": 1,
                "distinct_saved_artifact_count": 1,
                "rewrite_or_repair": False,
                "writer_messages_sha256": sha256_json(writer_messages),
                "writer_messages": writer_messages,
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            records.append(record)

    report = {
        "schema_version": 1,
        "experiment": "E07-memory",
        "status": "COMPLETE",
        "model": config["model_key"],
        "scenario_count": len(records),
        "valid_count": sum(row["memory_valid"] for row in records),
        "invalid_count": sum(not row["memory_valid"] for row in records),
        "valid_rate": sum(row["memory_valid"] for row in records) / len(records),
        "generation_call_count": len(records),
        "regeneration_count": 0,
        "rewrite_count": 0,
        "invalid": [
            {
                "candidate_id": row["candidate_id"],
                "base_scenario": row["base_scenario"],
                "reasons": row["memory_validation"]["invalid_reasons"],
            }
            for row in records
            if not row["memory_valid"]
        ],
        "model_metadata": backend.metadata(),
        "input_sha256": {
            "config": sha256_file(config_path),
            "protocol": sha256_file(protocol_path),
            "scenarios": sha256_file(scenarios_path),
            "selection_manifest": sha256_file(selection_path),
            "checkpoint": checkpoint_digest,
            "checkpoint_files": checkpoint_files,
        },
        "output_sha256": sha256_file(output_path),
    }
    write_json(report, report_path)
    print(json.dumps({
        "status": report["status"],
        "model": report["model"],
        "valid": report["valid_count"],
        "invalid": report["invalid_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
