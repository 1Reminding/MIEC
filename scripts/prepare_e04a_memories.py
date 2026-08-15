#!/usr/bin/env python
"""Reuse exact E03-D memories and generate each missing E04-A memory once."""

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
from agentmemory.evaluation.e03b_toolmaze import read_jsonl
from agentmemory.evaluation.e03d_toolsandbox import memory_writer_messages, stable_digest
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import hash_checkpoint, write_json, write_jsonl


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
    }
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
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text())
    scenarios_path = resolve(protocol["outputs"]["scenarios"])
    selection_manifest_path = resolve(protocol["outputs"]["selection_manifest"])
    scenarios = read_jsonl(scenarios_path)
    old_report_path = resolve(protocol["inputs"][f"e03d_{config['model_key']}_memory_report"])
    old_report = json.loads(old_report_path.read_text())
    old_by_id = {row["candidate_id"]: row for row in old_report["summaries"]}
    output_path = resolve(config["outputs"]["memories"])
    report_path = resolve(config["outputs"]["report"])
    if any(path.exists() for path in (output_path, report_path)) and not args.overwrite:
        raise FileExistsError("E04-A memory outputs exist; pass --overwrite")

    missing = [row for row in scenarios if row["candidate_id"] not in old_by_id]
    backend = None
    checkpoint_digest = None
    checkpoint_files = None
    if missing:
        model_path = Path(config["model_id"]).resolve()
        checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
        backend = LocalCausalLM(
            model_path,
            device=config["device"],
            dtype=protocol["runtime"]["dtype"],
            attention_implementation=protocol["runtime"]["attention_implementation"],
        )

    records = []
    recovery = bool(
        config.get("deterministic_recovery_after_unsaved_validation_abort", False)
    )
    for index, candidate in enumerate(scenarios, start=1):
        candidate_id = candidate["candidate_id"]
        writer_messages = memory_writer_messages(candidate)
        writer_payload = json.dumps(writer_messages, ensure_ascii=False, sort_keys=True)
        if candidate_id in old_by_id:
            old = old_by_id[candidate_id]
            memory_text = old["memory_text"]
            reuse = True
            origin = {
                "experiment": "E03-D",
                "generation_count": old["generation_count"],
                "writer_messages_sha256": old["writer_messages_sha256"],
                "source_report_sha256": sha256_file(old_report_path),
            }
        else:
            print(
                f"[E04-A {config['model_key']} memory {index}/{len(scenarios)}] {candidate_id}",
                flush=True,
            )
            assert backend is not None
            memory_text = backend.generate(
                writer_messages,
                max_new_tokens=int(protocol["memory"]["max_new_tokens"]),
            )
            reuse = False
            origin = {
                "experiment": "E04-A",
                "generation_attempt_count": 2 if recovery else 1,
                "distinct_saved_artifact_count": 1,
                "deterministic_recovery_after_unsaved_validation_abort": recovery,
                "writer_messages_sha256": stable_digest(writer_payload),
                "source_report_sha256": None,
            }
        validation = validate_memory(memory_text, candidate)
        records.append(
            {
                "schema_version": 1,
                "experiment": "E04-A-memory",
                "model": config["model_key"],
                "base_scenario": candidate["base_scenario"],
                "scenario_id": candidate_id,
                "candidate_id": candidate_id,
                "memory_text": memory_text,
                "memory_valid": validation["valid"],
                "memory_validation": validation,
                "reused_exact_e03d_model_scenario": reuse,
                "generated_in_e04a": not reuse,
                "e04a_generation_attempt_count": 0 if reuse else (2 if recovery else 1),
                "distinct_saved_artifact_count": 1,
                "rewrite_or_repair": False,
                "writer_messages_sha256_e04a": stable_digest(writer_payload),
                "origin": origin,
            }
        )
    if len(records) != int(protocol["selection"]["count"]):
        raise RuntimeError("memory row count differs from selected scenarios")
    if any(not row["memory_valid"] for row in records):
        invalid = [row["candidate_id"] for row in records if not row["memory_valid"]]
        raise RuntimeError(f"invalid model-native memories: {invalid}")
    write_jsonl(records, output_path, overwrite=args.overwrite)
    report = {
        "schema_version": 1,
        "experiment": "E04-A-memory",
        "status": "PASS",
        "model": config["model_key"],
        "scenario_count": len(records),
        "reused_count": sum(row["reused_exact_e03d_model_scenario"] for row in records),
        "new_generation_count": sum(row["generated_in_e04a"] for row in records),
        "valid_count": sum(row["memory_valid"] for row in records),
        "rewrite_count": sum(row["rewrite_or_repair"] for row in records),
        "deterministic_recovery_count": sum(
            bool(row["origin"].get("deterministic_recovery_after_unsaved_validation_abort"))
            for row in records
        ),
        "model_metadata": None if backend is None else backend.metadata(),
        "input_hashes": {
            "config": sha256_file(config_path),
            "protocol": sha256_file(protocol_path),
            "scenarios": sha256_file(scenarios_path),
            "selection_manifest": sha256_file(selection_manifest_path),
            "e03d_memory_report": sha256_file(old_report_path),
            "checkpoint": checkpoint_digest,
            "checkpoint_files": checkpoint_files,
        },
        "output_sha256": sha256_file(output_path),
    }
    write_json(report, report_path)
    print(json.dumps({key: report[key] for key in ("model", "scenario_count", "reused_count", "new_generation_count", "valid_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
