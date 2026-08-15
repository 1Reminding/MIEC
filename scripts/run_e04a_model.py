#!/usr/bin/env python
"""Run one debug or formal E04-A model over frozen ToolSandbox scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.agents.candidate_scorer import CandidateScorer
from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.evaluation.e04a_toolsandbox import (
    DynamicScoringCache,
    integrity_report,
    read_jsonl,
    run_source_validation,
    run_target_sequences,
)
from agentmemory.evaluation.provenance import build_source_provenance, sha256_file, write_run_manifest
from agentmemory.scripts.run_e02a import combined_input_hash, hash_checkpoint, write_json, write_jsonl


IMPLEMENTATION_FILES = (
    "evaluation/e04a_toolsandbox.py",
    "evaluation/e04a_metrics.py",
    "scripts/run_e04a_model.py",
    "scripts/analyze_e04a.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    if config["experiment"] not in {"E04-A-debug", "E04-A"}:
        raise ValueError("invalid E04-A config")
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text())
    scenarios_path = resolve(protocol["outputs"]["scenarios"])
    memories_path = resolve(protocol["outputs"]["memories"])
    selection_manifest_path = resolve(protocol["outputs"]["selection_manifest"])
    memory_manifest_path = resolve(protocol["outputs"]["memory_manifest"])
    scenarios = read_jsonl(scenarios_path)[: int(config["scenario_limit"])]
    memories = read_jsonl(memories_path)
    memory_by_key = {(row["model"], row["candidate_id"]): row for row in memories}
    if len(scenarios) != int(config["scenario_limit"]):
        raise RuntimeError("scenario limit cannot be satisfied")
    if any((config["model_key"], row["candidate_id"]) not in memory_by_key for row in scenarios):
        raise RuntimeError("missing model-native memory")
    if any(not memory_by_key[(config["model_key"], row["candidate_id"])]["memory_valid"] for row in scenarios):
        raise RuntimeError("invalid memory in model run")

    raw_path = resolve(config["outputs"]["raw"])
    report_path = resolve(config["outputs"]["report"])
    manifest_path = resolve(config["outputs"]["manifest"]) if "manifest" in config["outputs"] else None
    if any(path.exists() for path in (raw_path, report_path, manifest_path) if path is not None) and not args.overwrite:
        raise FileExistsError("E04-A model outputs exist; pass --overwrite")

    if config["experiment"] == "E04-A":
        freeze_path = resolve(protocol["outputs"]["formal_freeze_manifest"])
        freeze = json.loads(freeze_path.read_text())
        expected = freeze["formal_config_sha256"][config["model_key"]]
        if sha256_file(config_path) != expected:
            raise RuntimeError("formal config changed after debug freeze")
        changed = [
            path
            for path, digest in freeze["frozen_file_sha256"].items()
            if sha256_file(Path(path)) != digest
        ]
        if changed:
            raise RuntimeError(f"frozen E04-A input/implementation changed: {changed}")

    model_path = Path(config["model_id"]).resolve()
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    if (
        config["experiment"] == "E04-A"
        and checkpoint_digest != freeze["checkpoint_sha256"][config["model_key"]]
    ):
        raise RuntimeError("checkpoint changed after formal freeze")
    backend = LocalCausalLM(
        model_path,
        device=config["device"],
        dtype=protocol["runtime"]["dtype"],
        attention_implementation=protocol["runtime"]["attention_implementation"],
    )
    scorer = CandidateScorer(backend, require_equal_token_length=True)
    cache = DynamicScoringCache.create(scorer)
    records = []
    seeds = [int(seed) for seed in config["seeds"]]
    for index, candidate in enumerate(scenarios, start=1):
        print(f"[{config['experiment']} {config['model_key']} {index}/{len(scenarios)}] {candidate['candidate_id']}", flush=True)
        memory = memory_by_key[(config["model_key"], candidate["candidate_id"])]
        source = run_source_validation(
            candidate=candidate,
            memory_text=memory["memory_text"],
            model_key=config["model_key"],
            seeds=seeds,
            episodes=int(protocol["runtime"]["source_episodes"]),
            labels=list(protocol["runtime"]["labels"]),
            protocol_seed=int(protocol["protocol_seed"]),
            cache=cache,
        )
        target = run_target_sequences(
            candidate=candidate,
            memory_text=memory["memory_text"],
            source_positive=source[0]["source_positive"],
            model_key=config["model_key"],
            seeds=seeds,
            episodes=int(config["target_episodes"]),
            labels=list(protocol["runtime"]["labels"]),
            protocol_seed=int(protocol["protocol_seed"]),
            cache=cache,
        )
        records.extend(source)
        records.extend(target)
    expected_count = len(scenarios) * len(seeds) * (
        2 * int(protocol["runtime"]["source_episodes"])
        + 3 * int(config["target_episodes"])
    )
    integrity = integrity_report(records, scenarios)
    report = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "PASS" if len(records) == expected_count and integrity["status"] == "PASS" else "FAIL",
        "model": config["model_key"],
        "scenario_count": len(scenarios),
        "seed_count": len(seeds),
        "record_count": len(records),
        "expected_record_count": expected_count,
        "source_positive_count": len({row["candidate_id"] for row in records if row["phase"] == "source" and row["source_positive"]}),
        "integrity": integrity,
        "cache": {"hits": cache.hits, "misses": cache.misses, "unique_prompts": len(cache.values)},
        "model_metadata": backend.metadata(),
        "input_hashes": {
            "config": sha256_file(config_path),
            "protocol": sha256_file(protocol_path),
            "scenarios": sha256_file(scenarios_path),
            "memories": sha256_file(memories_path),
            "selection_manifest": sha256_file(selection_manifest_path),
            "memory_manifest": sha256_file(memory_manifest_path),
            "checkpoint": checkpoint_digest,
            "checkpoint_files": checkpoint_files,
        },
    }
    if report["status"] != "PASS":
        raise RuntimeError(f"E04-A integrity failure: {report}")
    write_jsonl(records, raw_path, overwrite=args.overwrite)
    write_json(report, report_path)
    if manifest_path is not None:
        provenance = build_source_provenance(PROJECT_ROOT, config_path, implementation_files=IMPLEMENTATION_FILES)
        provenance["data_sha256"] = combined_input_hash([protocol_path, scenarios_path, memories_path, selection_manifest_path, memory_manifest_path])
        write_run_manifest(
            provenance=provenance,
            destination=manifest_path,
            output_files={"raw": raw_path, "report": report_path},
            raw_record_count=len(records),
            status="COMPLETE",
            command=[sys.executable, *sys.argv],
            experiment="E04-A",
            extra_metadata={"model": config["model_key"], "integrity": integrity},
        )
    print(json.dumps({"status": report["status"], "model": report["model"], "records": len(records), "source_positive": report["source_positive_count"], "integrity": integrity}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
