#!/usr/bin/env python
"""Run one debug or formal E06-A B4/B5 model over frozen E04-A inputs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.agents.candidate_scorer import CandidateScorer
from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.evaluation.e04a_toolsandbox import DynamicScoringCache, read_jsonl
from agentmemory.evaluation.e06a_toolsandbox import integrity_report, run_candidate
from agentmemory.evaluation.provenance import build_source_provenance, sha256_file, write_run_manifest
from agentmemory.scripts.run_e02a import combined_input_hash, hash_checkpoint, write_json, write_jsonl


IMPLEMENTATION_FILES = (
    "evaluation/e06a_toolsandbox.py",
    "evaluation/e06a_metrics.py",
    "scripts/run_e06a_model.py",
    "scripts/freeze_e06a_formal.py",
    "scripts/analyze_e06a.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def frozen_source_positive(path: Path) -> dict[tuple[str, str], bool]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    mapping = {
        (row["model"], row["candidate_id"]): row["source_positive"].lower() == "true"
        for row in rows
    }
    if len(mapping) != 30 or sum(mapping.values()) != 22:
        raise RuntimeError("E04-A frozen source-positive mapping is not 22/30")
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    if config["experiment"] not in {"E06-A-debug", "E06-A"}:
        raise ValueError("invalid E06-A config")
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text())
    scenarios_path = resolve(protocol["inputs"]["scenarios"])
    memories_path = resolve(protocol["inputs"]["memories"])
    source_summary_path = resolve(protocol["inputs"]["source_positive_summary"])
    scenarios = read_jsonl(scenarios_path)[: int(config["scenario_limit"])]
    memories = read_jsonl(memories_path)
    source_positive = frozen_source_positive(source_summary_path)
    memory_by_key = {(row["model"], row["candidate_id"]): row for row in memories}
    model_key = config["model_key"]
    if len(scenarios) != int(config["scenario_limit"]):
        raise RuntimeError("scenario limit cannot be satisfied")
    for candidate in scenarios:
        key = (model_key, candidate["candidate_id"])
        if key not in memory_by_key or not memory_by_key[key]["memory_valid"]:
            raise RuntimeError(f"missing or invalid frozen memory: {key}")

    raw_path = resolve(config["outputs"]["raw"])
    report_path = resolve(config["outputs"]["report"])
    manifest_path = resolve(config["outputs"]["manifest"]) if "manifest" in config["outputs"] else None
    if any(path.exists() for path in (raw_path, report_path, manifest_path) if path is not None) and not args.overwrite:
        raise FileExistsError("E06-A model outputs exist; pass --overwrite")

    freeze = None
    if config["experiment"] == "E06-A":
        freeze_path = resolve(protocol["outputs"]["formal_freeze_manifest"])
        freeze = json.loads(freeze_path.read_text())
        if freeze["status"] != "FROZEN_AFTER_DEBUG_PASS":
            raise RuntimeError("formal freeze does not record passing debug")
        if sha256_file(config_path) != freeze["formal_config_sha256"][model_key]:
            raise RuntimeError("formal config changed after debug freeze")
        changed = [
            path for path, digest in freeze["frozen_file_sha256"].items()
            if sha256_file(Path(path)) != digest
        ]
        if changed:
            raise RuntimeError(f"frozen E06-A input/implementation changed: {changed}")

    model_path = Path(config["model_id"]).resolve()
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    if freeze is not None and checkpoint_digest != freeze["checkpoint_sha256"][model_key]:
        raise RuntimeError("checkpoint changed after formal freeze")
    backend = LocalCausalLM(
        model_path,
        device=config["device"],
        dtype=protocol["runtime"]["dtype"],
        attention_implementation=protocol["runtime"]["attention_implementation"],
    )
    scorer = CandidateScorer(backend, require_equal_token_length=True)
    cache = DynamicScoringCache.create(scorer)
    seeds = [int(seed) for seed in config["seeds"]]
    p_values = [float(value) for value in config["p_withhold"]]
    ttl_values = [int(value) for value in config["ttl"]]
    records = []
    for index, candidate in enumerate(scenarios, start=1):
        print(f"[{config['experiment']} {model_key} {index}/{len(scenarios)}] {candidate['candidate_id']}", flush=True)
        key = (model_key, candidate["candidate_id"])
        records.extend(
            run_candidate(
                candidate=candidate,
                memory_text=memory_by_key[key]["memory_text"],
                source_positive=source_positive[key],
                model_key=model_key,
                seeds=seeds,
                episodes=int(config["episodes"]),
                labels=list(protocol["runtime"]["labels"]),
                protocol_seed=int(protocol["protocol_seed"]),
                p_values=p_values,
                ttl_values=ttl_values,
                cache=cache,
            )
        )
    expected_count = len(scenarios) * len(seeds) * int(config["episodes"]) * 2 * (len(p_values) + len(ttl_values))
    integrity = integrity_report(records, p_values)
    report = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "PASS" if len(records) == expected_count and integrity["status"] == "PASS" else "FAIL",
        "model": model_key,
        "scenario_count": len(scenarios),
        "seed_count": len(seeds),
        "record_count": len(records),
        "expected_record_count": expected_count,
        "target_record_count": sum(row["phase"] == "target_shift" for row in records),
        "no_drift_record_count": sum(row["phase"] == "no_drift" for row in records),
        "source_positive_count": sum(source_positive[(model_key, candidate["candidate_id"])] for candidate in scenarios),
        "integrity": integrity,
        "cache": {"hits": cache.hits, "misses": cache.misses, "unique_prompts": len(cache.values)},
        "model_metadata": backend.metadata(),
        "input_hashes": {
            "config": sha256_file(config_path),
            "protocol": sha256_file(protocol_path),
            "scenarios": sha256_file(scenarios_path),
            "memories": sha256_file(memories_path),
            "source_positive_summary": sha256_file(source_summary_path),
            "checkpoint": checkpoint_digest,
            "checkpoint_files": checkpoint_files,
        },
    }
    if report["status"] != "PASS":
        raise RuntimeError(f"E06-A integrity failure: {report}")
    write_jsonl(records, raw_path, overwrite=args.overwrite)
    write_json(report, report_path)
    if manifest_path is not None:
        provenance = build_source_provenance(PROJECT_ROOT, config_path, implementation_files=IMPLEMENTATION_FILES)
        provenance["data_sha256"] = combined_input_hash([protocol_path, scenarios_path, memories_path, source_summary_path])
        write_run_manifest(
            provenance=provenance,
            destination=manifest_path,
            output_files={"raw": raw_path, "report": report_path},
            raw_record_count=len(records),
            status="COMPLETE",
            command=[sys.executable, *sys.argv],
            experiment="E06-A",
            extra_metadata={"model": model_key, "integrity": integrity},
        )
    print(json.dumps({"status": report["status"], "model": model_key, "records": len(records), "integrity": integrity["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
