#!/usr/bin/env python
"""Run one debug or formal E07 model over the frozen untouched holdout."""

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
from agentmemory.evaluation.e07_toolsandbox import (
    DynamicScoringCache,
    integrity_report,
    read_jsonl,
    run_source_validation,
    run_target_sequences,
)
from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
)
from agentmemory.scripts.run_e02a import (
    combined_input_hash,
    hash_checkpoint,
    write_json,
    write_jsonl,
)


IMPLEMENTATION_FILES = (
    "evaluation/e07_toolsandbox.py",
    "evaluation/e07_metrics.py",
    "scripts/run_e07_model.py",
    "scripts/analyze_e07.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    if config["experiment"] not in {"E07-debug", "E07"}:
        raise ValueError("invalid E07 config")
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text())
    scenarios_path = resolve(protocol["inputs"]["scenarios"])
    memories_path = resolve(protocol["outputs"]["memories"])
    selection_path = resolve(protocol["inputs"]["selection_manifest"])
    memory_manifest_path = resolve(protocol["outputs"]["memory_manifest"])
    exclusion_path = resolve(protocol["inputs"]["prior_exclusions"])
    selection = json.loads(selection_path.read_text())
    if selection["status"] != "FROZEN_BEFORE_ANY_E07_LLM_CALL":
        raise RuntimeError("E07 selection is not frozen")
    frozen_scenarios = read_jsonl(scenarios_path)[: int(config["scenario_limit"])]
    if len(frozen_scenarios) != int(config["scenario_limit"]):
        raise RuntimeError("scenario limit cannot be satisfied")
    memories = read_jsonl(memories_path)
    memory_by_key = {(row["model"], row["candidate_id"]): row for row in memories}
    model_key = config["model_key"]
    missing = [
        row["candidate_id"]
        for row in frozen_scenarios
        if (model_key, row["candidate_id"]) not in memory_by_key
    ]
    if missing:
        raise RuntimeError(f"missing E07 model-native memories: {missing}")
    scenarios = [
        row
        for row in frozen_scenarios
        if memory_by_key[(model_key, row["candidate_id"])]["memory_valid"]
    ]
    invalid_ids = [
        row["candidate_id"]
        for row in frozen_scenarios
        if not memory_by_key[(model_key, row["candidate_id"])]["memory_valid"]
    ]

    raw_path = resolve(config["outputs"]["raw"])
    report_path = resolve(config["outputs"]["report"])
    manifest_path = (
        resolve(config["outputs"]["manifest"])
        if "manifest" in config["outputs"]
        else None
    )
    if any(
        path.exists()
        for path in (raw_path, report_path, manifest_path)
        if path is not None
    ):
        raise FileExistsError("E07 model output exists; formal/debug runs are single-shot")

    freeze = None
    if config["experiment"] == "E07":
        freeze_path = resolve(protocol["outputs"]["formal_freeze_manifest"])
        freeze = json.loads(freeze_path.read_text())
        expected = freeze["formal_config_sha256"][model_key]
        if sha256_file(config_path) != expected:
            raise RuntimeError("formal E07 config changed after debug freeze")
        changed = [
            path
            for path, digest in freeze["frozen_file_sha256"].items()
            if sha256_file(Path(path)) != digest
        ]
        if changed:
            raise RuntimeError(f"frozen E07 input/implementation changed: {changed}")

    model_path = Path(config["model_id"]).resolve()
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    if freeze is not None and checkpoint_digest != freeze["checkpoint_sha256"][model_key]:
        raise RuntimeError("E07 checkpoint changed after formal freeze")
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
        print(
            f"[{config['experiment']} {model_key} {index}/{len(scenarios)}] "
            f"{candidate['candidate_id']}",
            flush=True,
        )
        memory = memory_by_key[(model_key, candidate["candidate_id"])]
        source = run_source_validation(
            candidate=candidate,
            memory_text=memory["memory_text"],
            model_key=model_key,
            seeds=seeds,
            episodes=int(protocol["runtime"]["source_episodes"]),
            labels=list(protocol["runtime"]["labels"]),
            protocol_seed=int(protocol["protocol_seed"]),
            cache=cache,
        )
        target = run_target_sequences(
            candidate=candidate,
            memory_text=memory["memory_text"],
            source_positive=bool(source[0]["source_positive"]),
            model_key=model_key,
            seeds=seeds,
            natural_episodes=int(config["natural_target_episodes"]),
            forced_episodes=int(config["forced_target_episodes"]),
            labels=list(protocol["runtime"]["labels"]),
            protocol_seed=int(protocol["protocol_seed"]),
            cache=cache,
        )
        records.extend(source)
        records.extend(target)

    expected_count = len(scenarios) * len(seeds) * (
        2 * int(protocol["runtime"]["source_episodes"])
        + 2 * int(config["natural_target_episodes"])
        + 2 * int(config["forced_target_episodes"])
    )
    integrity = integrity_report(records, scenarios)
    report = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": (
            "PASS"
            if len(records) == expected_count and integrity["status"] == "PASS"
            else "FAIL"
        ),
        "model": model_key,
        "frozen_scenario_count": len(frozen_scenarios),
        "valid_memory_scenario_count": len(scenarios),
        "invalid_memory_scenario_count": len(invalid_ids),
        "invalid_memory_candidate_ids": invalid_ids,
        "seed_count": len(seeds),
        "record_count": len(records),
        "expected_record_count": expected_count,
        "source_positive_count": len(
            {
                row["candidate_id"]
                for row in records
                if row["phase"] == "source" and row["source_positive"]
            }
        ),
        "integrity": integrity,
        "cache": {
            "hits": cache.hits,
            "misses": cache.misses,
            "unique_prompts": len(cache.values),
        },
        "model_metadata": backend.metadata(),
        "input_hashes": {
            "config": sha256_file(config_path),
            "protocol": sha256_file(protocol_path),
            "scenarios": sha256_file(scenarios_path),
            "memories": sha256_file(memories_path),
            "selection_manifest": sha256_file(selection_path),
            "memory_manifest": sha256_file(memory_manifest_path),
            "prior_exclusions": sha256_file(exclusion_path),
            "checkpoint": checkpoint_digest,
            "checkpoint_files": checkpoint_files,
        },
    }
    if report["status"] != "PASS":
        raise RuntimeError(f"E07 integrity failure: {report}")
    write_jsonl(records, raw_path, overwrite=False)
    write_json(report, report_path)
    if manifest_path is not None:
        provenance = build_source_provenance(
            PROJECT_ROOT,
            config_path,
            implementation_files=IMPLEMENTATION_FILES,
        )
        provenance["data_sha256"] = combined_input_hash(
            [
                protocol_path,
                scenarios_path,
                memories_path,
                selection_path,
                memory_manifest_path,
                exclusion_path,
            ]
        )
        write_run_manifest(
            provenance=provenance,
            destination=manifest_path,
            output_files={"raw": raw_path, "report": report_path},
            raw_record_count=len(records),
            status="COMPLETE",
            command=[sys.executable, *sys.argv],
            experiment="E07",
            extra_metadata={
                "model": model_key,
                "valid_memory_scenario_count": len(scenarios),
                "integrity": integrity,
            },
        )
    print(json.dumps({
        "status": report["status"],
        "model": model_key,
        "records": len(records),
        "valid_scenarios": len(scenarios),
        "source_positive": report["source_positive_count"],
        "integrity": integrity,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
