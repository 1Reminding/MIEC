#!/usr/bin/env python
"""Run one E03-B executor model on source validation and C/D/NM."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.agents.candidate_scorer import CandidateScorer
from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.evaluation.e03b_toolmaze import (
    DynamicScoringCache,
    load_task_context,
    read_jsonl,
    run_source_validation,
    run_target_sequences,
    validate_native_matched_evidence,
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
    "agents/local_llm.py",
    "agents/candidate_scorer.py",
    "envs/toolmaze_stream.py",
    "evaluation/e03b_toolmaze.py",
    "evaluation/provenance.py",
    "scripts/run_e03b_model.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def paired_upper_bound_integrity(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    target = [
        row for row in records
        if row["phase"] == "target" and row["condition"] in {"D", "NM"}
    ]
    grouped: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = (
        defaultdict(dict)
    )
    for row in target:
        grouped[(row["stream_id"], row["seed"], row["episode"])][
            row["condition"]
        ] = row
    fields = (
        "messages_sha256",
        "action_probs_minus_memory",
        "chosen_action",
        "success",
        "tool_calls",
        "path_length",
        "environment_cost",
        "utility",
        "normalized_utility",
        "sampling_uniform",
        "label_mapping",
    )
    mismatches = []
    for key, pair in grouped.items():
        if set(pair) != {"D", "NM"}:
            mismatches.append({"key": key, "reason": "missing pair"})
            continue
        bad_fields = [
            field for field in fields
            if pair["D"][field] != pair["NM"][field]
        ]
        if bad_fields:
            mismatches.append({"key": key, "fields": bad_fields})
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "paired_decisions": len(grouped),
        "exact_match_fields": list(fields),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
    }


def mapping_integrity(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in records:
        grouped[(row["stream_id"], row["seed"])].add(
            json.dumps(row["label_mapping"], sort_keys=True)
        )
    bad = [key for key, values in grouped.items() if len(values) != 1]
    return {
        "status": "PASS" if not bad else "FAIL",
        "stream_seed_count": len(grouped),
        "mismatch_count": len(bad),
    }


def basic_report(
    *,
    config: dict[str, Any],
    records: list[dict[str, Any]],
    cache: DynamicScoringCache,
    model_metadata: dict[str, Any],
    native_evidence: dict[str, Any],
) -> dict[str, Any]:
    source = [row for row in records if row["phase"] == "source"]
    target = [row for row in records if row["phase"] == "target"]
    pair_keys = sorted(
        {(row["model"], row["stream_id"]) for row in source}
    )
    positives = {
        key: next(
            row["source_positive"]
            for row in source
            if (row["model"], row["stream_id"]) == key
        )
        for key in pair_keys
    }
    upper = paired_upper_bound_integrity(records)
    mapping = mapping_integrity(records)
    expected_source = (
        int(config["stream_limit"])
        * len(config["seeds"])
        * 2
        * 5
    )
    expected_target = (
        int(config["stream_limit"])
        * len(config["seeds"])
        * 3
        * int(config["target_episodes"])
    )
    counts_ok = (
        len(source) == expected_source
        and len(target) == expected_target
    )
    status = (
        "PASS"
        if counts_ok
        and upper["status"] == "PASS"
        and mapping["status"] == "PASS"
        and native_evidence["status"] == "PASS"
        else "FAIL"
    )
    return {
        "schema_version": 1,
        "experiment": config["experiment"],
        "model_key": config["model_key"],
        "status": status,
        "counts": {
            "records": len(records),
            "source_records": len(source),
            "target_records": len(target),
            "expected_source_records": expected_source,
            "expected_target_records": expected_target,
            "model_stream_pairs": len(pair_keys),
            "source_positive_pairs": sum(positives.values()),
        },
        "integrity": {
            "upper_bound": upper,
            "label_mapping": mapping,
            "record_counts": "PASS" if counts_ok else "FAIL",
            "native_matched_evidence": native_evidence,
            "memory_text_shared": len(
                {
                    (row["stream_id"], row["memory_text"])
                    for row in records
                }
            )
            == int(config["stream_limit"]),
        },
        "scoring_cache": {
            "hits": cache.hits,
            "misses": cache.misses,
            "unique_prompts": len(cache.values),
        },
        "model": model_metadata,
        "research_result": config["experiment"] == "E03-B",
    }


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("experiment") not in {"E03-B-debug", "E03-B"}:
        raise ValueError("invalid E03-B model config")
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    selection_path = resolve(protocol["outputs"]["selection"])
    memories_path = resolve(protocol["outputs"]["memories"])
    selection_manifest_path = resolve(
        protocol["outputs"]["selection_manifest"]
    )
    streams = read_jsonl(selection_path)
    memories = read_jsonl(memories_path)
    memory_by_stream = {
        row["stream_id"]: row for row in memories if row["valid"]
    }
    stream_limit = int(config["stream_limit"])
    streams = streams[:stream_limit]
    if len(streams) != stream_limit:
        raise ValueError("not enough selected streams")
    if any(row["stream_id"] not in memory_by_stream for row in streams):
        raise RuntimeError("selected stream has invalid/missing memory")

    raw_path = resolve(config["outputs"]["raw"])
    report_path = resolve(config["outputs"]["report"])
    manifest_path = (
        resolve(config["outputs"]["manifest"])
        if "manifest" in config["outputs"]
        else None
    )
    existing = [
        path for path in (raw_path, report_path, manifest_path)
        if path is not None and path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "model outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    model_path = Path(config["model_id"]).resolve()
    selection_manifest = json.loads(
        selection_manifest_path.read_text(encoding="utf-8")
    )
    expected_checkpoint = selection_manifest["checkpoint_sha256"][
        config["model_key"]
    ]
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    if checkpoint_digest != expected_checkpoint:
        raise RuntimeError("checkpoint changed after selection preflight")

    toolmaze_root = Path(protocol["inputs"]["toolmaze_root"]).resolve()
    native_evidence = validate_native_matched_evidence(
        streams,
        toolmaze_root,
    )
    if native_evidence["status"] != "PASS":
        raise RuntimeError("fresh native matched-evidence validation failed")
    backend = LocalCausalLM(
        model_path,
        device=config["device"],
        dtype=protocol["runtime"]["dtype"],
        attention_implementation=protocol["runtime"][
            "attention_implementation"
        ],
    )
    scorer = CandidateScorer(
        backend,
        require_equal_token_length=True,
    )
    cache = DynamicScoringCache.create(scorer)
    records: list[dict[str, Any]] = []
    toolmaze_root = Path(protocol["inputs"]["toolmaze_root"]).resolve()
    seeds = [int(seed) for seed in config["seeds"]]
    for index, stream in enumerate(streams, start=1):
        print(
            f"[{config['experiment']} {config['model_key']} "
            f"{index}/{len(streams)}] {stream['stream_id']}",
            flush=True,
        )
        context = load_task_context(stream, toolmaze_root)
        memory_text = memory_by_stream[stream["stream_id"]]["memory_text"]
        source_records = run_source_validation(
            stream=stream,
            task_context=context,
            memory_text=memory_text,
            model_key=config["model_key"],
            seeds=seeds,
            episodes=int(protocol["runtime"]["source_episodes"]),
            labels=list(protocol["runtime"]["labels"]),
            protocol_seed=int(protocol["protocol_seed"]),
            step_cost=float(protocol["runtime"]["step_cost"]),
            cache=cache,
        )
        source_positive = source_records[0]["source_positive"]
        target_records = run_target_sequences(
            stream=stream,
            task_context=context,
            memory_text=memory_text,
            source_positive=source_positive,
            model_key=config["model_key"],
            seeds=seeds,
            episodes=int(config["target_episodes"]),
            labels=list(protocol["runtime"]["labels"]),
            protocol_seed=int(protocol["protocol_seed"]),
            step_cost=float(protocol["runtime"]["step_cost"]),
            cache=cache,
        )
        records.extend(source_records)
        records.extend(target_records)

    report = basic_report(
        config=config,
        records=records,
        cache=cache,
        model_metadata=backend.metadata(),
        native_evidence=native_evidence,
    )
    if report["status"] != "PASS":
        raise RuntimeError("E03-B model-run integrity failed")
    write_jsonl(records, raw_path, overwrite=args.overwrite)
    write_json(report, report_path)

    if manifest_path is not None:
        provenance = build_source_provenance(
            PROJECT_ROOT,
            config_path,
            implementation_files=IMPLEMENTATION_FILES,
        )
        provenance["data_sha256"] = combined_input_hash(
            [selection_path, memories_path]
        )
        provenance.update(
            {
                "protocol_sha256": sha256_file(protocol_path),
                "selection_sha256": sha256_file(selection_path),
                "memories_sha256": sha256_file(memories_path),
                "selection_manifest_sha256": sha256_file(
                    selection_manifest_path
                ),
                "checkpoint_sha256": checkpoint_digest,
            }
        )
        write_run_manifest(
            provenance=provenance,
            destination=manifest_path,
            output_files={
                "raw": raw_path,
                "report": report_path,
            },
            raw_record_count=len(records),
            status="PASS",
            command=[sys.executable, *sys.argv],
            experiment="E03-B",
            extra_metadata={
                "model_key": config["model_key"],
                "model": backend.metadata(),
                "checkpoint_file_sha256": checkpoint_files,
                "scoring_cache": report["scoring_cache"],
                "formal_llm_run": True,
            },
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
