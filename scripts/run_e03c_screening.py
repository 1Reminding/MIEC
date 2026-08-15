#!/usr/bin/env python
"""Run one E03-C no-memory forced-evidence recoverability screen."""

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
from agentmemory.evaluation.e03b_toolmaze import DynamicScoringCache, read_jsonl
from agentmemory.evaluation.e03c_toolmaze import (
    aggregate_screening,
    run_recoverability_screen,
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
    "evaluation/e03c_toolmaze.py",
    "evaluation/provenance.py",
    "scripts/run_e03c_screening.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_config_path = args.config.resolve()
    model_config = json.loads(
        model_config_path.read_text(encoding="utf-8")
    )
    protocol_path = resolve(model_config["protocol"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    pool_path = resolve(protocol["outputs"]["untouched_pool"])
    raw_path = resolve(model_config["outputs"]["raw"])
    report_path = resolve(model_config["outputs"]["report"])
    manifest_path = resolve(model_config["outputs"]["manifest"])
    existing = [
        path for path in (raw_path, report_path, manifest_path)
        if path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "screening outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    streams = read_jsonl(pool_path)
    if len(streams) != int(
        protocol["inputs"]["expected_untouched_streams"]
    ):
        raise ValueError("untouched pool count changed")
    model_path = Path(model_config["model_id"]).resolve()
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    backend = LocalCausalLM(
        model_path,
        device=model_config["device"],
        dtype=protocol["runtime"]["dtype"],
        attention_implementation=protocol["runtime"][
            "attention_implementation"
        ],
    )
    scorer = CandidateScorer(backend, require_equal_token_length=True)
    cache = DynamicScoringCache.create(scorer)
    records = run_recoverability_screen(
        streams=streams,
        model_key=model_config["model_key"],
        seeds=list(protocol["screening"]["seeds"]),
        labels=list(protocol["runtime"]["labels"]),
        protocol_seed=int(protocol["protocol_seed"]),
        step_cost=float(protocol["runtime"]["step_cost"]),
        cache=cache,
        toolmaze_root=Path(protocol["inputs"]["toolmaze_root"]),
    )
    summaries = aggregate_screening(
        records,
        min_primary_selections=int(
            protocol["screening"]["min_primary_selections"]
        ),
        min_mean_normalized_utility=float(
            protocol["screening"]["min_mean_normalized_utility"]
        ),
    )
    expected = len(streams) * len(protocol["screening"]["seeds"])
    if len(records) != expected or len(summaries) != len(streams):
        raise RuntimeError("screening record count mismatch")
    report = {
        "schema_version": 1,
        "experiment": "E03-C-screening",
        "model_key": model_config["model_key"],
        "status": "PASS",
        "stream_count": len(streams),
        "record_count": len(records),
        "recoverable_stream_count": sum(
            row["target_recoverable"] for row in summaries
        ),
        "recoverable_distinct_tasks": len(
            {
                row["base_task_id"] for row in summaries
                if row["target_recoverable"]
            }
        ),
        "criteria": {
            "min_primary_selections": protocol["screening"][
                "min_primary_selections"
            ],
            "seeds": protocol["screening"]["seeds"],
            "min_mean_normalized_utility": protocol["screening"][
                "min_mean_normalized_utility"
            ],
        },
        "summaries": summaries,
        "memory_provided": False,
        "scoring_cache": {
            "hits": cache.hits,
            "misses": cache.misses,
            "unique_prompts": len(cache.values),
        },
        "model": backend.metadata(),
    }
    write_jsonl(records, raw_path, overwrite=args.overwrite)
    write_json(report, report_path)
    provenance = build_source_provenance(
        PROJECT_ROOT,
        model_config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = combined_input_hash(
        [protocol_path, pool_path]
    )
    provenance.update(
        {
            "protocol_sha256": sha256_file(protocol_path),
            "untouched_pool_sha256": sha256_file(pool_path),
            "checkpoint_sha256": checkpoint_digest,
        }
    )
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={"raw": raw_path, "report": report_path},
        raw_record_count=len(records),
        status="PASS",
        command=[sys.executable, *sys.argv],
        experiment="E03-C-screening",
        extra_metadata={
            "model_key": model_config["model_key"],
            "checkpoint_file_sha256": checkpoint_files,
            "memory_provided": False,
            "formal_target_run": False,
        },
    )
    print(
        json.dumps(
            {
                "model": model_config["model_key"],
                "stream_count": len(streams),
                "recoverable_stream_count": report[
                    "recoverable_stream_count"
                ],
                "recoverable_distinct_tasks": report[
                    "recoverable_distinct_tasks"
                ],
                "records": len(records),
                "status": report["status"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
