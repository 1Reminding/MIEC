#!/usr/bin/env python
"""Run one frozen E02-B model on compact Cc/Dc/NM-Fc."""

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
from agentmemory.envs.frozenlake_drift import load_maps
from agentmemory.evaluation.e00_frozenlake import ScoringCache
from agentmemory.evaluation.e01_frozenlake import load_source_states
from agentmemory.evaluation.e02a_frozenlake import (
    COMPACT_CONDITION_IDS,
    run_compact_records,
)
from agentmemory.evaluation.e02a_metrics import annotate_reopening
from agentmemory.evaluation.e02b_frozenlake import load_e02b_config
from agentmemory.evaluation.e02b_metrics import build_model_report
from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
)
from agentmemory.scripts.run_e02a import (
    combined_input_hash,
    hash_checkpoint,
    resolve,
    write_csv,
    write_json,
    write_jsonl,
)


IMPLEMENTATION_FILES = (
    "agents/local_llm.py",
    "agents/candidate_scorer.py",
    "envs/frozenlake_drift.py",
    "envs/observation_models.py",
    "envs/evidence_serializer.py",
    "envs/compact_evidence_serializer.py",
    "memory/oracle_revocation.py",
    "evaluation/e00_micro.py",
    "evaluation/e00_frozenlake.py",
    "evaluation/e01_frozenlake.py",
    "evaluation/e01_metrics.py",
    "evaluation/e02a_frozenlake.py",
    "evaluation/e02a_metrics.py",
    "evaluation/e02b_frozenlake.py",
    "evaluation/e02b_metrics.py",
    "evaluation/provenance.py",
    "scripts/run_e02a.py",
    "scripts/run_e02b_model.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_preflight(path: Path, model_key: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "PASS":
        raise RuntimeError("E02-B model preflight has not passed")
    matches = [
        item
        for item in payload["models"]
        if item["model_key"] == model_key and item["status"] == "PASS"
    ]
    if len(matches) != 1:
        raise RuntimeError(f"missing passing preflight for {model_key}")
    return matches[0]


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_e02b_config(config_path)
    model_key = config["model_key"]
    output_root = resolve(PROJECT_ROOT, config["outputs"]["root"])
    compact_path = resolve(
        output_root, config["outputs"]["compact_raw_file"]
    )
    replay_path = resolve(
        output_root, config["outputs"]["replay_raw_file"]
    )
    sequence_path = resolve(
        output_root, config["outputs"]["sequence_file"]
    )
    summary_path = resolve(
        output_root, config["outputs"]["summary_file"]
    )
    report_path = resolve(
        output_root, config["outputs"]["report_file"]
    )
    manifest_path = resolve(
        output_root, config["outputs"]["manifest_file"]
    )
    destinations = (
        compact_path,
        replay_path,
        sequence_path,
        summary_path,
        report_path,
        manifest_path,
    )
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    preflight_path = output_root / "model_preflight.json"
    preflight = load_preflight(preflight_path, model_key)
    maps_path = resolve(PROJECT_ROOT, config["data"]["maps_file"])
    source_path = resolve(
        PROJECT_ROOT, config["data"]["source_memory_records"]
    )
    model_path = Path(config["model"]["model_id"]).resolve()

    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = combined_input_hash(
        [maps_path, source_path]
    )
    provenance["maps_file_sha256"] = sha256_file(maps_path)
    provenance["source_memory_file_sha256"] = sha256_file(source_path)
    provenance["model_preflight_sha256"] = sha256_file(preflight_path)
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    provenance["checkpoint_sha256"] = checkpoint_digest
    if checkpoint_digest != preflight["checkpoint_sha256"]:
        raise RuntimeError("checkpoint changed after passing preflight")
    record_provenance = {
        key: provenance[key]
        for key in (
            "config_sha256",
            "implementation_sha256",
            "data_sha256",
            "maps_file_sha256",
            "source_memory_file_sha256",
            "model_preflight_sha256",
            "checkpoint_sha256",
        )
    }

    maps = load_maps(
        maps_path,
        expected_count=int(config["data"]["available_map_count"]),
    )
    expected_ids = set(config["data"]["map_ids"])
    if {item["map_id"] for item in maps} != expected_ids:
        raise ValueError("formal map IDs differ from frozen E02-B set")
    source_states = load_source_states(source_path, expected_ids)

    backend = LocalCausalLM(
        model_path,
        device=config["model"]["device"],
        dtype=config["model"]["dtype"],
        attention_implementation=config["model"][
            "attention_implementation"
        ],
    )
    scorer = CandidateScorer(
        backend,
        require_equal_token_length=True,
    )
    cache = ScoringCache.create(scorer)
    compact_records, replay_records = run_compact_records(
        config=config,
        backend=backend,
        scoring_cache=cache,
        maps=maps,
        source_states=source_states,
        provenance=record_provenance,
    )
    replay_records = annotate_reopening(replay_records)
    expected_target = (
        len(maps)
        * len(config["matrix"]["seeds"])
        * len(COMPACT_CONDITION_IDS)
        * int(config["matrix"]["target_episodes_per_cell"])
    )
    if len(compact_records) != expected_target:
        raise RuntimeError(
            f"expected {expected_target} decisions, "
            f"found {len(compact_records)}"
        )
    report, sequences, rows = build_model_report(
        model_key=model_key,
        compact_records=compact_records,
        replay_records=replay_records,
        config=config,
        cache_hits=cache.hits,
        cache_misses=cache.misses,
    )
    if report["integrity"]["status"] != "PASS":
        raise RuntimeError("compact matched-history integrity failed")

    write_jsonl(compact_records, compact_path, overwrite=args.overwrite)
    write_jsonl(replay_records, replay_path, overwrite=args.overwrite)
    write_csv(sequences, sequence_path)
    write_csv(rows, summary_path)
    write_json(report, report_path)
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "compact_raw": compact_path,
            "replay_raw": replay_path,
            "sequences": sequence_path,
            "summary": summary_path,
            "report": report_path,
        },
        raw_record_count=len(compact_records) + len(replay_records),
        status=report["replication_status"],
        command=[sys.executable, *sys.argv],
        experiment=config["experiment"],
        extra_metadata={
            "model_key": model_key,
            "model": backend.metadata(),
            "checkpoint_file_sha256": checkpoint_files,
            "compact_target_record_count": len(compact_records),
            "sequence_count": len(sequences),
            "replay_record_count": len(replay_records),
            "scoring_cache": {"hits": cache.hits, "misses": cache.misses},
        },
    )
    print(
        json.dumps(
            {
                "model_key": model_key,
                "replication_status": report["replication_status"],
                "gates": report["gates"],
                "integrity": report["integrity"],
                "outputs": {
                    "compact_raw": str(compact_path),
                    "replay_raw": str(replay_path),
                    "report": str(report_path),
                    "manifest": str(manifest_path),
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
