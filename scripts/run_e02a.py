#!/usr/bin/env python
"""Run E02-A exact-history replay and compact-evidence robustness."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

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
    load_e02a_config,
    load_jsonl,
    replay_verbose_histories,
    run_compact_records,
)
from agentmemory.evaluation.e02a_metrics import (
    annotate_reopening,
    build_e02a_report,
    evaluate_gate_r,
)
from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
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
    "evaluation/provenance.py",
    "scripts/run_e02a.py",
)


DYNAMIC_FIELDS = (
    "representation",
    "map_id",
    "seed",
    "episode_idx",
    "decision_idx",
    "memory_id",
    "memory_active",
    "evidence_observed",
    "previous_route",
    "previous_path_length",
    "previous_utility",
    "prompt_token_count",
    "minus_memory_prompt_token_count",
    "saved_p_a0_plus_memory",
    "p_a0_plus_memory",
    "p_a0_minus_memory",
    "suppression_s_t",
    "first_decision_s_1",
    "reopening_s_1_minus_s_t",
    "replay_abs_error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e02a/frozenlake_debug.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def combined_input_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        file_digest = sha256_file(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def hash_checkpoint(model_path: Path) -> tuple[str, dict[str, str]]:
    names = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "model.safetensors.index.json",
    }
    paths = sorted(
        [
            path
            for path in model_path.iterdir()
            if path.name in names or path.suffix == ".safetensors"
        ],
        key=lambda path: path.name,
    )
    if not paths:
        raise FileNotFoundError(f"no checkpoint files found in {model_path}")
    combined = hashlib.sha256()
    hashes: dict[str, str] = {}
    for index, path in enumerate(paths, start=1):
        print(f"[checkpoint hash {index}/{len(paths)}] {path.name}", flush=True)
        digest = sha256_file(path)
        hashes[path.name] = digest
        combined.update(
            path.name.encode("utf-8")
            + b"\0"
            + digest.encode("ascii")
            + b"\n"
        )
    return combined.hexdigest(), hashes


def write_jsonl(
    records: list[dict[str, Any]],
    path: Path,
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            )
    temporary.replace(path)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    fieldnames: tuple[str, ...] | None = None,
) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(fieldnames or tuple(rows[0]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=names, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_e02a_config(config_path)
    output_root = resolve(PROJECT_ROOT, config["outputs"]["root"])
    replay_path = resolve(output_root, config["outputs"]["replay_raw_file"])
    compact_path = resolve(output_root, config["outputs"]["compact_raw_file"])
    dynamic_path = resolve(output_root, config["outputs"]["dynamic_file"])
    summary_path = resolve(output_root, config["outputs"]["compact_summary_file"])
    report_path = resolve(output_root, config["outputs"]["report_file"])
    manifest_path = resolve(output_root, config["outputs"]["manifest_file"])
    destinations = (
        replay_path,
        compact_path,
        dynamic_path,
        summary_path,
        report_path,
        manifest_path,
    )
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "output paths already exist; pass --overwrite to replace them: "
            + ", ".join(str(path) for path in existing)
        )

    maps_path = resolve(PROJECT_ROOT, config["data"]["maps_file"])
    source_path = resolve(
        PROJECT_ROOT, config["data"]["source_memory_records"]
    )
    e01_path = resolve(PROJECT_ROOT, config["data"]["e01_raw_records"])
    model_path = Path(config["model"]["model_id"]).resolve()
    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = combined_input_hash(
        [maps_path, source_path, e01_path]
    )
    provenance["maps_file_sha256"] = sha256_file(maps_path)
    provenance["source_memory_file_sha256"] = sha256_file(source_path)
    provenance["e01_raw_file_sha256"] = sha256_file(e01_path)
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    provenance["checkpoint_sha256"] = checkpoint_digest
    record_provenance = {
        key: provenance[key]
        for key in (
            "config_sha256",
            "implementation_sha256",
            "data_sha256",
            "maps_file_sha256",
            "source_memory_file_sha256",
            "e01_raw_file_sha256",
            "checkpoint_sha256",
        )
    }

    all_maps = load_maps(
        maps_path,
        expected_count=int(config["data"]["available_map_count"]),
    )
    selected_ids = set(config["data"]["map_ids"])
    maps = [item for item in all_maps if item["map_id"] in selected_ids]
    if len(maps) != len(selected_ids):
        found = {item["map_id"] for item in maps}
        raise ValueError(f"missing selected maps: {sorted(selected_ids - found)}")
    selected_seeds = {int(value) for value in config["matrix"]["seeds"]}
    source_states = load_source_states(source_path, selected_ids)
    e01_records = load_jsonl(e01_path)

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
        require_equal_token_length=config["scoring"][
            "require_equal_token_length"
        ],
    )
    cache = ScoringCache.create(scorer)

    verbose_replay = replay_verbose_histories(
        e01_records=e01_records,
        scoring_cache=cache,
        provenance=record_provenance,
        model_metadata=backend.metadata(),
        selected_map_ids=selected_ids,
        selected_seeds=selected_seeds,
    )
    gate_r = evaluate_gate_r(
        verbose_replay, config["thresholds"]["gate_r_tolerance"]
    )
    print(json.dumps({"gate_r_preflight": gate_r}, indent=2), flush=True)
    if gate_r["status"] != "PASS":
        annotate_reopening(verbose_replay)
        write_jsonl(verbose_replay, replay_path, overwrite=args.overwrite)
        raise RuntimeError(
            "Gate R replay integrity failed; compact formal run stopped"
        )

    compact_records, compact_replay = run_compact_records(
        config=config,
        backend=backend,
        scoring_cache=cache,
        maps=maps,
        source_states=source_states,
        provenance=record_provenance,
    )
    replay_records = annotate_reopening(
        verbose_replay + compact_replay
    )
    report, sequences, rows = build_e02a_report(
        compact_records=compact_records,
        replay_records=replay_records,
        config=config,
        cache_hits=cache.hits,
        cache_misses=cache.misses,
    )

    expected_compact = (
        len(maps)
        * len(selected_seeds)
        * len(COMPACT_CONDITION_IDS)
        * int(config["matrix"]["target_episodes_per_cell"])
    )
    if len(compact_records) != expected_compact:
        raise RuntimeError(
            f"expected {expected_compact} compact decisions, "
            f"found {len(compact_records)}"
        )

    write_jsonl(replay_records, replay_path, overwrite=args.overwrite)
    write_jsonl(compact_records, compact_path, overwrite=args.overwrite)
    write_csv(replay_records, dynamic_path, fieldnames=DYNAMIC_FIELDS)
    write_csv(rows, summary_path)
    write_json(report, report_path)
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "replay_raw": replay_path,
            "compact_raw": compact_path,
            "dynamic_support": dynamic_path,
            "compact_summary": summary_path,
            "report": report_path,
        },
        raw_record_count=len(replay_records) + len(compact_records),
        status=report["recommendation"],
        command=[sys.executable, *sys.argv],
        experiment=config["experiment"],
        extra_metadata={
            "model": backend.metadata(),
            "checkpoint_file_sha256": checkpoint_files,
            "maps_path": str(maps_path),
            "selected_map_ids": sorted(selected_ids),
            "source_memory_records_path": str(source_path),
            "e01_raw_records_path": str(e01_path),
            "compact_target_record_count": len(compact_records),
            "compact_sequence_count": len(sequences),
            "replay_record_count": len(replay_records),
            "scoring_cache": {"hits": cache.hits, "misses": cache.misses},
        },
    )
    print(
        json.dumps(
            {
                "recommendation": report["recommendation"],
                "gates": report["gates"],
                "diagnostic_d": report["diagnostic_d"],
                "integrity": report["integrity"],
                "outputs": {
                    "replay_raw": str(replay_path),
                    "compact_raw": str(compact_path),
                    "dynamic_support": str(dynamic_path),
                    "compact_summary": str(summary_path),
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
