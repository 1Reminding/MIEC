#!/usr/bin/env python
"""Run E01 matched-evidence FrozenLake with oracle revocation."""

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
from agentmemory.evaluation.e01_frozenlake import (
    CONDITION_IDS,
    load_e01_config,
    load_source_states,
    run_target_records,
    source_reference_records,
)
from agentmemory.evaluation.e01_metrics import (
    aggregate_sequences,
    build_report,
    build_sequence_summaries,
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
    "memory/oracle_revocation.py",
    "evaluation/e00_micro.py",
    "evaluation/e00_frozenlake.py",
    "evaluation/e01_frozenlake.py",
    "evaluation/e01_metrics.py",
    "evaluation/provenance.py",
    "scripts/run_e01_frozenlake.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e01/frozenlake_debug.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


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


def combined_input_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        file_digest = sha256_file(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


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


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_e01_config(config_path)
    output_root = resolve(PROJECT_ROOT, config["outputs"]["root"])
    raw_path = resolve(output_root, config["outputs"]["raw_file"])
    summary_path = resolve(output_root, config["outputs"]["summary_file"])
    sequence_path = resolve(output_root, config["outputs"]["sequence_file"])
    report_path = resolve(output_root, config["outputs"]["report_file"])
    manifest_path = resolve(output_root, config["outputs"]["manifest_file"])
    destinations = (
        raw_path,
        summary_path,
        sequence_path,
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
    model_path = Path(config["model"]["model_id"]).resolve()
    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = combined_input_hash([maps_path, source_path])
    provenance["maps_file_sha256"] = sha256_file(maps_path)
    provenance["source_memory_file_sha256"] = sha256_file(source_path)
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    provenance["checkpoint_sha256"] = checkpoint_digest

    maps = load_maps(
        maps_path,
        expected_count=int(config["data"]["expected_map_count"]),
    )
    source_states = load_source_states(
        source_path, {item["map_id"] for item in maps}
    )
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
    source_records = source_reference_records(source_states, provenance)
    target_records = run_target_records(
        config=config,
        backend=backend,
        scoring_cache=cache,
        maps=maps,
        source_states=source_states,
        provenance=provenance,
    )
    expected_target = (
        len(maps)
        * len(CONDITION_IDS)
        * len(config["matrix"]["seeds"])
        * int(config["matrix"]["target_episodes_per_cell"])
    )
    if len(target_records) != expected_target:
        raise RuntimeError(
            f"expected {expected_target} target records, "
            f"found {len(target_records)}"
        )

    records = source_records + target_records
    sequences = build_sequence_summaries(records)
    rows = aggregate_sequences(sequences)
    report = build_report(
        records,
        sequences,
        rows,
        config,
        cache_hits=cache.hits,
        cache_misses=cache.misses,
    )
    write_jsonl(records, raw_path, overwrite=args.overwrite)
    write_csv(rows, summary_path)
    write_csv(sequences, sequence_path)
    write_json(report, report_path)
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "raw": raw_path,
            "summary": summary_path,
            "sequences": sequence_path,
            "report": report_path,
        },
        raw_record_count=len(records),
        status=report["recommendation"],
        command=[sys.executable, *sys.argv],
        experiment=config["experiment"],
        extra_metadata={
            "model": backend.metadata(),
            "checkpoint_file_sha256": checkpoint_files,
            "maps_path": str(maps_path),
            "source_memory_records_path": str(source_path),
            "source_record_count": len(source_records),
            "target_record_count": len(target_records),
            "sequence_count": len(sequences),
            "scoring_cache": {"hits": cache.hits, "misses": cache.misses},
        },
    )
    print(
        json.dumps(
            {
                "recommendation": report["recommendation"],
                "raw": str(raw_path),
                "summary": str(summary_path),
                "sequences": str(sequence_path),
                "report": str(report_path),
                "manifest": str(manifest_path),
                "scoring_cache": {
                    "hits": cache.hits,
                    "misses": cache.misses,
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
