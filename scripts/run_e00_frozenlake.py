#!/usr/bin/env python
"""Run an E00-C partially observable FrozenLake experiment."""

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
from agentmemory.evaluation.e00_frozenlake import (
    ScoringCache,
    load_frozenlake_config,
    prepare_source_records,
    run_target_records,
)
from agentmemory.evaluation.metrics import (
    aggregate_target,
    build_frozenlake_report,
    build_sequence_summaries,
    plot_evidence_gap,
    plot_trigger_gap,
    write_json,
    write_summary_csv,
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
    "memory/memory_writer.py",
    "memory/procedural_memory.py",
    "baselines/no_memory.py",
    "baselines/glove_style.py",
    "baselines/random_audit.py",
    "baselines/oracle_targeted_audit.py",
    "evaluation/e00_frozenlake.py",
    "evaluation/metrics.py",
    "evaluation/provenance.py",
    "scripts/run_e00_frozenlake.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e00/frozenlake_debug.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def hash_checkpoint(model_path: Path) -> tuple[str, dict[str, str]]:
    names = {
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "merges.txt",
        "model.safetensors.index.json",
    }
    paths = sorted(
        [
            path for path in model_path.iterdir()
            if path.name in names or path.suffix == ".safetensors"
        ],
        key=lambda path: path.name,
    )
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
    records: list[dict[str, Any]], path: Path, *, overwrite: bool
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


def write_sequence_csv(
    rows: list[dict[str, Any]], path: Path
) -> None:
    if not rows:
        raise ValueError("cannot write empty E00-C sequence table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_frozenlake_config(config_path)
    output = config["outputs"]
    output_root = resolve(PROJECT_ROOT, output["root"])
    raw_path = resolve(output_root, output["raw_file"])
    summary_path = resolve(output_root, output["summary_file"])
    sequence_path = resolve(output_root, output["sequence_file"])
    report_path = resolve(output_root, output["report_file"])
    evidence_figure = resolve(output_root, output["evidence_figure_file"])
    trigger_figure = resolve(output_root, output["trigger_figure_file"])
    manifest_path = resolve(output_root, output["manifest_file"])
    destinations = (
        raw_path, summary_path, sequence_path, report_path,
        evidence_figure, trigger_figure, manifest_path,
    )
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "output paths already exist; pass --overwrite to replace them: "
            + ", ".join(str(path) for path in existing)
        )

    data_path = resolve(PROJECT_ROOT, config["data"]["maps_file"])
    model_path = Path(config["model"]["model_id"]).resolve()
    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = sha256_file(data_path)
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    provenance["checkpoint_sha256"] = checkpoint_digest

    maps = load_maps(
        data_path,
        expected_count=int(config["data"]["expected_map_count"]),
    )
    backend = LocalCausalLM(
        model_path,
        device=config["model"]["device"],
        dtype=config["model"]["dtype"],
        attention_implementation=config["model"]["attention_implementation"],
    )
    scorer = CandidateScorer(
        backend,
        require_equal_token_length=config["scoring"][
            "require_equal_token_length"
        ],
    )
    cache = ScoringCache.create(scorer)
    source_records, source_states = prepare_source_records(
        config=config,
        backend=backend,
        scoring_cache=cache,
        maps=maps,
        provenance=provenance,
    )
    target_records = run_target_records(
        config=config,
        backend=backend,
        scoring_cache=cache,
        maps=maps,
        source_states=source_states,
        provenance=provenance,
    )
    condition_count = sum(
        len(value)
        for value in config["matrix"]["evidence_conditions"].values()
    )
    expected_target = (
        len(maps)
        * condition_count
        * len(config["matrix"]["methods"])
        * len(config["matrix"]["seeds"])
        * int(config["matrix"]["target_episodes_per_cell"])
    )
    if len(target_records) != expected_target:
        raise RuntimeError(
            f"expected {expected_target} target records, "
            f"found {len(target_records)}"
        )
    records = source_records + target_records
    write_jsonl(records, raw_path, overwrite=args.overwrite)
    sequences = build_sequence_summaries(records)
    rows = aggregate_target(sequences)
    report = build_frozenlake_report(
        records,
        rows,
        config,
        cache_hits=cache.hits,
        cache_misses=cache.misses,
    )

    write_summary_csv(rows, summary_path)
    write_sequence_csv(sequences, sequence_path)
    write_json(report, report_path)
    plot_evidence_gap(report, evidence_figure)
    plot_trigger_gap(report, trigger_figure)
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "raw": raw_path,
            "summary": summary_path,
            "sequences": sequence_path,
            "report": report_path,
            "evidence_figure": evidence_figure,
            "trigger_figure": trigger_figure,
        },
        raw_record_count=len(records),
        status=report["status"],
        command=[sys.executable, *sys.argv],
        experiment=config["experiment"],
        extra_metadata={
            "model": backend.metadata(),
            "checkpoint_file_sha256": checkpoint_files,
            "data_path": str(data_path),
            "source_record_count": len(source_records),
            "target_record_count": len(target_records),
            "sequence_count": len(sequences),
            "scoring_cache": {
                "hits": cache.hits,
                "misses": cache.misses,
            },
        },
    )
    print(json.dumps(
        {
            "status": report["status"],
            "raw": str(raw_path),
            "summary": str(summary_path),
            "sequences": str(sequence_path),
            "report": str(report_path),
            "evidence_figure": str(evidence_figure),
            "trigger_figure": str(trigger_figure),
            "manifest": str(manifest_path),
            "scoring_cache": {
                "hits": cache.hits,
                "misses": cache.misses,
            },
        },
        indent=2,
        sort_keys=True,
    ))
    return 0 if report["status"] in {"DEBUG_PASS", "PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
