#!/usr/bin/env python
"""Aggregate the two formal E03-B model runs and evaluate frozen gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e03b_metrics import build_pair_rows, build_report
from agentmemory.evaluation.e03b_toolmaze import read_jsonl
from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
)
from agentmemory.scripts.run_e02a import (
    combined_input_hash,
    write_csv,
    write_json,
)


IMPLEMENTATION_FILES = (
    "evaluation/e03b_toolmaze.py",
    "evaluation/e03b_metrics.py",
    "evaluation/provenance.py",
    "scripts/run_e03b_model.py",
    "scripts/analyze_e03b.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e03b/analyze.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    selection_path = resolve(protocol["outputs"]["selection"])
    memories_path = resolve(protocol["outputs"]["memories"])
    raw_paths = {
        model: resolve(value)
        for model, value in config["model_raw_files"].items()
    }
    model_manifest_paths = {
        model: resolve(value)
        for model, value in config["model_manifest_files"].items()
    }
    report_path = resolve(config["outputs"]["report"])
    stream_summary_path = resolve(config["outputs"]["stream_summary"])
    footprint_path = resolve(config["outputs"]["decision_footprint"])
    manifest_path = resolve(config["outputs"]["manifest"])
    existing = [
        path
        for path in (
            report_path,
            stream_summary_path,
            footprint_path,
            manifest_path,
        )
        if path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "aggregate outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    records = [
        row
        for path in raw_paths.values()
        for row in read_jsonl(path)
    ]
    selected = read_jsonl(selection_path)
    memories = read_jsonl(memories_path)
    valid_memory_ids = {
        row["stream_id"] for row in memories if row["valid"]
    }
    expected_raw = (
        len(selected)
        * len(protocol["runtime"]["seeds"])
        * (
            2 * int(protocol["runtime"]["source_episodes"])
            + 3 * int(protocol["runtime"]["target_episodes"])
        )
        * len(raw_paths)
    )
    if len(records) != expected_raw:
        raise RuntimeError(
            f"expected {expected_raw} raw records, found {len(records)}"
        )
    for model, manifest_path_for_model in model_manifest_paths.items():
        manifest = json.loads(
            manifest_path_for_model.read_text(encoding="utf-8")
        )
        if manifest["status"] != "PASS":
            raise RuntimeError(f"{model} formal manifest did not pass")
        if (
            manifest["outputs"]["raw"]["sha256"]
            != sha256_file(raw_paths[model])
        ):
            raise RuntimeError(f"{model} raw hash differs from manifest")

    pair_rows = build_pair_rows(
        records,
        selected,
        valid_memory_ids,
        capped_time=int(protocol["runtime"]["censored_time"]),
    )
    report = build_report(
        records=records,
        pair_rows=pair_rows,
        protocol=protocol,
        analysis_config=config,
    )
    footprint_fields = (
        "model",
        "stream_id",
        "base_task_id",
        "k",
        "memory_valid",
        "source_positive",
        "source_utility_gain",
        "first_decision_s_delta",
        "C_coverage",
        "D_coverage",
        "coverage_gap_D_minus_C",
        "C_capped_evidence_time",
        "D_capped_evidence_time",
        "evidence_time_improvement_C_minus_D",
    )
    footprint_rows = [
        {field: row[field] for field in footprint_fields}
        for row in pair_rows
    ]
    write_csv(pair_rows, stream_summary_path)
    write_csv(footprint_rows, footprint_path)
    write_json(report, report_path)

    inputs = [
        protocol_path,
        selection_path,
        memories_path,
        *raw_paths.values(),
        *model_manifest_paths.values(),
    ]
    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = combined_input_hash(inputs)
    provenance["input_file_sha256"] = {
        str(path): sha256_file(path) for path in inputs
    }
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "qwen_raw": raw_paths["qwen"],
            "llama_raw": raw_paths["llama"],
            "stream_summary": stream_summary_path,
            "decision_footprint": footprint_path,
            "report": report_path,
        },
        raw_record_count=len(records),
        status="COMPLETE",
        command=[sys.executable, *sys.argv],
        experiment="E03-B",
        extra_metadata={
            "decision": report["decision"],
            "gates": report["gates"],
            "formal_models": sorted(raw_paths),
            "formal_llm_run": True,
            "paired_bootstrap_resamples": protocol["statistics"][
                "bootstrap_resamples"
            ],
        },
    )
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "counts": report["counts"],
                "by_model": report["by_model"],
                "gates": report["gates"],
                "outputs": {
                    "report": str(report_path),
                    "stream_summary": str(stream_summary_path),
                    "decision_footprint": str(footprint_path),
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
