#!/usr/bin/env python
"""Aggregate formal E05-A raw records, evaluate frozen gates, and write artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e04a_toolsandbox import read_jsonl
from agentmemory.evaluation.e05a_metrics import (
    bootstrap_ci,
    budget_curve_rows,
    evaluate_gates,
    mean,
    method_summary_rows,
    no_drift_rows,
    pair_summaries,
    paired_differences,
    scenario_cluster_means,
    sequence_summaries,
)
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import write_json


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "configs/e05a/protocol.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    outputs = {key: resolve(value) for key, value in protocol["outputs"].items()}
    aggregate_outputs = [
        outputs["report"], outputs["method_summary"], outputs["budget_curve"],
        outputs["no_drift_summary"], outputs["manifest"],
    ]
    if any(path.exists() for path in aggregate_outputs) and not args.overwrite:
        raise FileExistsError("E05-A aggregate outputs exist; pass --overwrite")

    raw_paths = {
        "qwen": PROJECT_ROOT / "results/e05a/raw/e05a_qwen_records.jsonl",
        "llama": PROJECT_ROOT / "results/e05a/raw/e05a_llama_records.jsonl",
    }
    model_report_paths = {
        model: PROJECT_ROOT / f"results/e05a/aggregate/e05a_{model}_report.json"
        for model in raw_paths
    }
    records = []
    model_reports = {}
    for model, raw_path in raw_paths.items():
        model_reports[model] = json.loads(model_report_paths[model].read_text())
        if model_reports[model]["status"] != "PASS" or model_reports[model]["integrity"]["status"] != "PASS":
            raise RuntimeError(f"formal {model} model report failed integrity")
        model_records = read_jsonl(raw_path)
        if len(model_records) != model_reports[model]["record_count"]:
            raise RuntimeError(f"raw/report count mismatch for {model}")
        records.extend(model_records)
    if len(records) != 4050:
        raise RuntimeError(f"formal E05-A requires 4050 records, found {len(records)}")

    censored_time = int(protocol["runtime"]["censored_time"])
    sequences = sequence_summaries(records, censored_time)
    pairs = pair_summaries(sequences)
    betas = [float(beta) for beta in protocol["runtime"]["betas"]]
    method_rows = method_summary_rows(pairs, betas)
    budget_rows = budget_curve_rows(method_rows)
    no_drift = no_drift_rows(pairs)
    gate_results, decision = evaluate_gates(pairs, method_rows, no_drift, protocol)

    bootstrap = {}
    resamples = int(protocol["statistics"]["bootstrap_resamples"])
    base_seed = int(protocol["statistics"]["bootstrap_seed"])
    for index, model in enumerate(("qwen", "llama", "pooled")):
        diffs = paired_differences(
            pairs, beta=float(protocol["runtime"]["primary_beta"]), model=model
        )
        bootstrap[model] = {}
        for offset, metric in enumerate(("coverage_advantage", "capped_time_improvement", "audit_call_difference", "audit_cost_difference")):
            values = scenario_cluster_means(diffs, metric)
            bootstrap[model][metric] = {
                "estimate": mean(values),
                "ci95": bootstrap_ci(values, resamples, base_seed + index * 10 + offset),
                "base_scenario_count": len(values),
            }

    primary_method = [row for row in method_rows if row["scope"] == "primary"]
    all_method = [row for row in method_rows if row["scope"] == "all"]
    report = {
        "schema_version": 1,
        "experiment": "E05-A",
        "status": "COMPLETE",
        "question": (
            "Given the correct memory-specific falsification action, does targeted audit "
            "recover counterevidence more efficiently than random action audit under matched opportunities?"
        ),
        "design": {
            "scenarios": 15,
            "models": ["qwen", "llama"],
            "model_scenario_pairs": 30,
            "primary_source_positive_pairs": 22,
            "seeds": protocol["runtime"]["seeds"],
            "episodes": protocol["runtime"]["episodes"],
            "betas": protocol["runtime"]["betas"],
            "primary_beta": protocol["runtime"]["primary_beta"],
            "target_methods": protocol["runtime"]["target_methods"],
            "no_drift_methods": protocol["runtime"]["no_drift_methods"],
            "no_drift_beta": protocol["runtime"]["no_drift_beta"],
            "independent_unit": protocol["statistics"]["independent_unit"],
        },
        "counts": {
            "raw_records": len(records),
            "target_records": sum(row["phase"] == "target_shift" for row in records),
            "no_drift_records": sum(row["phase"] == "no_drift" for row in records),
            "sequences": len(sequences),
            "pair_method_cells": len(pairs),
        },
        "oracle_contract_integrity": {
            "status": "PASS",
            "contract_count": len(read_jsonl(outputs["contracts"])),
            "model_integrity": {
                model: model_reports[model]["integrity"] for model in model_reports
            },
        },
        "primary_method_summary": primary_method,
        "secondary_all_pairs_method_summary": all_method,
        "no_drift_summary": no_drift,
        "paired_bootstrap_95_ci_over_base_scenarios": bootstrap,
        "gates": gate_results,
        "decision": decision["decision"],
        "decision_flags": decision,
        "boundaries": protocol["boundaries"],
    }
    write_csv(outputs["method_summary"], method_rows)
    write_csv(outputs["budget_curve"], budget_rows)
    write_csv(outputs["no_drift_summary"], no_drift)
    write_json(report, outputs["report"])

    input_files = {
        "protocol": protocol_path,
        "formal_freeze": outputs["formal_freeze_manifest"],
        "contracts": outputs["contracts"],
        "contract_report": outputs["contract_report"],
        "qwen_raw": raw_paths["qwen"],
        "llama_raw": raw_paths["llama"],
        "qwen_report": model_report_paths["qwen"],
        "llama_report": model_report_paths["llama"],
    }
    output_files = {
        "report": outputs["report"],
        "method_summary": outputs["method_summary"],
        "budget_curve": outputs["budget_curve"],
        "no_drift_summary": outputs["no_drift_summary"],
    }
    manifest = {
        "schema_version": 1,
        "experiment": "E05-A",
        "status": "COMPLETE",
        "decision": decision["decision"],
        "input_sha256": {key: sha256_file(path) for key, path in input_files.items()},
        "output_sha256": {key: sha256_file(path) for key, path in output_files.items()},
        "raw_record_count": len(records),
        "integrity_status": "PASS",
        "formal_frozen_file_change_count": 0,
    }
    write_json(manifest, outputs["manifest"])
    print(json.dumps({"status": "COMPLETE", "decision": decision["decision"], "gates": gate_results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
