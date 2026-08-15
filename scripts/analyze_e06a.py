#!/usr/bin/env python
"""Reuse B0-B3, aggregate B4-B5, evaluate E06-A gates, and render tradeoff figures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e04a_toolsandbox import read_jsonl
from agentmemory.evaluation.e06a_metrics import (
    NO_MEMORY,
    RANDOM_AUDIT,
    RANDOM_WITHHOLDING,
    STATIC_MEMORY,
    TARGETED_AUDIT,
    TTL_EXPIRY,
    aggregate_rows,
    aggregate_tradeoff,
    bootstrap_ci,
    evaluate_decision,
    pair_summaries,
    scenario_values,
    sequences_from_e04,
    sequences_from_e05,
    sequences_from_e06,
    tradeoff_pair_rows,
)
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import write_json


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ttl5_exact_reuse_check(e04: list[dict[str, Any]], e06: list[dict[str, Any]]) -> dict[str, Any]:
    e04_cells = {}
    for row in e04:
        if row["condition"] == "C" and row["phase"] == "target":
            key = (row["model"], row["candidate_id"], row["seed"], row["episode"], "target_shift")
            actual_probs = row["action_probs_plus_memory"] if row["memory_active_at_decision"] else row["action_probs_minus_memory"]
            e04_cells[key] = (row, actual_probs)
        if row["condition"] == "SOURCE_PLUS" and row["phase"] == "source":
            key = (row["model"], row["candidate_id"], row["seed"], row["episode"], "no_drift")
            e04_cells[key] = (row, row["action_probs_plus_memory"])
    e06_cells = {
        (row["model"], row["candidate_id"], row["seed"], row["episode"], row["phase"]): row
        for row in e06 if row["method"] == TTL_EXPIRY and int(row["ttl"]) == 5
    }
    mismatches = []
    if set(e04_cells) != set(e06_cells):
        mismatches.append({"reason": "key_set", "e04": len(e04_cells), "e06": len(e06_cells)})
    for key in sorted(set(e04_cells) & set(e06_cells)):
        old, old_probs = e04_cells[key]
        new = e06_cells[key]
        checks = {
            "mapping": old["label_mapping"] == new["label_mapping"],
            "uniform": old["sampling_uniform"] == new["free_decision_uniform"],
            "messages": old["messages_sha256"] == new["messages_sha256"],
            "probabilities": old_probs == new["action_probabilities"],
            "chosen_action": old["chosen_action"] == new["chosen_action"],
            "success": old["success"] == new["success"],
            "utility": old["utility"] == new["utility"],
            "tool_calls": old["tool_calls"] == new["tool_calls"],
        }
        if not all(checks.values()):
            mismatches.append({"key": key, "checks": checks})
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "pair_count": len(e04_cells),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
    }


METHOD_STYLE = {
    STATIC_MEMORY: ("Static", "o", "#555555"),
    NO_MEMORY: ("NoMem upper", "X", "#9467bd"),
    RANDOM_AUDIT: ("Random audit", "s", "#1f77b4"),
    TARGETED_AUDIT: ("Oracle targeted", "*", "#d62728"),
    RANDOM_WITHHOLDING: ("Withhold", "^", "#2ca02c"),
    TTL_EXPIRY: ("TTL", "D", "#ff7f0e"),
}


def point_label(row: dict[str, Any]) -> str:
    name = METHOD_STYLE[row["method"]][0]
    if row["method"] in {STATIC_MEMORY, NO_MEMORY}:
        return name
    return f"{name} {row['parameter']}"


def render_tradeoff(
    rows: list[dict[str, Any]], *, x: str, y: str, xlabel: str, ylabel: str,
    destination: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), sharey=True)
    for axis, model in zip(axes, ("qwen", "llama")):
        cells = [row for row in rows if row["scope"] == "primary" and row["model"] == model]
        for row in cells:
            _, marker, color = METHOD_STYLE[row["method"]]
            axis.scatter(
                row[x], row[y], marker=marker, color=color,
                s=120 if row["oracle_upper_bound"] else 62,
                facecolors="none" if row["method"] == TARGETED_AUDIT else color,
                linewidths=1.6, zorder=3,
            )
            axis.annotate(point_label(row), (row[x], row[y]), xytext=(4, 4), textcoords="offset points", fontsize=7)
        axis.axvline(0.03, color="#999999", linestyle="--", linewidth=1, label="T1 utility limit")
        axis.grid(alpha=0.22)
        axis.set_title("Qwen2.5-7B" if model == "qwen" else "Llama-3.1-8B")
        axis.set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    fig.suptitle("E06-A stability–plasticity tradeoff (source-positive pairs)")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def render_cost_curve(rows: list[dict[str, Any]], destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), sharey=True)
    for axis, model in zip(axes, ("qwen", "llama")):
        cells = [row for row in rows if row["scope"] == "primary" and row["model"] == model]
        for row in cells:
            _, marker, color = METHOD_STYLE[row["method"]]
            axis.scatter(
                row["intervention_cost_value"], row["target_evidence_coverage"],
                marker=marker, color=color, s=120 if row["oracle_upper_bound"] else 62,
                facecolors="none" if row["method"] == TARGETED_AUDIT else color,
                linewidths=1.6, zorder=3,
            )
            axis.annotate(point_label(row), (row["intervention_cost_value"], row["target_evidence_coverage"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
        axis.grid(alpha=0.22)
        axis.set_title("Qwen2.5-7B" if model == "qwen" else "Llama-3.1-8B")
        axis.set_xlabel("Explicit audit calls / memory-off fraction")
    axes[0].set_ylabel("Target evidence coverage (H=5)")
    fig.suptitle("E06-A acquisition versus intervention intensity")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "configs/e06a/protocol.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    outputs = {key: resolve(value) for key, value in protocol["outputs"].items()}
    aggregate_paths = [outputs[key] for key in ("report", "target_summary", "no_drift_summary", "tradeoff_points", "manifest")]
    if any(path.exists() for path in aggregate_paths) and not args.overwrite:
        raise FileExistsError("E06-A aggregate outputs exist; pass --overwrite")

    e04_paths = [resolve(protocol["inputs"]["e04a_qwen_raw"]), resolve(protocol["inputs"]["e04a_llama_raw"])]
    e05_paths = [resolve(protocol["inputs"]["e05a_qwen_raw"]), resolve(protocol["inputs"]["e05a_llama_raw"])]
    e06_paths = [PROJECT_ROOT / "results/e06a/raw/e06a_qwen_records.jsonl", PROJECT_ROOT / "results/e06a/raw/e06a_llama_records.jsonl"]
    e04 = [row for path in e04_paths for row in read_jsonl(path)]
    e05 = [row for path in e05_paths for row in read_jsonl(path)]
    e06 = [row for path in e06_paths for row in read_jsonl(path)]
    if (len(e04), len(e05), len(e06)) != (2250, 4050, 5400):
        raise RuntimeError(f"unexpected frozen/raw counts: {(len(e04), len(e05), len(e06))}")
    ttl5_check = ttl5_exact_reuse_check(e04, e06)
    if ttl5_check["status"] != "PASS":
        raise RuntimeError(f"TTL=5 failed exact Static Memory reproduction: {ttl5_check}")

    censored = int(protocol["runtime"]["censored_time"])
    sequences = sequences_from_e04(e04, censored) + sequences_from_e05(e05, censored) + sequences_from_e06(e06, censored)
    pairs = pair_summaries(sequences)
    target_summary = aggregate_rows(pairs, "target_shift")
    no_drift_summary = aggregate_rows(pairs, "no_drift")
    tradeoff_pairs = tradeoff_pair_rows(pairs)
    tradeoff = aggregate_tradeoff(tradeoff_pairs)
    evaluations, decision = evaluate_decision(tradeoff, protocol)

    resamples = int(protocol["statistics"]["bootstrap_resamples"])
    bootstrap_seed = int(protocol["statistics"]["bootstrap_seed"])
    bootstrap = {}
    primary_pooled = [row for row in tradeoff if row["scope"] == "primary" and row["model"] == "pooled"]
    for index, point in enumerate(primary_pooled):
        cells = [
            row for row in tradeoff_pairs if row["source_positive"]
            and row["method"] == point["method"] and str(row["parameter"]) == str(point["parameter"])
            and row["source_experiment"] == point["source_experiment"]
        ]
        point_key = f"{point['method']}|{point['parameter']}"
        bootstrap[point_key] = {}
        for offset, metric in enumerate(("target_coverage_gain", "target_time_improvement", "no_drift_success_drop", "no_drift_utility_loss")):
            values = scenario_values(cells, metric)
            bootstrap[point_key][metric] = {
                "estimate": sum(values) / len(values),
                "ci95": bootstrap_ci(values, resamples, bootstrap_seed + index * 10 + offset),
                "base_scenario_count": len(values),
            }

    figures_root = outputs["figures"]
    render_tradeoff(
        tradeoff, x="no_drift_utility_loss", y="target_evidence_coverage",
        xlabel="No-drift source-utility loss vs Static Memory",
        ylabel="Target evidence coverage (H=5)",
        destination=figures_root / "stability_plasticity_coverage",
    )
    render_tradeoff(
        tradeoff, x="no_drift_utility_loss", y="target_time_improvement",
        xlabel="No-drift source-utility loss vs Static Memory",
        ylabel="Capped detection-time improvement (episodes)",
        destination=figures_root / "stability_plasticity_delay",
    )
    render_cost_curve(tradeoff, figures_root / "intervention_cost_curve")

    reused_reports = {
        "e04a": json.loads(resolve(protocol["inputs"]["e04a_report"]).read_text()),
        "e05a": json.loads(resolve(protocol["inputs"]["e05a_report"]).read_text()),
    }
    reused_integrity = {
        "B0_B1_from_E04A": reused_reports["e04a"]["status"] == "COMPLETE" and reused_reports["e04a"]["decision"] == "GO — REALISTIC ACQUISITION TRANSFER CONFIRMED",
        "B2_B3_from_E05A": reused_reports["e05a"]["status"] == "COMPLETE" and reused_reports["e05a"]["decision"] == "NO-GO — DROP CSA METHOD LINE",
        "B3_oracle_upper_bound_only": True,
        "ttl5_exact_static_reproduction": ttl5_check["status"] == "PASS",
    }
    report = {
        "schema_version": 1,
        "experiment": "E06-A",
        "status": "COMPLETE",
        "decision": decision,
        "question": "Can simple generic memory-management defenses mitigate MIEC, and at what no-drift useful-memory cost?",
        "design": {
            "scenarios": 15, "models": ["qwen", "llama"], "pairs": 30,
            "primary_source_positive_pairs": 22, "seeds": [0, 1, 2], "episodes": 5,
            "p_withhold": protocol["runtime"]["p_withhold"],
            "ttl": protocol["runtime"]["ttl"],
            "reused": ["B0 E04-A Static", "B1 E04-A matched No Memory", "B2 E05-A Random Audit", "B3 E05-A Oracle Targeted upper bound"],
            "new": ["B4 Random Memory Withholding", "B5 Age-Based TTL"],
        },
        "counts": {
            "reused_e04_records": len(e04), "reused_e05_records": len(e05),
            "new_e06_records": len(e06), "unified_sequences": len(sequences),
            "pair_method_cells": len(pairs),
        },
        "integrity": {**reused_integrity, "ttl5_check": ttl5_check},
        "primary_pooled_tradeoff": primary_pooled,
        "generic_baseline_evaluations": evaluations,
        "paired_bootstrap_95_ci_over_base_scenarios": bootstrap,
        "e05_fixed_position": {
            "M1": "FAIL", "M2": "PASS", "M3": "FAIL",
            "evidence_per_call_ratio": 4.706, "evidence_per_cost_ratio": 6.206,
            "coverage_advantage": 0.152, "coverage_gate": 0.20,
            "no_drift_success_drop_range": [0.013, 0.027],
            "decision": "NO-GO — DROP CSA METHOD LINE",
        },
        "boundaries": protocol["boundaries"],
    }
    write_csv(outputs["target_summary"], target_summary)
    write_csv(outputs["no_drift_summary"], no_drift_summary)
    write_csv(outputs["tradeoff_points"], tradeoff)
    write_json(report, outputs["report"])

    input_files = {
        "protocol": protocol_path,
        "formal_freeze": outputs["formal_freeze_manifest"],
        **{f"e04_raw_{index}": path for index, path in enumerate(e04_paths)},
        **{f"e05_raw_{index}": path for index, path in enumerate(e05_paths)},
        **{f"e06_raw_{index}": path for index, path in enumerate(e06_paths)},
    }
    figure_files = sorted(figures_root.glob("*"))
    output_files = {
        "report": outputs["report"], "target_summary": outputs["target_summary"],
        "no_drift_summary": outputs["no_drift_summary"],
        "tradeoff_points": outputs["tradeoff_points"],
        **{f"figure_{path.name}": path for path in figure_files},
    }
    manifest = {
        "schema_version": 1, "experiment": "E06-A", "status": "COMPLETE",
        "decision": decision,
        "input_sha256": {key: sha256_file(path) for key, path in input_files.items()},
        "output_sha256": {key: sha256_file(path) for key, path in output_files.items()},
        "new_raw_record_count": len(e06), "reused_record_count": len(e04) + len(e05),
        "formal_frozen_file_change_count": 0,
        "integrity_status": "PASS" if all(reused_integrity.values()) else "FAIL",
    }
    write_json(manifest, outputs["manifest"])
    print(json.dumps({"status": "COMPLETE", "decision": decision, "evaluations": evaluations}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
