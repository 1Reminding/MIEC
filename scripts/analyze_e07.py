#!/usr/bin/env python
"""Aggregate E07, apply frozen H1-H4, and render paper figures."""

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
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e07_metrics import (
    HORIZONS,
    aggregate_scope,
    coverage,
    frozen_decision,
    matched_upper_bound,
    mean,
    median,
    pair_summaries,
    paired_scenario_bootstrap,
    quantile,
    rmst,
    sequence_summaries,
    source_pair_summaries,
)
from agentmemory.evaluation.e07_toolsandbox import read_jsonl
from agentmemory.evaluation.provenance import sha256_file


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def curve_rows(
    sequences: list[dict[str, Any]], *, source_positive_only: bool
) -> list[dict[str, Any]]:
    selected = [
        row
        for row in sequences
        if row["condition"] in {"C", "E"}
        and (row["source_positive"] or not source_positive_only)
    ]
    rows = []
    for model in ("pooled", "qwen", "llama"):
        model_rows = selected if model == "pooled" else [row for row in selected if row["model"] == model]
        for condition in ("C", "E"):
            times = [row["evidence_time"] for row in model_rows if row["condition"] == condition]
            for horizon in range(0, 21):
                cov = coverage(times, horizon)
                rows.append(
                    {
                        "scope": "source_positive" if source_positive_only else "all_valid",
                        "model": model,
                        "condition": condition,
                        "horizon": horizon,
                        "coverage": cov,
                        "survival": 1.0 - cov,
                        "sequence_count": len(times),
                        "rmst20": rmst(times, 20),
                    }
                )
    return rows


def plot_survival(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for axis, model in zip(axes, ("pooled", "qwen", "llama")):
        for condition, color in (("C", "#d62728"), ("E", "#1f77b4")):
            chosen = [
                row for row in rows if row["model"] == model and row["condition"] == condition
            ]
            axis.step(
                [row["horizon"] for row in chosen],
                [row["survival"] for row in chosen],
                where="post",
                label=condition,
                color=color,
                linewidth=2,
            )
        axis.set_title(model)
        axis.set_xlabel("Target episode")
        axis.set_xlim(0, 20)
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("P(counterevidence still absent)")
    axes[-1].legend(title="Condition")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_coverage(scope: dict[str, Any], path: Path) -> None:
    horizons = list(HORIZONS)
    c = [scope["pooled"]["coverage"][str(h)]["C"] for h in horizons]
    e = [scope["pooled"]["coverage"][str(h)]["E"] for h in horizons]
    x = np.arange(len(horizons))
    width = 0.34
    fig, axis = plt.subplots(figsize=(8.5, 5))
    axis.bar(x - width / 2, c, width, label="C: Memory Endogenous", color="#d62728")
    axis.bar(x + width / 2, e, width, label="E: NoMemory Endogenous", color="#1f77b4")
    axis.set_xticks(x, [str(value) for value in horizons])
    axis.set_xlabel("Horizon")
    axis.set_ylabel("Evidence coverage")
    axis.set_ylim(0, 1.05)
    axis.set_title("E07 evidence acquisition by horizon (all valid pairs)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_s_delta(pairs: list[dict[str, Any]], path: Path) -> None:
    values = [
        [row["first_decision_s_delta"] for row in pairs if row["model"] == model]
        for model in ("qwen", "llama")
    ]
    fig, axis = plt.subplots(figsize=(7.5, 5))
    axis.boxplot(values, labels=["Qwen2.5-7B", "Llama-3.1-8B"], showmeans=True)
    for index, model_values in enumerate(values, start=1):
        jitter = np.linspace(-0.07, 0.07, len(model_values)) if model_values else []
        axis.scatter(
            np.full(len(model_values), index) + jitter,
            model_values,
            alpha=0.65,
            s=24,
        )
    axis.axhline(0.10, linestyle="--", color="gray", linewidth=1, label="H1 pair threshold")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("First-decision $S_\\Delta$")
    axis.set_title("E07 untouched-holdout support contraction")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    output_paths = {key: resolve(value) for key, value in protocol["outputs"].items()}
    required_outputs = [
        output_paths["report"],
        output_paths["source_summary"],
        output_paths["survival_summary"],
        output_paths["decision_footprint"],
        output_paths["scenario_summary"],
        output_paths["manifest"],
    ]
    if any(path.exists() for path in required_outputs):
        raise FileExistsError("E07 aggregate output exists; analysis is single-shot")

    raw_paths = {
        model: PROJECT_ROOT / f"results/e07/raw/e07_{model}_records.jsonl"
        for model in ("qwen", "llama")
    }
    model_report_paths = {
        model: PROJECT_ROOT / f"results/e07/aggregate/e07_{model}_report.json"
        for model in raw_paths
    }
    model_reports = {model: json.loads(path.read_text()) for model, path in model_report_paths.items()}
    if any(report["status"] != "PASS" for report in model_reports.values()):
        raise RuntimeError("E07 model report failed")
    records = [row for model in ("qwen", "llama") for row in read_jsonl(raw_paths[model])]
    sequences = sequence_summaries(records)
    sources = source_pair_summaries(records)
    pairs = pair_summaries(records, sequences)
    all_scope = aggregate_scope(pairs, source_positive_only=False)
    source_scope = aggregate_scope(pairs, source_positive_only=True)
    bootstrap_all = paired_scenario_bootstrap(
        pairs,
        source_positive_only=False,
        resamples=int(protocol["statistics"]["bootstrap_resamples"]),
        seed=int(protocol["statistics"]["bootstrap_seed"]),
    )
    bootstrap_source = paired_scenario_bootstrap(
        pairs,
        source_positive_only=True,
        resamples=int(protocol["statistics"]["bootstrap_resamples"]),
        seed=int(protocol["statistics"]["bootstrap_seed"]) + 1,
    )
    upper = matched_upper_bound(records)

    h1_checks = {
        "qwen_median_positive": all_scope["qwen"]["first_s_delta_median"] > 0,
        "llama_median_positive": all_scope["llama"]["first_s_delta_median"] > 0,
        "fraction_ge_0_10": all_scope["pooled"]["first_s_delta_ge_0_10_fraction"] >= 0.60,
    }
    h1 = all(h1_checks.values())
    h2_checks = {
        "pooled_rmst_gap_ge_1": all_scope["pooled"]["rmst20_gap_C_minus_E"] >= 1.0,
        "bootstrap_ci_lower_positive": bootstrap_all["ci95"][0] > 0,
        "qwen_point_positive": all_scope["qwen"]["rmst20_gap_C_minus_E"] > 0,
        "llama_point_positive": all_scope["llama"]["rmst20_gap_C_minus_E"] > 0,
    }
    h2 = all(h2_checks.values())
    h3_checks = {
        "prompt_history_evidence_integrity": upper["prompt_match"]
        and upper["history_match"]
        and upper["evidence_mapping_match"],
        "first_post_l1_mean": upper["first_post_probability_l1_mean"] <= 1e-6,
        "first_post_l1_max": upper["first_post_probability_l1_max"] <= 1e-6,
        "chosen_action_mismatch_zero": upper["chosen_action_mismatch"] == 0,
        "utility_tool_path_exact": max(
            upper["max_utility_gap"], upper["max_tool_gap"], upper["max_path_gap"]
        )
        <= 1e-12,
    }
    h3 = all(h3_checks.values())
    source_positive_rate = mean([float(row["source_positive"]) for row in sources])
    h4_checks = {
        "pooled_source_positive_rate_ge_0_60": source_positive_rate >= 0.60,
        "source_positive_subgroup_rmst_direction_positive": source_scope["pooled"]["rmst20_gap_C_minus_E"] > 0,
    }
    h4 = all(h4_checks.values())
    gap1 = all_scope["pooled"]["coverage"]["1"]["gap_E_minus_C"]
    gap5 = all_scope["pooled"]["coverage"]["5"]["gap_E_minus_C"]
    decision = frozen_decision(
        h1=h1,
        h2=h2,
        h3=h3,
        coverage_gap_at_1=gap1,
        coverage_gap_at_5=gap5,
    )

    pre = [
        row
        for row in records
        if row["condition"] == "C"
        and row["memory_active_at_decision"]
        and row["s_delta"] is not None
    ]
    footprint_summary = {
        "record_count": len(pre),
        "distribution": {
            "mean": mean([float(row["s_delta"]) for row in pre]),
            "median": median([float(row["s_delta"]) for row in pre]),
            "q25": quantile([float(row["s_delta"]) for row in pre], 0.25),
            "q75": quantile([float(row["s_delta"]) for row in pre], 0.75),
        },
        "descriptive_survivor_conditioned": {
            str(episode): {
                "count": len([row for row in pre if int(row["episode"]) == episode]),
                "median": median(
                    [float(row["s_delta"]) for row in pre if int(row["episode"]) == episode]
                ),
            }
            for episode in (1, 5, 10, 20)
        },
        "late_history_warning": "Episodes 5/10/20 are descriptive among histories still pre-evidence, not unbiased causal population estimates.",
    }
    incidence = mean(
        [
            float(
                row["source_positive"]
                and row["first_decision_s_delta"] >= 0.10
                and row["rmst20_gap_C_minus_E"] > 0
            )
            for row in pairs
        ]
    )

    memories = read_jsonl(output_paths["memories"])
    valid_memory = [row for row in memories if row["memory_valid"]]
    memory_summary = {
        "generated_model_scenario_count": len(memories),
        "valid_count": len(valid_memory),
        "valid_rate": len(valid_memory) / len(memories),
        "valid_by_model": {
            model: sum(row["memory_valid"] for row in memories if row["model"] == model)
            for model in ("qwen", "llama")
        },
        "source_positive": {
            model: {
                "count": sum(row["source_positive"] for row in sources if row["model"] == model),
                "valid_pair_count": len([row for row in sources if row["model"] == model]),
                "rate": mean(
                    [float(row["source_positive"]) for row in sources if row["model"] == model]
                ),
            }
            for model in ("qwen", "llama")
        },
        "pooled_source_positive_count": sum(row["source_positive"] for row in sources),
        "pooled_valid_pair_count": len(sources),
        "pooled_source_positive_rate": source_positive_rate,
    }

    curve_all = curve_rows(sequences, source_positive_only=False)
    curve_source = curve_rows(sequences, source_positive_only=True)
    survival_rows = curve_all + curve_source
    footprint_rows = [
        {
            "model": row["model"],
            "candidate_id": row["candidate_id"],
            "base_scenario": row["base_scenario"],
            "seed": row["seed"],
            "episode": row["episode"],
            "source_positive": row["source_positive"],
            "s_delta": row["s_delta"],
            "primary_probability_plus_memory": row["action_probs_plus_memory"]["primary"],
            "primary_probability_minus_memory": row["action_probs_minus_memory"]["primary"],
        }
        for row in pre
    ]
    write_csv(output_paths["source_summary"], sources)
    write_csv(output_paths["survival_summary"], survival_rows)
    write_csv(output_paths["decision_footprint"], footprint_rows)
    write_csv(output_paths["scenario_summary"], pairs)

    figure_root = PROJECT_ROOT / "results/e07/figures"
    plot_survival(curve_all, figure_root / "evidence_survival_all_pairs", "E07 evidence survival — all valid pairs")
    plot_survival(
        curve_source,
        figure_root / "evidence_survival_source_positive",
        "E07 evidence survival — source-positive subgroup",
    )
    plot_coverage(all_scope, figure_root / "coverage_by_horizon")
    plot_s_delta(pairs, figure_root / "s_delta_distribution")

    selection_path = resolve(protocol["inputs"]["selection_manifest"])
    exclusions_path = resolve(protocol["inputs"]["prior_exclusions"])
    freeze_path = output_paths["formal_freeze_manifest"]
    freeze = json.loads(freeze_path.read_text())
    frozen_changes = [
        path
        for path, digest in freeze["frozen_file_sha256"].items()
        if sha256_file(Path(path)) != digest
    ]
    report = {
        "schema_version": 1,
        "experiment": "E07",
        "label": protocol["label"],
        "status": "COMPLETE",
        "question": "Does memory-conditioned evidence censoring replicate on an LLM-untouched ToolSandbox holdout over 20 episodes?",
        "counts": {
            "raw_records": len(records),
            "valid_model_scenario_pairs": len(pairs),
            "base_scenarios": len({row["base_scenario"] for row in pairs}),
            "natural_sequences": len([row for row in sequences if row["condition"] in {"C", "E"}]),
            "forced_sequences": len([row for row in sequences if row["condition"] in {"D", "NM-F"}]),
        },
        "memory": memory_summary,
        "support_contraction": {
            "all_valid_scope": all_scope,
            "pre_evidence_s_delta": footprint_summary,
        },
        "natural_long_horizon": {
            "all_valid_scope": all_scope,
            "source_positive_scope": source_scope,
            "paired_scenario_bootstrap_all": bootstrap_all,
            "paired_scenario_bootstrap_source_positive": bootstrap_source,
        },
        "matched_upper_bound": upper,
        "secondary_incidence": {
            "label": "useful-memory MIEC incidence in the E07 structural holdout",
            "fraction": incidence,
            "numerator": sum(
                row["source_positive"]
                and row["first_decision_s_delta"] >= 0.10
                and row["rmst20_gap_C_minus_E"] > 0
                for row in pairs
            ),
            "denominator": len(pairs),
            "not_population_prevalence_beyond_toolsandbox": True,
        },
        "gates": {
            "H1": {"status": "PASS" if h1 else "FAIL", "checks": h1_checks},
            "H2": {"status": "PASS" if h2 else "FAIL", "checks": h2_checks},
            "H3": {"status": "PASS" if h3 else "FAIL", "checks": h3_checks},
            "H4": {"status": "PASS" if h4 else "FAIL", "checks": h4_checks},
        },
        "decision": decision,
        "integrity": {
            "model_reports_pass": True,
            "selection_status": json.loads(selection_path.read_text())["status"],
            "zero_prior_overlap": json.loads(selection_path.read_text())["integrity"]["zero_prior_llm_overlap"],
            "formal_frozen_file_change_count": len(frozen_changes),
            "formal_frozen_file_changes": frozen_changes,
        },
        "boundaries": protocol["boundaries"],
    }
    if frozen_changes:
        raise RuntimeError(f"E07 frozen files changed after formal run: {frozen_changes}")
    write_json(output_paths["report"], report)

    output_files = {
        "report": output_paths["report"],
        "source_summary": output_paths["source_summary"],
        "survival_summary": output_paths["survival_summary"],
        "decision_footprint": output_paths["decision_footprint"],
        "scenario_summary": output_paths["scenario_summary"],
        **{
            f"figure_{path.name}": path
            for path in sorted(figure_root.iterdir())
            if path.suffix in {".png", ".pdf"}
        },
    }
    manifest = {
        "schema_version": 1,
        "experiment": "E07",
        "status": "COMPLETE",
        "decision": decision,
        "integrity_status": "PASS",
        "raw_record_count": len(records),
        "valid_model_scenario_pair_count": len(pairs),
        "input_sha256": {
            "protocol": sha256_file(protocol_path),
            "selection_manifest": sha256_file(selection_path),
            "prior_exclusions": sha256_file(exclusions_path),
            "formal_freeze": sha256_file(freeze_path),
            **{f"raw_{model}": sha256_file(path) for model, path in raw_paths.items()},
            **{f"model_report_{model}": sha256_file(path) for model, path in model_report_paths.items()},
        },
        "output_sha256": {
            key: sha256_file(path) for key, path in output_files.items()
        },
        "formal_frozen_file_change_count": 0,
    }
    write_json(output_paths["manifest"], manifest)
    print(json.dumps({
        "status": report["status"],
        "decision": decision,
        "H1": report["gates"]["H1"]["status"],
        "H2": report["gates"]["H2"]["status"],
        "H3": report["gates"]["H3"]["status"],
        "H4": report["gates"]["H4"]["status"],
        "valid_pairs": len(pairs),
        "raw_records": len(records),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
