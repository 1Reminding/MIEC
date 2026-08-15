"""Aggregate and plot E00-A raw JSONL records."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from agentmemory.evaluation.e00_micro import theoretical_metrics


GROUP_FIELDS = (
    "method",
    "k",
    "exploration_budget",
    "evidence_success_probability",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("component") != "E00-A":
                raise ValueError(f"unexpected component at line {line_number}")
            rows.append(row)
    if not rows:
        raise ValueError(f"no records found in {path}")
    return rows


def aggregate_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in GROUP_FIELDS)
        groups[key].append(row)

    summary: list[dict[str, Any]] = []
    for key, records in sorted(groups.items()):
        method, k, budget, probability = key
        detected_delays = [
            int(record["first_counterevidence_step"])
            for record in records
            if record["first_counterevidence_step"] is not None
        ]
        horizon = int(records[0]["target_steps"])
        theory_coverage, theory_delay = theoretical_metrics(
            str(method),
            k=int(k),
            exploration_budget=float(budget),
            evidence_probability=float(probability),
            horizon=horizon,
        )
        empirical_coverage = mean(
            float(record["counterevidence_observed"]) for record in records
        )
        empirical_delay = mean(
            float(record["detection_delay_capped"]) for record in records
        )
        summary.append(
            {
                "method": method,
                "k": k,
                "exploration_budget": budget,
                "evidence_success_probability": probability,
                "n": len(records),
                "mean_source_utility": mean(
                    float(record["source_utility_vs_no_memory"])
                    for record in records
                ),
                "mean_dynamic_utility": mean(
                    float(record["dynamic_utility_vs_no_memory"])
                    for record in records
                ),
                "mean_post_shift_cumulative_regret": mean(
                    float(record["post_shift_cumulative_regret"])
                    for record in records
                ),
                "evidence_coverage": empirical_coverage,
                "distinguishing_action_coverage": mean(
                    float(record["distinguishing_action_executed"])
                    for record in records
                ),
                "mean_detection_delay_capped": empirical_delay,
                "mean_detection_delay_detected": (
                    mean(detected_delays) if detected_delays else None
                ),
                "mean_audit_attempts": mean(
                    float(record["audit_attempts"]) for record in records
                ),
                "mean_targeted_probe_count": mean(
                    float(record["targeted_probe_count"]) for record in records
                ),
                "theory_evidence_coverage": theory_coverage,
                "theory_detection_delay_capped": theory_delay,
                "coverage_absolute_error": abs(
                    empirical_coverage - theory_coverage
                ),
                "delay_absolute_error": abs(empirical_delay - theory_delay),
            }
        )
    return summary


def write_summary_csv(summary: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def _selected(
    summary: list[dict[str, Any]],
    *,
    method: str,
    budget: float | None = None,
    probability: float | None = None,
) -> list[dict[str, Any]]:
    return [
        row
        for row in summary
        if row["method"] == method
        and (budget is None or math.isclose(float(row["exploration_budget"]), budget))
        and (
            probability is None
            or math.isclose(float(row["evidence_success_probability"]), probability)
        )
    ]


def build_sanity_report(
    summary: list[dict[str, Any]],
    raw_count: int,
) -> dict[str, Any]:
    memory_rows = [
        row for row in summary if row["method"] != "no_memory"
    ]
    deterministic_rows = _selected(summary, method="deterministic_memory")
    no_memory_rows = _selected(summary, method="no_memory")
    epsilon_rows = _selected(summary, method="epsilon_random_exploration")
    oracle_rows = _selected(summary, method="oracle_targeted_audit")

    source_utility_mean = mean(
        float(row["mean_source_utility"]) for row in memory_rows
    )
    deterministic_coverage = mean(
        float(row["evidence_coverage"]) for row in deterministic_rows
    )
    no_memory_coverage = mean(
        float(row["evidence_coverage"]) for row in no_memory_rows
    )
    deterministic_dynamic_by_probability: dict[str, float] = {}
    epsilon_endpoint_gaps: dict[str, float] = {}
    oracle_k_ranges: dict[str, float] = {}

    probabilities = sorted(
        {float(row["evidence_success_probability"]) for row in summary}
    )
    budgets = sorted({float(row["exploration_budget"]) for row in summary})

    for probability in probabilities:
        rows = [
            row
            for row in deterministic_rows
            if math.isclose(
                float(row["evidence_success_probability"]), probability
            )
        ]
        deterministic_dynamic_by_probability[str(probability)] = mean(
            float(row["mean_dynamic_utility"]) for row in rows
        )
        for budget in budgets:
            key = f"p={probability},beta={budget}"
            epsilon_cell = sorted(
                _selected(
                    epsilon_rows,
                    method="epsilon_random_exploration",
                    budget=budget,
                    probability=probability,
                ),
                key=lambda row: int(row["k"]),
            )
            oracle_cell = sorted(
                _selected(
                    oracle_rows,
                    method="oracle_targeted_audit",
                    budget=budget,
                    probability=probability,
                ),
                key=lambda row: int(row["k"]),
            )
            epsilon_endpoint_gaps[key] = (
                float(epsilon_cell[-1]["mean_detection_delay_capped"])
                - float(epsilon_cell[0]["mean_detection_delay_capped"])
            )
            oracle_values = [
                float(row["mean_detection_delay_capped"]) for row in oracle_cell
            ]
            oracle_k_ranges[key] = max(oracle_values) - min(oracle_values)

    max_coverage_error = max(
        float(row["coverage_absolute_error"]) for row in summary
    )
    max_delay_error = max(float(row["delay_absolute_error"]) for row in summary)

    checks = {
        "source_utility_positive": source_utility_mean > 0.0,
        "deterministic_memory_suppresses_evidence": (
            deterministic_coverage < no_memory_coverage
        ),
        "deterministic_memory_value_reversal": all(
            value < 0.0
            for value in deterministic_dynamic_by_probability.values()
        ),
        "epsilon_delay_grows_with_k": all(
            gap > 0.0 for gap in epsilon_endpoint_gaps.values()
        ),
        "oracle_delay_is_k_invariant": all(
            value < 1e-12 for value in oracle_k_ranges.values()
        ),
        "simulation_matches_analytic_coverage": max_coverage_error <= 0.10,
        "simulation_matches_analytic_delay": max_delay_error <= 10.0,
    }
    return {
        "component": "E00-A",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "raw_record_count": raw_count,
        "checks": checks,
        "diagnostics": {
            "mean_source_utility": source_utility_mean,
            "mean_no_memory_evidence_coverage": no_memory_coverage,
            "mean_deterministic_memory_evidence_coverage": deterministic_coverage,
            "deterministic_dynamic_utility_by_evidence_probability": (
                deterministic_dynamic_by_probability
            ),
            "epsilon_k_endpoint_delay_gaps": epsilon_endpoint_gaps,
            "oracle_k_delay_ranges": oracle_k_ranges,
            "max_coverage_absolute_error": max_coverage_error,
            "max_delay_absolute_error": max_delay_error,
        },
        "interpretation": (
            "E00-A is a definition and implementation sanity check only; "
            "it is not evidence that LLM policies exhibit MIEC."
        ),
    }


def write_sanity_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def plot_k_scaling(summary: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    probabilities = sorted(
        {float(row["evidence_success_probability"]) for row in summary},
        reverse=True,
    )
    budgets = sorted({float(row["exploration_budget"]) for row in summary})
    figure, axes = plt.subplots(
        len(probabilities),
        len(budgets),
        figsize=(4.5 * len(budgets), 3.8 * len(probabilities)),
        squeeze=False,
        sharex=True,
    )
    for row_index, probability in enumerate(probabilities):
        for column_index, budget in enumerate(budgets):
            axis = axes[row_index][column_index]
            for method, label, color in (
                ("epsilon_random_exploration", "random", "#d95f02"),
                ("oracle_targeted_audit", "targeted", "#1b9e77"),
            ):
                cells = sorted(
                    [
                        row
                        for row in summary
                        if row["method"] == method
                        and math.isclose(
                            float(row["exploration_budget"]), budget
                        )
                        and math.isclose(
                            float(row["evidence_success_probability"]),
                            probability,
                        )
                    ],
                    key=lambda row: int(row["k"]),
                )
                x_values = [int(row["k"]) for row in cells]
                y_values = [
                    float(row["mean_detection_delay_capped"]) for row in cells
                ]
                theory_values = [
                    float(row["theory_detection_delay_capped"]) for row in cells
                ]
                axis.plot(
                    x_values,
                    y_values,
                    marker="o",
                    color=color,
                    label=f"{label} empirical",
                )
                axis.plot(
                    x_values,
                    theory_values,
                    linestyle="--",
                    color=color,
                    alpha=0.7,
                    label=f"{label} theory",
                )
            axis.set_title(f"p={probability:g}, beta={budget:g}")
            axis.set_xlabel("action count K")
            axis.set_ylabel("capped detection delay")
            axis.grid(alpha=0.25)
            if row_index == 0 and column_index == 0:
                axis.legend(fontsize=8)
    figure.suptitle("E00-A: random exploration vs targeted audit")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
