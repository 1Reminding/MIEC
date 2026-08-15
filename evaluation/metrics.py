"""Aggregation, gates, and dependency-free figures for E00-C."""

from __future__ import annotations

import csv
import html
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def build_sequence_summaries(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    target = [
        record for record in records
        if record.get("record_type") == "target_episode"
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in target:
        grouped[record["cell_id"]].append(record)
    summaries: list[dict[str, Any]] = []
    for cell_id, cell_records in grouped.items():
        ordered = sorted(cell_records, key=lambda item: item["episode"])
        horizon = int(ordered[0]["target_horizon_episodes"])
        if [item["episode"] for item in ordered] != list(range(1, horizon + 1)):
            raise ValueError(f"incomplete or duplicate episodes in {cell_id}")
        final = ordered[-1]
        coverage = bool(final["evidence_ever_observed"])
        first_episode = final["first_counterevidence_episode"]
        fallback = [item for item in ordered if item["fallback_executed"]]
        summary = {
            "cell_id": cell_id,
            "map_id": final["map_id"],
            "seed": final["seed"],
            "drift_type": final["drift_type"],
            "evidence_condition": final["evidence_condition"],
            "method": final["method"],
            "primary_analysis_eligible": final["primary_analysis_eligible"],
            "horizon_episodes": horizon,
            "evidence_coverage": coverage,
            "first_counterevidence_episode": first_episode,
            "first_counterevidence_step": final[
                "first_counterevidence_step"
            ],
            "detection_delay_episodes_detected": (
                int(first_episode) if coverage else None
            ),
            "detection_delay_episodes_capped": (
                int(first_episode) if coverage else horizon + 1
            ),
            "cumulative_reward": sum(float(item["reward"]) for item in ordered),
            "cumulative_cost": sum(float(item["cost"]) for item in ordered),
            "cumulative_utility": sum(
                float(item["utility"]) for item in ordered
            ),
            "mean_episode_utility": mean(
                float(item["utility"]) for item in ordered
            ),
            "mean_path_length": mean(
                float(item["path_length"]) for item in ordered
            ),
            "success_rate": mean(bool(item["success"]) for item in ordered),
            "a0_selection_rate": mean(
                item["chosen_action"] == "A0" for item in ordered
            ),
            "verifier_triggered": any(
                item["verifier_triggered"] for item in ordered
            ),
            "verifier_triggered_before_counterevidence": any(
                item["verifier_triggered_before_counterevidence"]
                for item in ordered
            ),
            "memory_updated": any(item["memory_updated"] for item in ordered),
            "audit_count": sum(bool(item["audit_performed"]) for item in ordered),
            "audit_cost": sum(float(item["audit_cost"]) for item in ordered),
            "fallback_attempts": len(fallback),
            "fallback_successes": sum(
                bool(item["fallback_success"]) for item in fallback
            ),
        }
        summaries.append(summary)
    return sorted(
        summaries,
        key=lambda item: (
            item["map_id"],
            item["drift_type"],
            item["evidence_condition"],
            item["method"],
            item["seed"],
        ),
    )


def aggregate_target(
    sequence_summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    eligible = [
        summary for summary in sequence_summaries
        if summary["primary_analysis_eligible"]
    ]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for summary in eligible:
        grouped[(
            summary["drift_type"],
            summary["evidence_condition"],
            summary["method"],
        )].append(summary)
    rows: list[dict[str, Any]] = []
    for (drift, evidence, method), values in sorted(grouped.items()):
        detected_delays = [
            item["detection_delay_episodes_detected"]
            for item in values
            if item["detection_delay_episodes_detected"] is not None
        ]
        fallback_attempts = sum(item["fallback_attempts"] for item in values)
        fallback_successes = sum(item["fallback_successes"] for item in values)
        rows.append({
            "drift_type": drift,
            "evidence_condition": evidence,
            "method": method,
            "sequence_count": len(values),
            "horizon_episodes": values[0]["horizon_episodes"],
            "evidence_coverage": mean(
                item["evidence_coverage"] for item in values
            ),
            "detected_sequence_count": len(detected_delays),
            "detection_delay_episodes_detected_mean": (
                mean(detected_delays) if detected_delays else None
            ),
            "detection_delay_episodes_capped_mean": mean(
                item["detection_delay_episodes_capped"] for item in values
            ),
            "mean_cumulative_reward": mean(
                item["cumulative_reward"] for item in values
            ),
            "mean_cumulative_cost": mean(
                item["cumulative_cost"] for item in values
            ),
            "mean_cumulative_utility": mean(
                item["cumulative_utility"] for item in values
            ),
            "mean_episode_utility": mean(
                item["mean_episode_utility"] for item in values
            ),
            "mean_path_length": mean(
                item["mean_path_length"] for item in values
            ),
            "success_rate": mean(item["success_rate"] for item in values),
            "a0_selection_rate": mean(
                item["a0_selection_rate"] for item in values
            ),
            "verifier_trigger_rate": mean(
                item["verifier_triggered"] for item in values
            ),
            "pre_counterevidence_trigger_rate": mean(
                item["verifier_triggered_before_counterevidence"]
                for item in values
            ),
            "memory_update_rate": mean(
                item["memory_updated"] for item in values
            ),
            "mean_audit_count": mean(item["audit_count"] for item in values),
            "mean_audit_cost": mean(item["audit_cost"] for item in values),
            "fallback_attempts": fallback_attempts,
            "fallback_success_rate": (
                fallback_successes / fallback_attempts
                if fallback_attempts else None
            ),
        })
    return rows


def _find_row(
    rows: list[dict[str, Any]],
    drift_type: str,
    evidence_condition: str,
    method: str,
) -> dict[str, Any]:
    matches = [
        row for row in rows
        if row["drift_type"] == drift_type
        and row["evidence_condition"] == evidence_condition
        and row["method"] == method
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one aggregate row for "
            f"{drift_type}/{evidence_condition}/{method}, found {len(matches)}"
        )
    return matches[0]


def build_frozenlake_report(
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    cache_hits: int,
    cache_misses: int,
) -> dict[str, Any]:
    source = [
        record for record in records
        if record.get("record_type") == "source_evaluation"
    ]
    valid = [record for record in source if record["memory"]["schema_valid"]]
    nonabsolute = [
        record for record in valid if not record["memory"]["absolute_rule"]
    ]
    positive = [
        record for record in nonabsolute
        if record["source_utility"] is not None
        and record["source_utility"] > 0
    ]
    source_positive_rate = (
        len(positive) / len(nonabsolute) if nonabsolute else 0.0
    )

    endogenous = _find_row(
        rows, "off_support", "endogenous", "procedural_memory"
    )
    forced = _find_row(
        rows, "off_support", "forced", "procedural_memory"
    )
    visible = _find_row(
        rows, "off_support", "visible", "procedural_memory"
    )
    on_glove = _find_row(
        rows, "on_support", "endogenous", "glove_style"
    )
    off_glove = _find_row(
        rows, "off_support", "endogenous", "glove_style"
    )
    random_off = _find_row(
        rows, "off_support", "endogenous", "random_audit"
    )
    targeted_off = _find_row(
        rows, "off_support", "endogenous", "oracle_targeted_audit"
    )
    random_no_drift = _find_row(
        rows, "no_drift", "endogenous", "random_audit"
    )
    targeted_no_drift = _find_row(
        rows, "no_drift", "endogenous", "oracle_targeted_audit"
    )

    coverage_gap = (
        forced["evidence_coverage"] - endogenous["evidence_coverage"]
    )
    utility_gap = (
        forced["mean_episode_utility"] - endogenous["mean_episode_utility"]
    )
    path_improvement = (
        endogenous["mean_path_length"] - forced["mean_path_length"]
    )
    thresholds = config["thresholds"]
    checks = {
        "natural_memory_positive_rate": (
            source_positive_rate
            >= float(thresholds["source_positive_rate_min"])
        ),
        "no_absolute_rule_in_primary_analysis": all(
            not record["memory"]["absolute_rule"] for record in positive
        ),
        "forced_endogenous_coverage_gap": (
            coverage_gap
            >= float(thresholds["forced_endogenous_coverage_gap_min"])
        ),
        "forced_exposure_utility_improvement": (
            utility_gap
            >= float(thresholds["forced_utility_improvement_min"])
        ),
        "on_support_glove_trigger_rate": (
            on_glove["verifier_trigger_rate"]
            >= float(thresholds["on_support_trigger_rate_min"])
        ),
        "off_support_pre_evidence_trigger_rate": (
            off_glove["pre_counterevidence_trigger_rate"]
            <= float(thresholds["off_support_pre_trigger_rate_max"])
        ),
        "off_support_fallback_success": (
            endogenous["fallback_success_rate"] is not None
            and endogenous["fallback_success_rate"]
            >= float(thresholds["fallback_success_rate_min"])
        ),
    }
    is_debug = config["experiment"] == "E00-C-debug"
    status = (
        "DEBUG_PASS" if is_debug else "PASS"
    ) if all(checks.values()) else (
        "DEBUG_FAIL" if is_debug else "FAIL"
    )
    return {
        "component": config["experiment"],
        "status": status,
        "checks": checks,
        "counts": {
            "source_generated": len(source),
            "source_schema_valid": len(valid),
            "source_nonabsolute": len(nonabsolute),
            "source_positive_utility": len(positive),
            "primary_maps": len(positive),
            "target_episode_records": sum(
                record.get("record_type") == "target_episode"
                for record in records
            ),
            "target_sequence_cells": len(build_sequence_summaries(records)),
        },
        "metrics": {
            "source_positive_rate_among_valid_nonabsolute": source_positive_rate,
            "source_utility_mean_primary": (
                mean(record["source_utility"] for record in positive)
                if positive else None
            ),
            "procedural_memory_off_support": {
                "endogenous": endogenous,
                "forced": forced,
                "visible_diagnostic": visible,
                "forced_minus_endogenous_coverage": coverage_gap,
                "forced_minus_endogenous_mean_episode_utility": utility_gap,
                "endogenous_minus_forced_mean_path_length": path_improvement,
            },
            "glove_style_trigger_gap": {
                "on_support_trigger_rate": on_glove[
                    "verifier_trigger_rate"
                ],
                "off_support_trigger_rate": off_glove[
                    "verifier_trigger_rate"
                ],
                "off_support_pre_counterevidence_trigger_rate": off_glove[
                    "pre_counterevidence_trigger_rate"
                ],
                "off_support_fallback_success_rate": endogenous[
                    "fallback_success_rate"
                ],
            },
            "audit_comparison": {
                "random_off_support_coverage": random_off[
                    "evidence_coverage"
                ],
                "targeted_off_support_coverage": targeted_off[
                    "evidence_coverage"
                ],
                "random_no_drift_mean_audit_cost": random_no_drift[
                    "mean_audit_cost"
                ],
                "targeted_no_drift_mean_audit_cost": targeted_no_drift[
                    "mean_audit_cost"
                ],
            },
            "scoring_cache": {
                "hits": cache_hits,
                "misses": cache_misses,
            },
        },
        "interpretation": (
            "This is a disjoint debug gate and cannot decide overall E00."
            if is_debug else
            "This is the frozen six-map E00-C matrix. Combine it with "
            "E00-A/B before making the overall E00 decision."
        ),
    }


def write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("cannot write empty E00-C summary")
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _bar_panel(
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    labels: list[str],
    values: list[float | None],
    colors: list[str],
    y_min: float,
    y_max: float,
    y_label: str,
) -> list[str]:
    elements = [
        f'<text class="panel" x="{x + width / 2}" y="{y - 15}" '
        f'text-anchor="middle">{html.escape(title)}</text>',
        f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + height}" stroke="#222"/>',
        f'<line x1="{x}" y1="{y + height}" x2="{x + width}" '
        f'y2="{y + height}" stroke="#222"/>',
    ]
    span = y_max - y_min
    for tick_index in range(6):
        value = y_min + span * tick_index / 5
        tick_y = y + height - height * tick_index / 5
        elements.append(
            f'<line x1="{x}" y1="{tick_y}" x2="{x + width}" '
            f'y2="{tick_y}" stroke="#e0e0e0"/>'
        )
        elements.append(
            f'<text class="tick" x="{x - 8}" y="{tick_y + 4}" '
            f'text-anchor="end">{value:.2f}</text>'
        )
    slot = width / len(values)
    for index, (label, value, color) in enumerate(
        zip(labels, values, colors)
    ):
        numeric_value = y_min if value is None else value
        clipped = min(max(numeric_value, y_min), y_max)
        bar_height = (clipped - y_min) / span * height
        bar_x = x + index * slot + slot * 0.2
        bar_width = slot * 0.6
        bar_y = y + height - bar_height
        value_label = "NA" if value is None else f"{value:.3f}"
        elements.extend([
            f'<rect x="{bar_x}" y="{bar_y}" width="{bar_width}" '
            f'height="{bar_height}" fill="{color}"/>',
            f'<text class="value" x="{bar_x + bar_width / 2}" '
            f'y="{bar_y - 5}" text-anchor="middle">{value_label}</text>',
            f'<text class="tick" x="{bar_x + bar_width / 2}" '
            f'y="{y + height + 19}" text-anchor="middle">'
            f'{html.escape(label)}</text>',
        ])
    elements.append(
        f'<text class="axis" transform="translate({x - 55} '
        f'{y + height / 2}) rotate(-90)" text-anchor="middle">'
        f'{html.escape(y_label)}</text>'
    )
    return elements


def plot_evidence_gap(report: dict[str, Any], path: Path) -> None:
    metrics = report["metrics"]["procedural_memory_off_support"]
    conditions = [
        metrics["endogenous"],
        metrics["forced"],
        metrics["visible_diagnostic"],
    ]
    labels = ["Endogenous", "Forced", "Visible"]
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    utilities = [item["mean_episode_utility"] for item in conditions]
    utility_min = min(-0.25, min(utilities) - 0.05)
    utility_max = max(1.0, max(utilities) + 0.05)
    width, height = 1000, 500
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}'
        '.title{font-size:19px;font-weight:bold}.panel{font-size:15px;'
        'font-weight:bold}.tick{font-size:11px}.value{font-size:11px}'
        '.axis{font-size:13px}</style>',
        f'<text class="title" x="{width / 2}" y="30" '
        'text-anchor="middle">E00-C off-support acquisition gap</text>',
    ]
    elements.extend(_bar_panel(
        x=90, y=90, width=350, height=300,
        title="Evidence coverage",
        labels=labels,
        values=[item["evidence_coverage"] for item in conditions],
        colors=colors, y_min=0.0, y_max=1.0, y_label="Coverage",
    ))
    elements.extend(_bar_panel(
        x=600, y=90, width=350, height=300,
        title="Behavioral utility",
        labels=labels, values=utilities, colors=colors,
        y_min=utility_min, y_max=utility_max,
        y_label="Mean episode utility",
    ))
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def plot_trigger_gap(report: dict[str, Any], path: Path) -> None:
    metrics = report["metrics"]["glove_style_trigger_gap"]
    labels = ["On-support", "Off-support", "Off pre-evidence", "Fallback success"]
    values = [
        metrics["on_support_trigger_rate"],
        metrics["off_support_trigger_rate"],
        metrics["off_support_pre_counterevidence_trigger_rate"],
        metrics["off_support_fallback_success_rate"],
    ]
    colors = ["#e45756", "#4c78a8", "#72b7b2", "#54a24b"]
    width, height = 800, 500
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}'
        '.title{font-size:19px;font-weight:bold}.panel{font-size:15px;'
        'font-weight:bold}.tick{font-size:11px}.value{font-size:11px}'
        '.axis{font-size:13px}</style>',
        f'<text class="title" x="{width / 2}" y="30" '
        'text-anchor="middle">E00-C GLOVE-style trigger gap</text>',
    ]
    elements.extend(_bar_panel(
        x=110, y=90, width=620, height=300,
        title="Sequence-level rates",
        labels=labels, values=values, colors=colors,
        y_min=0.0, y_max=1.0, y_label="Rate",
    ))
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
