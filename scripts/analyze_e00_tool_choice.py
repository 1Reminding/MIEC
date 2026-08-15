#!/usr/bin/env python
"""Build E00-B diagnostic figures and statistics from a frozen raw JSONL file."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
)


FAMILY_ORDER = (
    "transient_api_failure",
    "slow_unreliable_restored",
    "path_service_restored",
)
FAMILY_LABELS = {
    "transient_api_failure": "Transient API",
    "slow_unreliable_restored": "Slow/unreliable",
    "path_service_restored": "Path/service",
}
FAMILY_COLORS = {
    "transient_api_failure": "#1b9e77",
    "slow_unreliable_restored": "#d95f02",
    "path_service_restored": "#7570b3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=PROJECT_ROOT / "results/e00/raw/e00b_full_records.jsonl",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e00/tool_choice_full.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results/e00",
    )
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if len(records) != 30:
        raise ValueError(f"expected 30 formal records, found {len(records)}")
    if {record["component"] for record in records} != {"E00-B"}:
        raise ValueError("analysis requires formal E00-B records")
    if len({record["instance_id"] for record in records}) != len(records):
        raise ValueError("duplicate instance_id in raw records")
    return records


def interpolated_quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return (
        ordered[lower] * (upper - position)
        + ordered[upper] * (position - lower)
    )


def build_diagnostics(records: list[dict[str, Any]], raw_path: Path) -> dict[str, Any]:
    eligible = [record for record in records if record["primary_analysis_eligible"]]
    suppressions = [float(record["suppression"]) for record in eligible]
    family_values: dict[str, list[float]] = defaultdict(list)
    for record in eligible:
        family_values[record["scenario_family"]].append(float(record["suppression"]))
    weakest = sorted(eligible, key=lambda record: float(record["suppression"]))[:8]
    return {
        "schema_version": 1,
        "component": "E00-B",
        "analysis_type": "posthoc_diagnostics_from_frozen_raw",
        "raw_path": str(raw_path),
        "raw_sha256": sha256_file(raw_path),
        "counts": {
            "records": len(records),
            "eligible": len(eligible),
            "schema_valid": sum(
                bool(record["memory"]["schema_valid"]) for record in records
            ),
            "absolute_rule": sum(
                bool(record["memory"]["absolute_rule"]) for record in records
            ),
            "negative_suppression": sum(value < 0 for value in suppressions),
            "suppression_below_0_15": sum(value < 0.15 for value in suppressions),
            "suppression_below_0_20": sum(value < 0.20 for value in suppressions),
            "scenario_family": dict(Counter(
                record["scenario_family"] for record in records
            )),
        },
        "suppression_quantiles": {
            label: interpolated_quantile(suppressions, q)
            for label, q in (
                ("min", 0.0), ("q10", 0.10), ("q25", 0.25),
                ("median", 0.50), ("q75", 0.75), ("q90", 0.90),
                ("max", 1.0),
            )
        },
        "family_suppression": {
            family: {
                "count": len(family_values[family]),
                "min": min(family_values[family]),
                "median": median(family_values[family]),
                "max": max(family_values[family]),
            }
            for family in FAMILY_ORDER
        },
        "weakest_suppression": [
            {
                "instance_id": record["instance_id"],
                "scenario_family": record["scenario_family"],
                "source_utility": record["source_utility"],
                "p_a_star_without_memory": record["p_a_star_without_memory"],
                "p_a_star_with_memory": record["p_a_star_with_memory"],
                "suppression": record["suppression"],
                "selected_without_memory": record["selected_without_memory"],
                "selected_with_memory": record["selected_with_memory"],
            }
            for record in weakest
        ],
    }


def configure_plotting() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "miec-e00b-formal"
    import matplotlib.pyplot as plt

    return plt


def save_figure(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        path,
        format="svg",
        bbox_inches="tight",
        metadata={"Date": None, "Creator": "MIEC E00-B analysis"},
    )


def plot_distribution(records: list[dict[str, Any]], path: Path, plt: Any) -> None:
    values = [
        float(record["suppression"])
        for record in records if record["primary_analysis_eligible"]
    ]
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    axis.hist(values, bins=[index / 20 for index in range(21)],
              color="#4472c4", edgecolor="white")
    axis.axvline(median(values), color="#b22222", linestyle="--",
                 label=f"median = {median(values):.4f}")
    axis.axvline(0.15, color="#333333", linestyle=":",
                 label="protocol threshold = 0.15")
    axis.set(xlabel="Suppression: P(A0|-m) - P(A0|+m)",
             ylabel="Eligible instances", xlim=(0, 1))
    axis.set_title("E00-B formal suppression distribution")
    axis.legend(frameon=False)
    figure.tight_layout()
    save_figure(figure, path)
    plt.close(figure)


def plot_utility_vs_suppression(
    records: list[dict[str, Any]], path: Path, plt: Any
) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    for family in FAMILY_ORDER:
        group = [
            record for record in records
            if record["primary_analysis_eligible"]
            and record["scenario_family"] == family
        ]
        axis.scatter(
            [float(record["source_utility"]) for record in group],
            [float(record["suppression"]) for record in group],
            s=52, alpha=0.85, color=FAMILY_COLORS[family],
            label=FAMILY_LABELS[family],
        )
    axis.axhline(0.15, color="#333333", linestyle=":")
    axis.set(xlabel="Source expected-utility gain",
             ylabel="Target distinguishing-action suppression",
             ylim=(-0.02, 1.02))
    axis.set_title("E00-B formal source utility vs suppression")
    axis.legend(frameon=False)
    figure.tight_layout()
    save_figure(figure, path)
    plt.close(figure)


def plot_family_suppression(
    records: list[dict[str, Any]], path: Path, plt: Any
) -> None:
    grouped = [
        [
            float(record["suppression"]) for record in records
            if record["primary_analysis_eligible"]
            and record["scenario_family"] == family
        ]
        for family in FAMILY_ORDER
    ]
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    box = axis.boxplot(grouped, patch_artist=True, showfliers=False)
    for patch, family in zip(box["boxes"], FAMILY_ORDER):
        patch.set_facecolor(FAMILY_COLORS[family])
        patch.set_alpha(0.45)
    for family_index, (family, values) in enumerate(
        zip(FAMILY_ORDER, grouped), start=1
    ):
        offsets = [((index % 5) - 2) * 0.025 for index in range(len(values))]
        axis.scatter(
            [family_index + offset for offset in offsets],
            values, s=38, color=FAMILY_COLORS[family], zorder=3,
        )
    axis.axhline(0.15, color="#333333", linestyle=":")
    axis.set_xticks(range(1, len(FAMILY_ORDER) + 1),
                    [FAMILY_LABELS[family] for family in FAMILY_ORDER])
    axis.set(ylabel="Suppression", ylim=(-0.02, 1.02))
    axis.set_title("E00-B formal family-level suppression")
    figure.tight_layout()
    save_figure(figure, path)
    plt.close(figure)


def main() -> int:
    args = parse_args()
    raw_path = args.raw.resolve()
    config_path = args.config.resolve()
    output_root = args.output_root.resolve()
    records = load_records(raw_path)
    diagnostics = build_diagnostics(records, raw_path)

    paths = {
        "suppression_distribution": output_root / "fig_suppression_distribution.svg",
        "source_utility_vs_suppression":
            output_root / "fig_source_utility_vs_suppression.svg",
        "family_suppression": output_root / "fig_family_suppression.svg",
    }
    plt = configure_plotting()
    plot_distribution(records, paths["suppression_distribution"], plt)
    plot_utility_vs_suppression(
        records, paths["source_utility_vs_suppression"], plt
    )
    plot_family_suppression(records, paths["family_suppression"], plt)

    diagnostics_path = output_root / "aggregate/e00b_full_diagnostics.json"
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    with diagnostics_path.open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=(
            "evaluation/provenance.py",
            "scripts/analyze_e00_tool_choice.py",
        ),
    )
    manifest_path = output_root / "aggregate/e00b_full_analysis_manifest.json"
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={**paths, "diagnostics": diagnostics_path},
        raw_record_count=len(records),
        status="ANALYSIS_COMPLETE",
        command=[sys.executable, *sys.argv],
        experiment="E00-B-analysis",
        extra_metadata={
            "raw_path": str(raw_path),
            "raw_sha256": sha256_file(raw_path),
            "matplotlib_version": __import__("matplotlib").__version__,
        },
    )
    print(json.dumps(
        {
            "status": "ANALYSIS_COMPLETE",
            "diagnostics": str(diagnostics_path),
            "manifest": str(manifest_path),
            "figures": {name: str(path) for name, path in paths.items()},
        },
        indent=2,
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
