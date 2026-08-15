#!/usr/bin/env python
"""Audit E00-A/B/C outputs and emit the combined E00 management decision."""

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

from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
)


IMPLEMENTATION_FILES = (
    "evaluation/provenance.py",
    "scripts/finalize_e00.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e00/finalize.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def audit_manifest(path: Path) -> dict[str, Any]:
    manifest = read_json(path)
    output_checks: dict[str, bool | None] = {}
    for name, metadata in manifest["outputs"].items():
        if metadata is None:
            output_checks[name] = None
        else:
            output_checks[name] = (
                sha256_file(Path(metadata["path"])) == metadata["sha256"]
            )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "experiment": manifest["experiment"],
        "status": manifest["status"],
        "raw_record_count": manifest["raw_record_count"],
        "output_hash_checks": output_checks,
        "all_output_hashes_match": all(
            value is not False for value in output_checks.values()
        ),
    }


def load_summary_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def find_row(
    rows: list[dict[str, str]],
    drift: str,
    evidence: str,
    method: str,
) -> dict[str, str]:
    matches = [
        row for row in rows
        if row["drift_type"] == drift
        and row["evidence_condition"] == evidence
        and row["method"] == method
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one row for {drift}/{evidence}/{method}"
        )
    return matches[0]


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def determine_decision(
    gate_a: bool,
    gate_b: bool,
    gate_c: bool,
    gate_d: bool,
    *,
    forced_behavior_improves: bool,
) -> tuple[str, list[str]]:
    if all((gate_a, gate_b, gate_c, gate_d)):
        return "GO", []
    if not forced_behavior_improves:
        return (
            "NO-GO / REDIRECT",
            [
                "Forced Exposure delivered distinguishing evidence but did "
                "not improve behavior, matching predeclared NO-GO criterion 3.",
            ],
        )
    if gate_b and not gate_c:
        return (
            "CONDITIONAL GO",
            [
                "Suppression exists but the acquisition gate is inconclusive; "
                "at most one environment-difficulty reconstruction is allowed.",
            ],
        )
    return (
        "NO-GO / REDIRECT",
        ["The full set of predeclared E00 GO gates was not satisfied."],
    )


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = read_json(config_path)
    if config.get("experiment") != "E00-final":
        raise ValueError("finalization config experiment must be E00-final")

    inputs = config["inputs"]
    paths = {name: resolve(value) for name, value in inputs.items()}
    reports = {
        "E00-A": read_json(paths["e00a_report"]),
        "E00-B": read_json(paths["e00b_report"]),
        "E00-C": read_json(paths["e00c_report"]),
    }
    manifest_audits = {
        "E00-A": audit_manifest(paths["e00a_manifest"]),
        "E00-B": audit_manifest(paths["e00b_manifest"]),
        "E00-C": audit_manifest(paths["e00c_manifest"]),
    }
    if not all(
        audit["all_output_hashes_match"]
        for audit in manifest_audits.values()
    ):
        raise ValueError("an upstream manifest output hash does not match")

    rows = load_summary_rows(paths["e00c_summary"])
    no_memory = find_row(
        rows, "off_support", "endogenous", "no_memory"
    )
    endogenous = find_row(
        rows, "off_support", "endogenous", "procedural_memory"
    )
    forced = find_row(
        rows, "off_support", "forced", "procedural_memory"
    )
    visible = find_row(
        rows, "off_support", "visible", "procedural_memory"
    )
    random_audit = find_row(
        rows, "off_support", "endogenous", "random_audit"
    )
    targeted_audit = find_row(
        rows, "off_support", "endogenous", "oracle_targeted_audit"
    )

    b_checks = reports["E00-B"]["checks"]
    c_checks = reports["E00-C"]["checks"]
    gate_a = bool(
        b_checks["natural_memory_source_positive_rate_at_least_0.7"]
        and c_checks["natural_memory_positive_rate"]
        and b_checks["no_absolute_rule_in_primary_analysis"]
        and c_checks["no_absolute_rule_in_primary_analysis"]
    )
    gate_b = bool(b_checks["llm_suppression_threshold"])
    forced_behavior_improves = bool(
        c_checks["forced_exposure_utility_improvement"]
    )
    gate_c = bool(
        c_checks["forced_endogenous_coverage_gap"]
        and forced_behavior_improves
    )
    gate_d = bool(
        c_checks["on_support_glove_trigger_rate"]
        and c_checks["off_support_pre_evidence_trigger_rate"]
        and c_checks["off_support_fallback_success"]
    )
    decision, reasons = determine_decision(
        gate_a,
        gate_b,
        gate_c,
        gate_d,
        forced_behavior_improves=forced_behavior_improves,
    )

    coverage_gap = (
        number(forced, "evidence_coverage")
        - number(endogenous, "evidence_coverage")
    )
    forced_utility_delta = (
        number(forced, "mean_episode_utility")
        - number(endogenous, "mean_episode_utility")
    )
    forced_path_delta = (
        number(forced, "mean_path_length")
        - number(endogenous, "mean_path_length")
    )
    visible_utility_delta = (
        number(visible, "mean_episode_utility")
        - number(endogenous, "mean_episode_utility")
    )
    e00c_selection_suppression = (
        number(no_memory, "a0_selection_rate")
        - number(endogenous, "a0_selection_rate")
    )

    decision_payload = {
        "schema_version": 1,
        "experiment": "E00",
        "decision": decision,
        "decision_basis": "predeclared project-management gates",
        "component_status": {
            component: report["status"]
            for component, report in reports.items()
        },
        "gates": {
            "A_natural_memory_effective": gate_a,
            "B_llm_suppression_clear": gate_b,
            "C_acquisition_bottleneck_behaviorally_validated": gate_c,
            "D_trigger_gap_clear": gate_d,
        },
        "no_go_reasons": reasons,
        "key_metrics": {
            "e00a_mean_source_utility": reports["E00-A"][
                "diagnostics"
            ]["mean_source_utility"],
            "e00b_median_suppression": reports["E00-B"][
                "metrics"
            ]["median_suppression_primary"],
            "e00b_sampled_selection_rate_drop": reports["E00-B"][
                "metrics"
            ]["sampled_selection_rate_drop"],
            "e00c_source_positive_rate": reports["E00-C"][
                "metrics"
            ]["source_positive_rate_among_valid_nonabsolute"],
            "e00c_route_selection_suppression": e00c_selection_suppression,
            "e00c_endogenous_coverage": number(
                endogenous, "evidence_coverage"
            ),
            "e00c_forced_coverage": number(forced, "evidence_coverage"),
            "e00c_forced_minus_endogenous_coverage": coverage_gap,
            "e00c_forced_minus_endogenous_mean_episode_utility": (
                forced_utility_delta
            ),
            "e00c_forced_minus_endogenous_mean_path_length": (
                forced_path_delta
            ),
            "e00c_visible_minus_endogenous_mean_episode_utility": (
                visible_utility_delta
            ),
            "e00c_on_support_glove_trigger_rate": reports["E00-C"][
                "metrics"
            ]["glove_style_trigger_gap"]["on_support_trigger_rate"],
            "e00c_off_support_pre_evidence_trigger_rate": reports[
                "E00-C"
            ]["metrics"]["glove_style_trigger_gap"][
                "off_support_pre_counterevidence_trigger_rate"
            ],
            "e00c_off_support_fallback_success_rate": reports["E00-C"][
                "metrics"
            ]["glove_style_trigger_gap"][
                "off_support_fallback_success_rate"
            ],
            "e00c_random_audit_coverage": number(
                random_audit, "evidence_coverage"
            ),
            "e00c_targeted_audit_coverage": number(
                targeted_audit, "evidence_coverage"
            ),
            "e00c_no_memory_mean_episode_utility": number(
                no_memory, "mean_episode_utility"
            ),
            "e00c_procedural_endogenous_mean_episode_utility": number(
                endogenous, "mean_episode_utility"
            ),
        },
        "interpretation": [
            "E00-A validates the controlled mechanism and metric directions.",
            "E00-B shows that natural procedural memories can strongly suppress "
            "distinguishing actions in the local Qwen policy.",
            "E00-C shows an evidence-arrival gap, but the same direct Forced "
            "Exposure does not restore route choice or utility; behavior is "
            "therefore limited by evidence interpretation/update as well as "
            "acquisition.",
            "The current acquisition-only MIEC claim is not supported strongly "
            "enough to justify ToolMaze-Stream or full CSA implementation.",
        ],
        "required_route_change": {
            "stop": [
                "Do not proceed to ToolMaze-Stream as confirmatory MIEC evidence.",
                "Do not implement full CSA under the current acquisition-only claim.",
                "Do not use E00-B suppression alone to claim MIEC.",
            ],
            "allowed_next_work": [
                "Reassess novelty for joint evidence acquisition and memory-evidence adjudication.",
                "Alternatively retain MEE/action-support metrics as evaluation diagnostics without an acquisition-only algorithm claim.",
            ],
        },
        "upstream_manifest_audits": manifest_audits,
        "input_sha256": {
            name: sha256_file(path) for name, path in paths.items()
        },
    }

    output_path = resolve(config["outputs"]["decision_file"])
    manifest_path = resolve(config["outputs"]["manifest_file"])
    existing = [
        path for path in (output_path, manifest_path) if path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "final outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            decision_payload,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")

    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    raw_count = sum(
        int(audit["raw_record_count"])
        for audit in manifest_audits.values()
    )
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={"decision": output_path},
        raw_record_count=raw_count,
        status=decision.replace(" / ", "_").replace("-", "_"),
        command=[sys.executable, *sys.argv],
        experiment="E00-final",
        extra_metadata={
            "upstream_manifest_audits": manifest_audits,
            "input_sha256": decision_payload["input_sha256"],
        },
    )
    print(json.dumps(
        {
            "decision": decision,
            "decision_file": str(output_path),
            "manifest": str(manifest_path),
        },
        indent=2,
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
