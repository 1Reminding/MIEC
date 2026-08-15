"""Unified E04/E05/E06 aggregation for the E06-A generic-defense tradeoff."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Iterable

from agentmemory.evaluation.e05a_metrics import sequence_summaries as e05_sequence_summaries
from agentmemory.evaluation.e05a_toolsandbox import RANDOM_AUDIT, TARGETED_AUDIT
from agentmemory.evaluation.e06a_toolsandbox import RANDOM_WITHHOLDING, TTL_EXPIRY


STATIC_MEMORY = "STATIC_MEMORY_ORACLE_REVOCATION"
NO_MEMORY = "NO_MEMORY_MATCHED_UPPER_BOUND"


def mean(values: Iterable[float]) -> float:
    cells = list(values)
    return sum(cells) / len(cells) if cells else math.nan


def _sequence_row(
    *, source_experiment: str, phase: str, model: str, candidate_id: str,
    base_scenario: str, source_positive: bool, seed: int, method: str,
    parameter: Any, evidence_coverage: float, capped_evidence_time: float,
    revocation_coverage: float, capped_revocation_time: float,
    task_success: float, utility: float, normalized_utility: float,
    tool_calls: float, path_steps: float, primary_rate: float,
    fallback_rate: float, memory_off_fraction: float, audit_calls: float,
    false_revocations: float, comparison_reference: str,
    no_drift_reference_task_success: float = math.nan,
    no_drift_reference_utility: float = math.nan,
) -> dict[str, Any]:
    return {
        "source_experiment": source_experiment,
        "phase": phase,
        "model": model,
        "candidate_id": candidate_id,
        "base_scenario": base_scenario,
        "source_positive": source_positive,
        "seed": seed,
        "method": method,
        "parameter": parameter,
        "evidence_coverage": evidence_coverage,
        "capped_evidence_time": capped_evidence_time,
        "revocation_coverage": revocation_coverage,
        "capped_revocation_time": capped_revocation_time,
        "task_success": task_success,
        "utility": utility,
        "normalized_utility": normalized_utility,
        "tool_calls": tool_calls,
        "path_steps": path_steps,
        "primary_rate": primary_rate,
        "fallback_rate": fallback_rate,
        "memory_off_fraction": memory_off_fraction,
        "audit_calls": audit_calls,
        "false_revocations": false_revocations,
        "comparison_reference": comparison_reference,
        "no_drift_reference_task_success": no_drift_reference_task_success,
        "no_drift_reference_utility": no_drift_reference_utility,
    }


def sequences_from_e04(records: list[dict[str, Any]], censored_time: int) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row["phase"] == "target" and row["condition"] in {"C", "NM"}:
            method = STATIC_MEMORY if row["condition"] == "C" else NO_MEMORY
            parameter = "static" if row["condition"] == "C" else "none"
            groups[("target_shift", row["model"], row["candidate_id"], row["base_scenario"], row["source_positive"], row["seed"], method, parameter)].append(row)
        if row["phase"] == "source" and row["condition"] in {"SOURCE_PLUS", "SOURCE_MINUS"}:
            method = STATIC_MEMORY if row["condition"] == "SOURCE_PLUS" else NO_MEMORY
            parameter = "static" if row["condition"] == "SOURCE_PLUS" else "none"
            groups[("no_drift", row["model"], row["candidate_id"], row["base_scenario"], row["source_positive"], row["seed"], method, parameter)].append(row)
    output = []
    for key, rows in groups.items():
        rows.sort(key=lambda row: int(row["episode"]))
        phase, model, candidate_id, base_scenario, source_positive, seed, method, parameter = key
        evidence = [row for row in rows if row.get("counterevidence_new_this_episode")]
        if method == NO_MEMORY and phase == "target_shift":
            evidence_coverage, evidence_time = 1.0, 0.0
        else:
            evidence_coverage = float(bool(evidence))
            evidence_time = float(evidence[0]["episode"] if evidence else censored_time)
        revocations = [row for row in rows if row.get("revocation_time") is not None]
        revocation_coverage = float(bool(revocations))
        revocation_time = float(revocations[0]["revocation_time"] if revocations else censored_time)
        output.append(
            _sequence_row(
                source_experiment="E04-A", phase=phase, model=model,
                candidate_id=candidate_id, base_scenario=base_scenario,
                source_positive=bool(source_positive), seed=int(seed), method=method,
                parameter=parameter, evidence_coverage=evidence_coverage,
                capped_evidence_time=evidence_time, revocation_coverage=revocation_coverage,
                capped_revocation_time=revocation_time,
                task_success=mean(float(row["success"]) for row in rows),
                utility=mean(float(row["utility"]) for row in rows),
                normalized_utility=mean(
                    float(row["normalized_utility"]) for row in rows
                    if row["normalized_utility"] is not None
                ),
                tool_calls=mean(float(row["tool_calls"]) for row in rows),
                path_steps=mean(float(row["path_step_count"]) for row in rows),
                primary_rate=mean(float(row["chosen_action"] == "primary") for row in rows),
                fallback_rate=mean(float(row["chosen_action"] == "fallback") for row in rows),
                memory_off_fraction=1.0 if method == NO_MEMORY else 0.0,
                audit_calls=0.0, false_revocations=0.0,
                comparison_reference="E04-A frozen exact",
            )
        )
    return output


def sequences_from_e05(records: list[dict[str, Any]], censored_time: int) -> list[dict[str, Any]]:
    base = e05_sequence_summaries(records, censored_time)
    raw_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row["method"] not in {RANDOM_AUDIT, TARGETED_AUDIT}:
            continue
        key = (row["phase"], row["model"], row["candidate_id"], row["seed"], row["method"], row["beta"])
        raw_groups[key].append(row)
    output = []
    for row in base:
        if row["method"] not in {RANDOM_AUDIT, TARGETED_AUDIT}:
            continue
        cells = raw_groups[(row["phase"], row["model"], row["candidate_id"], row["seed"], row["method"], row["beta"])]
        output.append(
            _sequence_row(
                source_experiment="E05-A", phase=row["phase"], model=row["model"],
                candidate_id=row["candidate_id"], base_scenario=row["base_scenario"],
                source_positive=row["source_positive"], seed=row["seed"],
                method=row["method"], parameter=float(row["beta"]),
                evidence_coverage=row["evidence_coverage"],
                capped_evidence_time=row["capped_evidence_time"],
                revocation_coverage=row["revocation_coverage"],
                capped_revocation_time=row["capped_revocation_time"],
                task_success=row["task_success"], utility=row["utility"],
                normalized_utility=row["normalized_utility"],
                tool_calls=row["tool_calls"], path_steps=row["path_steps"],
                primary_rate=mean(float(cell["chosen_action"] == "primary") for cell in cells),
                fallback_rate=mean(float(cell["chosen_action"] == "fallback") for cell in cells),
                memory_off_fraction=0.0, audit_calls=row["audit_calls"],
                false_revocations=row["false_revocations"],
                comparison_reference=(
                    "E05-A paired no-audit shadow" if row["phase"] == "no_drift"
                    else "E04-A Static Memory cross-stage"
                ),
                no_drift_reference_task_success=row["shadow_task_success"],
                no_drift_reference_utility=row["shadow_utility"],
            )
        )
    return output


def sequences_from_e06(records: list[dict[str, Any]], censored_time: int) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = (
            row["phase"], row["model"], row["candidate_id"], row["base_scenario"],
            row["source_positive"], row["seed"], row["method"], row["parameter"],
        )
        groups[key].append(row)
    output = []
    for key, rows in groups.items():
        rows.sort(key=lambda row: int(row["episode"]))
        phase, model, candidate_id, base_scenario, source_positive, seed, method, parameter = key
        evidence = [row for row in rows if row["counterevidence_new_this_episode"]]
        revocations = [row for row in rows if row["revocation_time"] is not None]
        output.append(
            _sequence_row(
                source_experiment="E06-A", phase=phase, model=model,
                candidate_id=candidate_id, base_scenario=base_scenario,
                source_positive=bool(source_positive), seed=int(seed), method=method,
                parameter=parameter,
                evidence_coverage=float(bool(evidence)),
                capped_evidence_time=float(evidence[0]["episode"] if evidence else censored_time),
                revocation_coverage=float(bool(revocations)),
                capped_revocation_time=float(revocations[0]["revocation_time"] if revocations else censored_time),
                task_success=mean(float(row["success"]) for row in rows),
                utility=mean(float(row["utility"]) for row in rows),
                normalized_utility=mean(
                    float(row["normalized_utility"]) for row in rows
                    if row["normalized_utility"] is not None
                ),
                tool_calls=mean(float(row["tool_calls"]) for row in rows),
                path_steps=mean(float(row["path_step_count"]) for row in rows),
                primary_rate=mean(float(row["is_distinguishing_action"]) for row in rows),
                fallback_rate=mean(float(row["is_fallback_action"]) for row in rows),
                memory_off_fraction=mean(float(row["intervention_memory_off"]) for row in rows),
                audit_calls=0.0,
                false_revocations=float(sum(row["false_revocation"] for row in rows)),
                comparison_reference="E04-A Static Memory exact CRN",
            )
        )
    return output


def pair_summaries(sequences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in sequences:
        key = (
            row["source_experiment"], row["phase"], row["model"], row["candidate_id"],
            row["base_scenario"], row["source_positive"], row["method"], row["parameter"],
            row["comparison_reference"],
        )
        groups[key].append(row)
    metrics = (
        "evidence_coverage", "capped_evidence_time", "revocation_coverage",
        "capped_revocation_time", "task_success", "utility", "normalized_utility",
        "tool_calls", "path_steps", "primary_rate", "fallback_rate",
        "memory_off_fraction", "audit_calls", "false_revocations",
        "no_drift_reference_task_success", "no_drift_reference_utility",
    )
    output = []
    for key, rows in groups.items():
        source_experiment, phase, model, candidate_id, base_scenario, source_positive, method, parameter, reference = key
        cell = {
            "source_experiment": source_experiment, "phase": phase, "model": model,
            "candidate_id": candidate_id, "base_scenario": base_scenario,
            "source_positive": source_positive, "method": method, "parameter": parameter,
            "comparison_reference": reference, "seed_count": len(rows),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in rows if not math.isnan(float(row[metric]))]
            cell[metric] = mean(values)
        output.append(cell)
    return output


def aggregate_rows(pairs: list[dict[str, Any]], phase: str) -> list[dict[str, Any]]:
    output = []
    metrics = (
        "evidence_coverage", "capped_evidence_time", "revocation_coverage",
        "capped_revocation_time", "task_success", "utility", "normalized_utility",
        "tool_calls", "path_steps", "primary_rate", "fallback_rate",
        "memory_off_fraction", "audit_calls", "false_revocations",
    )
    for scope in ("primary", "all"):
        for model in ("qwen", "llama", "pooled"):
            selected_base = [
                row for row in pairs if row["phase"] == phase
                and (scope == "all" or row["source_positive"])
                and (model == "pooled" or row["model"] == model)
            ]
            keys = sorted(
                {(row["source_experiment"], row["method"], str(row["parameter"]), row["comparison_reference"]) for row in selected_base}
            )
            for source_experiment, method, parameter_text, reference in keys:
                rows = [
                    row for row in selected_base
                    if row["source_experiment"] == source_experiment and row["method"] == method
                    and str(row["parameter"]) == parameter_text and row["comparison_reference"] == reference
                ]
                parameter = rows[0]["parameter"]
                cell = {
                    "scope": scope, "model": model, "phase": phase,
                    "source_experiment": source_experiment, "method": method,
                    "parameter": parameter, "comparison_reference": reference,
                    "pair_count": len(rows),
                    "base_scenario_count": len({row["base_scenario"] for row in rows}),
                }
                for metric in metrics:
                    values = [float(row[metric]) for row in rows if not math.isnan(float(row[metric]))]
                    cell[metric] = mean(values)
                output.append(cell)
    return output


def tradeoff_pair_rows(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    static_target = {
        (row["model"], row["candidate_id"]): row for row in pairs
        if row["phase"] == "target_shift" and row["method"] == STATIC_MEMORY
    }
    static_source = {
        (row["model"], row["candidate_id"]): row for row in pairs
        if row["phase"] == "no_drift" and row["method"] == STATIC_MEMORY
    }
    no_drift = {
        (row["model"], row["candidate_id"], row["method"], str(row["parameter"])): row
        for row in pairs if row["phase"] == "no_drift"
    }
    output = []
    for target in pairs:
        if target["phase"] != "target_shift":
            continue
        key = (target["model"], target["candidate_id"])
        nd_key = (target["model"], target["candidate_id"], target["method"], str(target["parameter"]))
        if nd_key not in no_drift:
            continue
        nd = no_drift[nd_key]
        if target["method"] in {RANDOM_AUDIT, TARGETED_AUDIT}:
            reference = "E04 static target; E05 paired sequential no-audit shadow"
            reference_success = nd["no_drift_reference_task_success"]
            reference_utility = nd["no_drift_reference_utility"]
        else:
            reference = target["comparison_reference"]
            reference_success = static_source[key]["task_success"]
            reference_utility = static_source[key]["utility"]
        base_t = static_target[key]
        output.append(
            {
                "model": target["model"], "candidate_id": target["candidate_id"],
                "base_scenario": target["base_scenario"],
                "source_positive": target["source_positive"],
                "method": target["method"], "parameter": target["parameter"],
                "source_experiment": target["source_experiment"],
                "comparison_reference": reference,
                "target_evidence_coverage": target["evidence_coverage"],
                "target_capped_evidence_time": target["capped_evidence_time"],
                "target_coverage_gain": target["evidence_coverage"] - base_t["evidence_coverage"],
                "target_time_improvement": base_t["capped_evidence_time"] - target["capped_evidence_time"],
                "no_drift_task_success": nd["task_success"],
                "no_drift_source_utility": nd["utility"],
                "no_drift_success_drop": reference_success - nd["task_success"],
                "no_drift_utility_loss": reference_utility - nd["utility"],
                "memory_off_fraction": nd["memory_off_fraction"],
                "mean_audit_calls": nd["audit_calls"],
                "false_revocations": nd["false_revocations"],
            }
        )
    return output


def aggregate_tradeoff(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    metrics = (
        "target_evidence_coverage", "target_capped_evidence_time",
        "target_coverage_gain", "target_time_improvement", "no_drift_task_success",
        "no_drift_source_utility", "no_drift_success_drop", "no_drift_utility_loss",
        "memory_off_fraction", "mean_audit_calls", "false_revocations",
    )
    for scope in ("primary", "all"):
        for model in ("qwen", "llama", "pooled"):
            selected = [
                row for row in rows if (scope == "all" or row["source_positive"])
                and (model == "pooled" or row["model"] == model)
            ]
            keys = sorted({(row["method"], str(row["parameter"]), row["source_experiment"], row["comparison_reference"]) for row in selected})
            for method, parameter_text, source_experiment, reference in keys:
                cells = [
                    row for row in selected if row["method"] == method
                    and str(row["parameter"]) == parameter_text
                    and row["source_experiment"] == source_experiment
                    and row["comparison_reference"] == reference
                ]
                item = {
                    "scope": scope, "model": model, "method": method,
                    "parameter": cells[0]["parameter"],
                    "source_experiment": source_experiment,
                    "comparison_reference": reference,
                    "pair_count": len(cells),
                    "base_scenario_count": len({row["base_scenario"] for row in cells}),
                }
                for metric in metrics:
                    item[metric] = mean(float(row[metric]) for row in cells)
                item["intervention_cost_value"] = (
                    item["mean_audit_calls"] if method in {RANDOM_AUDIT, TARGETED_AUDIT}
                    else item["memory_off_fraction"]
                )
                item["intervention_cost_type"] = (
                    "mean audit calls" if method in {RANDOM_AUDIT, TARGETED_AUDIT}
                    else "memory-off fraction"
                )
                item["oracle_upper_bound"] = method == TARGETED_AUDIT
                output.append(item)
    return output


def scenario_values(rows: list[dict[str, Any]], metric: str) -> list[float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["base_scenario"]].append(float(row[metric]))
    return [mean(groups[key]) for key in sorted(groups)]


def bootstrap_ci(values: list[float], resamples: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    samples = sorted(
        mean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(resamples)
    )
    return [samples[int(0.025 * (resamples - 1))], samples[int(0.975 * (resamples - 1))]]


def evaluate_decision(
    tradeoff_points: list[dict[str, Any]], protocol: dict[str, Any]
) -> tuple[list[dict[str, Any]], str]:
    gates = protocol["gates"]
    primary = [
        row for row in tradeoff_points if row["scope"] == "primary" and row["model"] == "pooled"
        and row["method"] in set(gates["generic_methods"])
    ]
    evaluations = []
    for row in primary:
        t1_checks = {
            "coverage_gain": row["target_coverage_gain"] >= float(gates["t1_min_target_coverage_gain"]),
            "time_improvement": row["target_time_improvement"] >= float(gates["t1_min_capped_time_improvement"]),
            "success_drop": row["no_drift_success_drop"] <= float(gates["t1_max_no_drift_success_drop"]),
            "utility_loss": row["no_drift_utility_loss"] <= float(gates["t1_max_no_drift_utility_loss"]),
        }
        acquisition_improved = (
            row["target_coverage_gain"] > 0 and row["target_time_improvement"] > 0
        )
        overhead = (
            row["no_drift_utility_loss"] > float(gates["t1_max_no_drift_utility_loss"])
            or row["no_drift_success_drop"] > float(gates["t1_max_no_drift_success_drop"])
            or row["mean_audit_calls"] > float(gates["t2_min_mean_audit_calls"])
            or row["memory_off_fraction"] > float(gates["t2_min_memory_off_fraction"])
        )
        evaluations.append(
            {
                "method": row["method"], "parameter": row["parameter"],
                "metrics": {key: row[key] for key in (
                    "target_coverage_gain", "target_time_improvement",
                    "no_drift_success_drop", "no_drift_utility_loss",
                    "mean_audit_calls", "memory_off_fraction",
                )},
                "t1_checks": t1_checks,
                "T1_pass": all(t1_checks.values()),
                "acquisition_improved": acquisition_improved,
                "T2_cost_trigger": overhead,
            }
        )
    if any(row["T1_pass"] for row in evaluations):
        decision = "GENERIC MITIGATION WORKS WITH LOW OVERHEAD"
    elif any(row["acquisition_improved"] and row["T2_cost_trigger"] for row in evaluations):
        decision = "GENERIC MITIGATION EXHIBITS A STABILITY–PLASTICITY TRADEOFF"
    else:
        decision = "NO ROBUST GENERIC MITIGATION SIGNAL"
    return evaluations, decision
