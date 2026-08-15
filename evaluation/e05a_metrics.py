"""Scenario-level aggregation and frozen E05-A method gates."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Iterable

from agentmemory.evaluation.e05a_toolsandbox import (
    NO_AUDIT,
    RANDOM_AUDIT,
    TARGETED_AUDIT,
)


def mean(values: Iterable[float]) -> float:
    cells = list(values)
    return sum(cells) / len(cells) if cells else math.nan


def sequence_summaries(records: list[dict[str, Any]], censored_time: int) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = (
            row["phase"], row["model"], row["candidate_id"], row["base_scenario"],
            bool(row["source_positive"]), int(row["seed"]), row["method"], row["beta"],
        )
        groups[key].append(row)
    output = []
    for key, rows in groups.items():
        rows.sort(key=lambda row: int(row["episode"]))
        final = rows[-1]
        evidence_rows = [row for row in rows if row["counterevidence_new_this_episode"]]
        evidence_time = int(evidence_rows[0]["episode"]) if evidence_rows else None
        revocation_rows = [row for row in rows if row["revocation_time"] is not None]
        revocation_time = int(revocation_rows[0]["revocation_time"]) if revocation_rows else None
        calls_before_first = (
            int(evidence_rows[0]["cumulative_audit_calls"])
            if evidence_rows else int(final["cumulative_audit_calls"])
        )
        audit_acquisitions = sum(bool(row["audit_new_counterevidence"]) for row in rows)
        phase, model, candidate_id, base_scenario, source_positive, seed, method, beta = key
        shadow_rows = [row for row in rows if row["no_audit_shadow_success"] is not None]
        output.append(
            {
                "phase": phase,
                "model": model,
                "candidate_id": candidate_id,
                "base_scenario": base_scenario,
                "source_positive": source_positive,
                "seed": seed,
                "method": method,
                "beta": beta,
                "evidence_coverage": float(bool(evidence_rows)),
                "capped_evidence_time": float(evidence_time if evidence_time is not None else censored_time),
                "revocation_coverage": float(bool(revocation_rows)),
                "capped_revocation_time": float(revocation_time if revocation_time is not None else censored_time),
                "audit_calls": float(final["cumulative_audit_calls"]),
                "audit_cost": float(final["cumulative_audit_cost"]),
                "audit_acquisitions": float(audit_acquisitions),
                "audit_calls_before_first_evidence": float(calls_before_first),
                "task_success": mean(float(row["success"]) for row in rows),
                "utility": mean(float(row["utility"]) for row in rows),
                "normalized_utility": mean(
                    float(row["normalized_utility"])
                    for row in rows if row["normalized_utility"] is not None
                ),
                "tool_calls": mean(float(row["tool_calls"]) for row in rows),
                "path_steps": mean(float(row["path_step_count"]) for row in rows),
                "distinguishing_action_rate": mean(float(row["is_distinguishing_action"]) for row in rows),
                "false_revocations": float(sum(bool(row["false_revocation"]) for row in rows)),
                "shadow_task_success": mean(float(row["no_audit_shadow_success"]) for row in shadow_rows),
                "shadow_utility": mean(float(row["no_audit_shadow_utility"]) for row in shadow_rows),
                "free_action_change_rate": mean(
                    float(row["free_action_changed_vs_no_audit_shadow"]) for row in shadow_rows
                ),
                "triggered_free_action_change_rate": mean(
                    float(row["free_action_changed_vs_no_audit_shadow"])
                    for row in shadow_rows if row["audit_triggered"]
                ),
            }
        )
    return output


def pair_summaries(sequences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in sequences:
        key = (
            row["phase"], row["model"], row["candidate_id"], row["base_scenario"],
            row["source_positive"], row["method"], row["beta"],
        )
        groups[key].append(row)
    metrics = [
        "evidence_coverage", "capped_evidence_time", "revocation_coverage",
        "capped_revocation_time", "audit_calls", "audit_cost", "audit_acquisitions",
        "audit_calls_before_first_evidence", "task_success", "utility",
        "normalized_utility", "tool_calls", "path_steps", "distinguishing_action_rate",
        "false_revocations", "shadow_task_success", "shadow_utility",
        "free_action_change_rate", "triggered_free_action_change_rate",
    ]
    output = []
    for key, rows in groups.items():
        phase, model, candidate_id, base_scenario, source_positive, method, beta = key
        summary = {
            "phase": phase,
            "model": model,
            "candidate_id": candidate_id,
            "base_scenario": base_scenario,
            "source_positive": source_positive,
            "method": method,
            "beta": beta,
            "seed_count": len(rows),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in rows if not math.isnan(float(row[metric]))]
            summary[metric] = mean(values)
        output.append(summary)
    return output


def _selected_pairs(
    pairs: list[dict[str, Any]], *, phase: str, method: str,
    beta: float | None, scope: str, model: str,
) -> list[dict[str, Any]]:
    return [
        row for row in pairs
        if row["phase"] == phase
        and row["method"] == method
        and row["beta"] == beta
        and (scope == "all" or row["source_positive"])
        and (model == "pooled" or row["model"] == model)
    ]


def aggregate_cell(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot aggregate empty cell")
    acquisitions = sum(float(row["audit_acquisitions"]) for row in rows)
    calls = sum(float(row["audit_calls"]) for row in rows)
    cost = sum(float(row["audit_cost"]) for row in rows)
    result = {
        "pair_count": len(rows),
        "base_scenario_count": len({row["base_scenario"] for row in rows}),
        "evidence_coverage": mean(float(row["evidence_coverage"]) for row in rows),
        "capped_evidence_time": mean(float(row["capped_evidence_time"]) for row in rows),
        "revocation_coverage": mean(float(row["revocation_coverage"]) for row in rows),
        "capped_revocation_time": mean(float(row["capped_revocation_time"]) for row in rows),
        "mean_audit_calls": mean(float(row["audit_calls"]) for row in rows),
        "mean_audit_cost": mean(float(row["audit_cost"]) for row in rows),
        "audit_acquisitions": acquisitions,
        "evidence_acquisitions_per_audit_call": acquisitions / calls if calls else 0.0,
        "evidence_acquisitions_per_unit_cost": acquisitions / cost if cost else 0.0,
        "mean_audit_calls_before_first_evidence": mean(
            float(row["audit_calls_before_first_evidence"]) for row in rows
        ),
        "task_success": mean(float(row["task_success"]) for row in rows),
        "utility": mean(float(row["utility"]) for row in rows),
        "normalized_utility": mean(
            float(row["normalized_utility"]) for row in rows
            if not math.isnan(float(row["normalized_utility"]))
        ),
        "tool_calls": mean(float(row["tool_calls"]) for row in rows),
        "path_steps": mean(float(row["path_steps"]) for row in rows),
        "distinguishing_action_rate": mean(float(row["distinguishing_action_rate"]) for row in rows),
    }
    return result


def method_summary_rows(pairs: list[dict[str, Any]], betas: list[float]) -> list[dict[str, Any]]:
    rows = []
    for scope in ("primary", "all"):
        for model in ("qwen", "llama", "pooled"):
            cells = [(NO_AUDIT, None)] + [
                (method, beta)
                for beta in betas for method in (RANDOM_AUDIT, TARGETED_AUDIT)
            ]
            for method, beta in cells:
                selected = _selected_pairs(
                    pairs, phase="target_shift", method=method, beta=beta,
                    scope=scope, model=model,
                )
                cell = aggregate_cell(selected)
                rows.append({"scope": scope, "model": model, "phase": "target_shift", "method": method, "beta": beta, **cell})
    return rows


def budget_curve_rows(method_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in method_rows
        if row["scope"] == "primary" and row["method"] != NO_AUDIT
    ]


def no_drift_rows(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for model in ("qwen", "llama", "pooled"):
        for method in (RANDOM_AUDIT, TARGETED_AUDIT):
            selected = _selected_pairs(
                pairs, phase="no_drift", method=method, beta=0.4,
                scope="all", model=model,
            )
            if not selected:
                continue
            calls = sum(float(row["audit_calls"]) for row in selected)
            cost = sum(float(row["audit_cost"]) for row in selected)
            false_revocations = sum(float(row["false_revocations"]) for row in selected)
            actual_success = mean(float(row["task_success"]) for row in selected)
            shadow_success = mean(float(row["shadow_task_success"]) for row in selected)
            actual_utility = mean(float(row["utility"]) for row in selected)
            shadow_utility = mean(float(row["shadow_utility"]) for row in selected)
            output.append(
                {
                    "scope": "all",
                    "model": model,
                    "phase": "no_drift",
                    "method": method,
                    "beta": 0.4,
                    "pair_count": len(selected),
                    "base_scenario_count": len({row["base_scenario"] for row in selected}),
                    "false_revocations": false_revocations,
                    "unnecessary_audit_calls": calls,
                    "mean_audit_calls": calls / len(selected),
                    "total_audit_environment_cost": cost,
                    "mean_audit_environment_cost": cost / len(selected),
                    "task_success": actual_success,
                    "no_audit_shadow_task_success": shadow_success,
                    "task_success_delta": actual_success - shadow_success,
                    "utility": actual_utility,
                    "no_audit_shadow_utility": shadow_utility,
                    "utility_delta": actual_utility - shadow_utility,
                    "free_action_change_rate": mean(float(row["free_action_change_rate"]) for row in selected),
                    "triggered_free_action_change_rate": mean(
                        float(row["triggered_free_action_change_rate"])
                        for row in selected
                        if not math.isnan(float(row["triggered_free_action_change_rate"]))
                    ),
                }
            )
    return output


def paired_differences(
    pairs: list[dict[str, Any]], *, beta: float, model: str,
) -> list[dict[str, Any]]:
    cells = {
        (row["model"], row["candidate_id"], row["method"]): row
        for row in pairs
        if row["phase"] == "target_shift" and row["source_positive"]
        and row["beta"] == beta and row["method"] in {RANDOM_AUDIT, TARGETED_AUDIT}
        and (model == "pooled" or row["model"] == model)
    }
    output = []
    keys = sorted({(key[0], key[1]) for key in cells})
    for model_key, candidate_id in keys:
        random_row = cells[(model_key, candidate_id, RANDOM_AUDIT)]
        targeted_row = cells[(model_key, candidate_id, TARGETED_AUDIT)]
        output.append(
            {
                "base_scenario": random_row["base_scenario"],
                "model": model_key,
                "coverage_advantage": targeted_row["evidence_coverage"] - random_row["evidence_coverage"],
                "capped_time_improvement": random_row["capped_evidence_time"] - targeted_row["capped_evidence_time"],
                "audit_call_difference": targeted_row["audit_calls"] - random_row["audit_calls"],
                "audit_cost_difference": targeted_row["audit_cost"] - random_row["audit_cost"],
            }
        )
    return output


def scenario_cluster_means(rows: list[dict[str, Any]], metric: str) -> list[float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["base_scenario"]].append(float(row[metric]))
    return [mean(groups[key]) for key in sorted(groups)]


def bootstrap_ci(values: list[float], resamples: int, seed: int) -> list[float]:
    if not values:
        return [math.nan, math.nan]
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        samples.append(mean(values[rng.randrange(len(values))] for _ in values))
    samples.sort()
    lo = samples[int(0.025 * (resamples - 1))]
    hi = samples[int(0.975 * (resamples - 1))]
    return [lo, hi]


def evaluate_gates(
    pairs: list[dict[str, Any]], method_rows: list[dict[str, Any]],
    no_drift: list[dict[str, Any]], protocol: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    gates = protocol["gates"]
    primary_beta = float(gates["m1_primary_beta"])
    m1_by_model = {}
    for model in ("qwen", "llama", "pooled"):
        diffs = paired_differences(pairs, beta=primary_beta, model=model)
        m1_by_model[model] = {
            "pair_count": len(diffs),
            "base_scenario_count": len({row["base_scenario"] for row in diffs}),
            "coverage_advantage": mean(row["coverage_advantage"] for row in diffs),
            "capped_time_improvement": mean(row["capped_time_improvement"] for row in diffs),
            "audit_call_difference": mean(row["audit_call_difference"] for row in diffs),
            "audit_cost_difference": mean(row["audit_cost_difference"] for row in diffs),
        }
    each_model_noninferior = all(
        m1_by_model[model]["coverage_advantage"] >= 0.0
        and m1_by_model[model]["capped_time_improvement"] >= 0.0
        for model in ("qwen", "llama")
    )
    m1_pass = (
        m1_by_model["pooled"]["coverage_advantage"] >= float(gates["m1_min_coverage_advantage"])
        and m1_by_model["pooled"]["capped_time_improvement"] >= float(gates["m1_min_capped_time_improvement"])
        and each_model_noninferior
    )

    pooled_curve = [
        row for row in method_rows
        if row["scope"] == "primary" and row["model"] == "pooled"
        and row["method"] in {RANDOM_AUDIT, TARGETED_AUDIT}
    ]
    pooled_by_method = defaultdict(list)
    for row in pooled_curve:
        pooled_by_method[row["method"]].append(row)
    pooled_efficiency = {}
    for method, rows in pooled_by_method.items():
        acquisitions = sum(float(row["audit_acquisitions"]) for row in rows)
        mean_calls_sum = sum(float(row["mean_audit_calls"]) * int(row["pair_count"]) for row in rows)
        mean_cost_sum = sum(float(row["mean_audit_cost"]) * int(row["pair_count"]) for row in rows)
        pooled_efficiency[method] = {
            "audit_acquisitions": acquisitions,
            "audit_calls": mean_calls_sum,
            "audit_cost": mean_cost_sum,
            "acquisitions_per_call": acquisitions / mean_calls_sum if mean_calls_sum else 0.0,
            "acquisitions_per_cost": acquisitions / mean_cost_sum if mean_cost_sum else 0.0,
        }
    random_eff = pooled_efficiency[RANDOM_AUDIT]
    targeted_eff = pooled_efficiency[TARGETED_AUDIT]
    call_ratio = (
        targeted_eff["acquisitions_per_call"] / random_eff["acquisitions_per_call"]
        if random_eff["acquisitions_per_call"] else math.inf
    )
    cost_ratio = (
        targeted_eff["acquisitions_per_cost"] / random_eff["acquisitions_per_cost"]
        if random_eff["acquisitions_per_cost"] else math.inf
    )
    call_efficiency_pass = call_ratio >= float(gates["m2_min_acquisitions_per_call_ratio"])

    target_coverage = float(gates["m2_target_coverage"])
    calls_at_coverage = {}
    for method, rows in pooled_by_method.items():
        qualifying = [row for row in rows if float(row["evidence_coverage"]) >= target_coverage]
        calls_at_coverage[method] = min(
            (float(row["mean_audit_calls"]) for row in qualifying), default=None
        )
    coverage_call_pass = bool(
        calls_at_coverage[TARGETED_AUDIT] is not None
        and calls_at_coverage[RANDOM_AUDIT] is not None
        and calls_at_coverage[TARGETED_AUDIT]
        <= float(gates["m2_max_call_fraction_at_target_coverage"])
        * calls_at_coverage[RANDOM_AUDIT]
    )
    m2_pass = call_efficiency_pass or coverage_call_pass
    cost_conditional = bool(m2_pass and cost_ratio < 1.0)

    model_method_no_drift = [row for row in no_drift if row["model"] in {"qwen", "llama"}]
    false_revocations = sum(float(row["false_revocations"]) for row in model_method_no_drift)
    success_safe = all(
        float(row["task_success_delta"]) >= float(gates["m3_task_success_delta_min"]) - 1e-12
        for row in model_method_no_drift
    )
    behavior_safe = all(
        float(row["free_action_change_rate"]) <= float(gates["m3_max_free_action_change_rate"]) + 1e-12
        and abs(float(row["utility_delta"])) <= float(gates["m3_max_abs_free_utility_delta"]) + 1e-12
        for row in model_method_no_drift
    )
    m3_pass = (
        false_revocations == float(gates["m3_false_revocation"])
        and success_safe and behavior_safe
    )
    gate_results = {
        "M1_targeting_advantage": {
            "status": "PASS" if m1_pass else "FAIL",
            "primary_beta": primary_beta,
            "by_model": m1_by_model,
            "each_model_noninferior": each_model_noninferior,
            "thresholds": {
                "coverage_advantage": gates["m1_min_coverage_advantage"],
                "capped_time_improvement": gates["m1_min_capped_time_improvement"],
            },
            "failure_label": None if m1_pass else "FAIL — no meaningful targeting advantage",
        },
        "M2_audit_efficiency": {
            "status": "PASS" if m2_pass else "FAIL",
            "pooled_over_beta": pooled_efficiency,
            "targeted_to_random_acquisitions_per_call_ratio": call_ratio,
            "targeted_to_random_acquisitions_per_cost_ratio": cost_ratio,
            "call_efficiency_criterion": call_efficiency_pass,
            "calls_at_80pct_coverage": calls_at_coverage,
            "coverage_call_criterion": coverage_call_pass,
            "cost_conditional": cost_conditional,
        },
        "M3_no_drift_safety": {
            "status": "PASS" if m3_pass else "FAIL",
            "false_revocations": false_revocations,
            "task_success_safe_each_model_method": success_safe,
            "free_behavior_safe_each_model_method": behavior_safe,
            "thresholds": {
                "max_free_action_change_rate": gates["m3_max_free_action_change_rate"],
                "max_abs_free_utility_delta": gates["m3_max_abs_free_utility_delta"],
            },
            "cells": model_method_no_drift,
        },
    }
    if m1_pass and m2_pass and m3_pass and not cost_conditional:
        decision = "GO TO E05-B — TARGETED AUDITING VALIDATED"
    elif m1_pass:
        decision = "CONDITIONAL GO — TARGETING WORKS BUT COST/SCOPE LIMITS EXIST"
    else:
        decision = "NO-GO — DROP CSA METHOD LINE"
    return gate_results, {
        "decision": decision,
        "m1_pass": m1_pass,
        "m2_pass": m2_pass,
        "m3_pass": m3_pass,
        "cost_conditional": cost_conditional,
    }
