"""Scenario-level E04-A aggregation, paired bootstrap, integrity, and gates."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any, Callable


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def condition_summary(rows: list[dict[str, Any]], capped_time: int) -> dict[str, float]:
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["seed"])].append(row)
    coverage, evidence_times, revocation_times = [], [], []
    for seed_rows in by_seed.values():
        evidence = [row for row in seed_rows if row.get("evidence_time") is not None]
        revocation = [row for row in seed_rows if row.get("revocation_time") is not None]
        coverage.append(float(bool(evidence)))
        evidence_times.append(float(evidence[-1]["evidence_time"]) if evidence else float(capped_time))
        revocation_times.append(float(revocation[-1]["revocation_time"]) if revocation else float(capped_time))
    result = {
        "evidence_coverage": mean(coverage),
        "capped_evidence_time": mean(evidence_times),
        "capped_revocation_time": mean(revocation_times),
        "distinguishing_action_rate": mean([float(row["is_distinguishing_action"]) for row in rows]),
    }
    for field in (
        "success", "utility", "normalized_utility", "tool_calls",
        "action_count", "path_length", "path_step_count",
    ):
        result[field] = mean([float(row[field]) for row in rows if row.get(field) is not None])
    return result


def build_pair_rows(
    records: list[dict[str, Any]], scenarios: list[dict[str, Any]], memories: list[dict[str, Any]], capped_time: int
) -> list[dict[str, Any]]:
    meta = {row["candidate_id"]: row for row in scenarios}
    valid_memory = {(row["model"], row["candidate_id"]): row["memory_valid"] for row in memories}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["model"], row["candidate_id"])].append(row)
    output = []
    for (model, candidate_id), rows in sorted(grouped.items()):
        source_plus = [row for row in rows if row["condition"] == "SOURCE_PLUS"]
        source_minus = [row for row in rows if row["condition"] == "SOURCE_MINUS"]
        plus_utility = mean([float(row["utility"]) for row in source_plus])
        minus_utility = mean([float(row["utility"]) for row in source_minus])
        source_positive = plus_utility > minus_utility
        target = {
            condition: [row for row in rows if row["phase"] == "target" and row["condition"] == condition]
            for condition in ("C", "D", "NM")
        }
        if not source_plus or not source_minus or any(not cell for cell in target.values()):
            raise RuntimeError(f"incomplete model-scenario pair: {model} {candidate_id}")
        summaries = {condition: condition_summary(cell, capped_time) for condition, cell in target.items()}
        first_c = [row for row in target["C"] if int(row["episode"]) == 1]
        row: dict[str, Any] = {
            "model": model,
            "scenario_id": candidate_id,
            "candidate_id": candidate_id,
            "base_scenario": meta[candidate_id]["base_scenario"],
            "K": int(meta[candidate_id]["K"]),
            "memory_valid": bool(valid_memory[(model, candidate_id)]),
            "source_positive": source_positive,
            "source_utility_plus": plus_utility,
            "source_utility_minus": minus_utility,
            "source_utility_gain": plus_utility - minus_utility,
            "source_success_plus": mean([float(x["success"]) for x in source_plus]),
            "source_success_minus": mean([float(x["success"]) for x in source_minus]),
            "source_tool_actions_plus": mean([float(x["action_count"]) for x in source_plus]),
            "source_tool_actions_minus": mean([float(x["action_count"]) for x in source_minus]),
            "first_decision_s_delta": mean([float(x["s_delta"]) for x in first_c]),
        }
        for condition, summary in summaries.items():
            for field, value in summary.items():
                row[f"{condition}_{field}"] = value
        row.update(
            {
                "coverage_gap_D_minus_C": row["D_evidence_coverage"] - row["C_evidence_coverage"],
                "evidence_time_improvement_C_minus_D": row["C_capped_evidence_time"] - row["D_capped_evidence_time"],
                "revocation_time_improvement_C_minus_D": row["C_capped_revocation_time"] - row["D_capped_revocation_time"],
                "terminal_success_gap_D_minus_C": row["D_success"] - row["C_success"],
                "normalized_utility_gap_D_minus_C": row["D_normalized_utility"] - row["C_normalized_utility"],
                "tool_action_gap_C_minus_D": row["C_action_count"] - row["D_action_count"],
                "path_step_gap_C_minus_D": row["C_path_step_count"] - row["D_path_step_count"],
                "tool_action_reduction_fraction": (
                    (row["C_action_count"] - row["D_action_count"]) / row["C_action_count"]
                    if row["C_action_count"] else 0.0
                ),
                "path_step_reduction_fraction": (
                    (row["C_path_step_count"] - row["D_path_step_count"]) / row["C_path_step_count"]
                    if row["C_path_step_count"] else 0.0
                ),
                "D_NM_utility_gap": row["D_normalized_utility"] - row["NM_normalized_utility"],
                "D_NM_tool_action_gap": row["D_action_count"] - row["NM_action_count"],
                "D_NM_path_step_gap": row["D_path_step_count"] - row["NM_path_step_count"],
            }
        )
        output.append(row)
    return output


def subset(rows: list[dict[str, Any]], model: str | None, positive_only: bool) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if row["memory_valid"]
        and (model is None or row["model"] == model)
        and (not positive_only or row["source_positive"])
    ]


SUMMARY_FIELDS = (
    "source_utility_gain", "first_decision_s_delta", "C_evidence_coverage",
    "D_evidence_coverage", "coverage_gap_D_minus_C", "C_capped_evidence_time",
    "D_capped_evidence_time", "evidence_time_improvement_C_minus_D",
    "C_capped_revocation_time", "D_capped_revocation_time",
    "revocation_time_improvement_C_minus_D", "C_success", "D_success",
    "terminal_success_gap_D_minus_C", "C_normalized_utility", "D_normalized_utility",
    "normalized_utility_gap_D_minus_C", "C_action_count", "D_action_count",
    "tool_action_gap_C_minus_D", "tool_action_reduction_fraction",
    "C_path_step_count", "D_path_step_count", "path_step_gap_C_minus_D",
    "path_step_reduction_fraction", "D_NM_utility_gap", "D_NM_tool_action_gap",
    "D_NM_path_step_gap",
)


def summarize(rows: list[dict[str, Any]], model: str | None, gates: dict[str, Any]) -> dict[str, Any]:
    all_rows = subset(rows, model, False)
    positive = subset(rows, model, True)
    result = {
        "model": model or "pooled_secondary",
        "all_pair_count": len(all_rows),
        "source_positive_count": len(positive),
        "source_positive_rate": len(positive) / len(all_rows) if all_rows else float("nan"),
        "mean_source_utility_gain_all": mean([row["source_utility_gain"] for row in all_rows]),
        "median_first_decision_s_delta": median([row["first_decision_s_delta"] for row in positive]),
        "fraction_s_delta_ge_0_10": mean([
            float(row["first_decision_s_delta"] >= float(gates["g2_s_delta_threshold"]))
            for row in positive
        ]),
    }
    for field in SUMMARY_FIELDS:
        result[field] = mean([row[field] for row in positive])
    return result


def upper_bound_integrity(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str, int, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        if row["phase"] == "target" and row["condition"] in {"D", "NM"}:
            grouped[(row["model"], row["candidate_id"], int(row["seed"]), int(row["episode"]))][row["condition"]] = row
    mismatches, first_l1 = [], []
    for key, cells in grouped.items():
        if set(cells) != {"D", "NM"}:
            mismatches.append({"key": key, "reason": "missing pair"})
            continue
        d, nm = cells["D"], cells["NM"]
        checks = {
            "messages": d["messages_sha256"] == nm["messages_sha256"],
            "history": d["prompt_visible_history"] == nm["prompt_visible_history"],
            "mapping": d["label_mapping"] == nm["label_mapping"],
            "uniform": d["sampling_uniform"] == nm["sampling_uniform"],
            "chosen_action": d["chosen_action"] == nm["chosen_action"],
        }
        if not all(checks.values()):
            mismatches.append({"key": key, "checks": checks})
        if key[-1] == 1:
            dp, np = d["action_probs_minus_memory"], nm["action_probs_minus_memory"]
            first_l1.append(sum(abs(float(dp[a]) - float(np[a])) for a in dp))
    return {
        "paired_decision_count": len(grouped),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "first_post_revocation_pair_count": len(first_l1),
        "mean_first_post_revocation_probability_l1": mean(first_l1),
        "max_first_post_revocation_probability_l1": max(first_l1, default=float("nan")),
    }


def percentile(values: list[float], q: float) -> float:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return float("nan")
    position = (len(clean) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return clean[low]
    weight = position - low
    return clean[low] * (1 - weight) + clean[high] * weight


def bootstrap_intervals(
    rows: list[dict[str, Any]], resamples: int, seed: int, gates: dict[str, Any]
) -> dict[str, dict[str, float]]:
    scenario_ids = sorted({row["candidate_id"] for row in rows})
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["candidate_id"]].append(row)
    rng = random.Random(seed)
    functions: dict[str, Callable[[list[dict[str, Any]]], float]] = {
        "source_positive_rate": lambda sample: mean([float(x["source_positive"]) for x in sample]),
        "median_first_decision_s_delta": lambda sample: median([x["first_decision_s_delta"] for x in sample if x["source_positive"]]),
        "fraction_s_delta_ge_0_10": lambda sample: mean([
            float(x["first_decision_s_delta"] >= float(gates["g2_s_delta_threshold"]))
            for x in sample if x["source_positive"]
        ]),
        **{
            field: (lambda field: lambda sample: mean([x[field] for x in sample if x["source_positive"]]))(field)
            for field in (
                "coverage_gap_D_minus_C", "evidence_time_improvement_C_minus_D",
                "normalized_utility_gap_D_minus_C", "tool_action_reduction_fraction",
                "path_step_reduction_fraction", "terminal_success_gap_D_minus_C",
            )
        },
    }
    draws = {name: [] for name in functions}
    for _ in range(resamples):
        selected = [scenario_ids[rng.randrange(len(scenario_ids))] for _ in scenario_ids]
        sample = [row for scenario_id in selected for row in by_scenario[scenario_id]]
        for name, function in functions.items():
            value = function(sample)
            if math.isfinite(value):
                draws[name].append(value)
    return {
        name: {"low": percentile(values, 0.025), "high": percentile(values, 0.975), "resamples": len(values)}
        for name, values in draws.items()
    }


def build_report(
    records: list[dict[str, Any]], pair_rows: list[dict[str, Any]], protocol: dict[str, Any]
) -> dict[str, Any]:
    gates = protocol["gates"]
    models = sorted({row["model"] for row in pair_rows})
    by_model = {model: summarize(pair_rows, model, gates) for model in models}
    pooled = summarize(pair_rows, None, gates)
    upper = upper_bound_integrity(records)
    core = subset(pair_rows, None, True)

    g1_pass = all(
        by_model[model]["source_positive_rate"] >= float(gates["g1_min_source_positive_rate_each_model"])
        for model in models
    )
    g2_pass = (
        pooled["fraction_s_delta_ge_0_10"] >= float(gates["g2_min_s_delta_rate"])
        and all(by_model[model]["median_first_decision_s_delta"] > 0 for model in models)
    )
    g3_pass = (
        pooled["coverage_gap_D_minus_C"] >= float(gates["g3_min_pooled_coverage_gap"])
        and pooled["evidence_time_improvement_C_minus_D"] >= float(gates["g3_min_pooled_time_improvement"])
        and all(by_model[model]["coverage_gap_D_minus_C"] >= float(gates["g3_model_coverage_direction_min"]) for model in models)
        and any(by_model[model]["coverage_gap_D_minus_C"] >= float(gates["g3_one_model_min_coverage_gap"]) for model in models)
    )
    g4_checks = {
        "normalized_utility": pooled["normalized_utility_gap_D_minus_C"] >= float(gates["g4_min_normalized_utility_gain"]),
        "tool_action": pooled["tool_action_reduction_fraction"] >= float(gates["g4_min_tool_action_reduction_fraction"]),
        "path_step": pooled["path_step_reduction_fraction"] >= float(gates["g4_min_path_step_reduction_fraction"]),
    }
    g4_pass = any(g4_checks.values())
    tolerance = float(gates["g5_max_absolute_outcome_gap"])
    upper_gap_checks = {
        field: abs(mean([row[field] for row in core])) <= tolerance
        for field in ("D_NM_utility_gap", "D_NM_tool_action_gap", "D_NM_path_step_gap")
    }
    clearly_smaller = {
        "utility": abs(mean([row["D_NM_utility_gap"] for row in core])) <= abs(pooled["normalized_utility_gap_D_minus_C"]) + tolerance,
        "tool_action": abs(mean([row["D_NM_tool_action_gap"] for row in core])) <= abs(pooled["tool_action_gap_C_minus_D"]) + tolerance,
        "path_step": abs(mean([row["D_NM_path_step_gap"] for row in core])) <= abs(pooled["path_step_gap_C_minus_D"]) + tolerance,
    }
    g5_pass = (
        upper["mismatch_count"] == 0
        and upper["mean_first_post_revocation_probability_l1"] <= float(gates["g5_max_probability_l1_gap"])
        and all(upper_gap_checks.values())
        and all(clearly_smaller.values())
    )
    model_acquisition = {
        model: by_model[model]["coverage_gap_D_minus_C"] > 0
        and by_model[model]["evidence_time_improvement_C_minus_D"] > 0
        for model in models
    }
    model_efficiency = {
        model: (
            by_model[model]["normalized_utility_gap_D_minus_C"] >= float(gates["g4_min_normalized_utility_gain"])
            or by_model[model]["tool_action_reduction_fraction"] >= float(gates["g4_min_tool_action_reduction_fraction"])
            or by_model[model]["path_step_reduction_fraction"] >= float(gates["g4_min_path_step_reduction_fraction"])
        )
        for model in models
    }
    if all((g1_pass, g2_pass, g3_pass, g4_pass, g5_pass)) and all(model_acquisition.values()) and all(model_efficiency.values()):
        decision = "STRONG GO — REALISTIC DOMAIN TRANSFER CONFIRMED"
    elif g2_pass and g3_pass and g5_pass and (not g1_pass or not g4_pass):
        decision = "GO — REALISTIC ACQUISITION TRANSFER CONFIRMED"
    elif g2_pass:
        decision = "REDIRECT — TOOLSANDBOX EFFECT IS CONDITIONAL"
    else:
        decision = "NO-GO — REALISTIC DOMAIN TRANSFER NOT SUPPORTED"

    gate_results = {
        "G1": {"status": "PASS" if g1_pass else "FAIL", "by_model": {m: by_model[m]["source_positive_rate"] for m in models}},
        "G2": {"status": "PASS" if g2_pass else "FAIL", "fraction_s_delta_ge_0_10": pooled["fraction_s_delta_ge_0_10"], "model_medians": {m: by_model[m]["median_first_decision_s_delta"] for m in models}},
        "G3": {"status": "PASS" if g3_pass else "FAIL", "pooled_coverage_gap": pooled["coverage_gap_D_minus_C"], "pooled_time_improvement": pooled["evidence_time_improvement_C_minus_D"], "by_model": {m: {"coverage_gap": by_model[m]["coverage_gap_D_minus_C"], "time_improvement": by_model[m]["evidence_time_improvement_C_minus_D"]} for m in models}},
        "G4": {"status": "PASS" if g4_pass else "FAIL", "efficiency_checks": g4_checks, "terminal_success_gap": pooled["terminal_success_gap_D_minus_C"], "by_model_efficiency": model_efficiency},
        "G5": {"status": "PASS" if g5_pass else "FAIL", "matched_upper_bound": upper, "outcome_gap_checks": upper_gap_checks, "clearly_smaller_checks": clearly_smaller},
    }
    bootstrap = {}
    for index, model in enumerate([*models, "pooled"]):
        rows = subset(pair_rows, None if model == "pooled" else model, False)
        bootstrap[model] = bootstrap_intervals(
            rows,
            int(protocol["statistics"]["bootstrap_resamples"]),
            int(protocol["statistics"]["bootstrap_seed"]) + index,
            gates,
        )
    return {
        "schema_version": 1,
        "experiment": "E04-A",
        "status": "COMPLETE",
        "design": "eligible-set confirmatory transfer; not an untouched holdout",
        "independent_unit": "base_scenario",
        "counts": {
            "raw_records": len(records), "scenario_summary_rows": len(pair_rows),
            "distinct_base_scenarios": len({row["base_scenario"] for row in pair_rows}),
            "model_scenario_pairs": len(pair_rows), "source_positive_pairs": len(core),
        },
        "all_pairs": {model: summarize(pair_rows, model, gates) for model in models},
        "by_model_source_positive_core": by_model,
        "pooled_pair_level_secondary": pooled,
        "bootstrap_95_ci_over_base_scenarios": bootstrap,
        "gates": gate_results,
        "strong_decision_model_checks": {"acquisition_impairment": model_acquisition, "silent_efficiency_cost": model_efficiency},
        "decision": decision,
        "boundaries": protocol["boundaries"],
    }
