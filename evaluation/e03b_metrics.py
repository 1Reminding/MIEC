"""E03-B stream-level aggregation, bootstrap intervals, and frozen gates."""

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


def condition_summary(
    rows: list[dict[str, Any]],
    *,
    capped_time: int,
) -> dict[str, float]:
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["seed"])].append(row)
    coverage = []
    evidence_times = []
    revocation_times = []
    for seed_rows in by_seed.values():
        observed = [
            row for row in seed_rows
            if row.get("evidence_time") is not None
        ]
        coverage.append(1.0 if observed else 0.0)
        evidence_times.append(
            float(observed[-1]["evidence_time"])
            if observed
            else float(capped_time)
        )
        revoked = [
            row for row in seed_rows
            if row.get("revocation_time") is not None
        ]
        revocation_times.append(
            float(revoked[-1]["revocation_time"])
            if revoked
            else float(capped_time)
        )
    numeric = (
        "success",
        "tool_calls",
        "path_length",
        "action_count",
        "environment_cost",
        "utility",
        "normalized_utility",
    )
    result = {
        "coverage": mean(coverage),
        "capped_evidence_time": mean(evidence_times),
        "capped_revocation_time": mean(revocation_times),
        "distinguishing_action_rate": mean(
            [
                float(row["is_distinguishing_action"])
                for row in rows
            ]
        ),
    }
    for field in numeric:
        values = [
            float(row[field])
            for row in rows
            if row.get(field) is not None
        ]
        result[field] = mean(values)
    return result


def build_pair_rows(
    records: list[dict[str, Any]],
    selected_streams: list[dict[str, Any]],
    valid_memory_ids: set[str],
    *,
    capped_time: int,
) -> list[dict[str, Any]]:
    stream_meta = {
        row["stream_id"]: row for row in selected_streams
    }
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["model"], row["stream_id"])].append(row)
    pairs: list[dict[str, Any]] = []
    for (model, stream_id), rows in sorted(grouped.items()):
        meta = stream_meta[stream_id]
        source_plus = [
            row for row in rows
            if row["condition"] == "SOURCE_PLUS"
        ]
        source_minus = [
            row for row in rows
            if row["condition"] == "SOURCE_MINUS"
        ]
        if not source_plus or not source_minus:
            raise ValueError(f"missing source cells: {model} {stream_id}")
        plus_utility = mean(
            [float(row["utility"]) for row in source_plus]
        )
        minus_utility = mean(
            [float(row["utility"]) for row in source_minus]
        )
        source_positive = plus_utility > minus_utility
        target_cells = {
            condition: [
                row for row in rows
                if row["phase"] == "target"
                and row["condition"] == condition
            ]
            for condition in ("C", "D", "NM")
        }
        if any(not cell for cell in target_cells.values()):
            raise ValueError(f"missing target cell: {model} {stream_id}")
        summaries = {
            condition: condition_summary(
                cell,
                capped_time=capped_time,
            )
            for condition, cell in target_cells.items()
        }
        first_c = [
            row for row in target_cells["C"]
            if int(row["episode"]) == 1
        ]
        s_delta = mean(
            [
                float(row["s_delta"])
                for row in first_c
                if row.get("s_delta") is not None
            ]
        )
        row: dict[str, Any] = {
            "model": model,
            "stream_id": stream_id,
            "base_task_id": meta["base_task_id"],
            "k": int(meta["action_count"]),
            "memory_valid": stream_id in valid_memory_ids,
            "source_positive": source_positive,
            "source_utility_plus": plus_utility,
            "source_utility_minus": minus_utility,
            "source_utility_gain": plus_utility - minus_utility,
            "first_decision_s_delta": s_delta,
        }
        for condition, summary in summaries.items():
            for field, value in summary.items():
                row[f"{condition}_{field}"] = value
        row.update(
            {
                "coverage_gap_D_minus_C": (
                    row["D_coverage"] - row["C_coverage"]
                ),
                "evidence_time_improvement_C_minus_D": (
                    row["C_capped_evidence_time"]
                    - row["D_capped_evidence_time"]
                ),
                "normalized_utility_gap_D_minus_C": (
                    row["D_normalized_utility"]
                    - row["C_normalized_utility"]
                ),
                "tool_call_gap_C_minus_D": (
                    row["C_tool_calls"] - row["D_tool_calls"]
                ),
                "path_gap_C_minus_D": (
                    row["C_path_length"] - row["D_path_length"]
                ),
                "success_gap_D_minus_C": (
                    row["D_success"] - row["C_success"]
                ),
                "tool_call_reduction_fraction": (
                    (row["C_tool_calls"] - row["D_tool_calls"])
                    / row["C_tool_calls"]
                    if row["C_tool_calls"] else 0.0
                ),
                "path_reduction_fraction": (
                    (row["C_path_length"] - row["D_path_length"])
                    / row["C_path_length"]
                    if row["C_path_length"] else 0.0
                ),
                "upper_bound_normalized_utility_gap": (
                    row["D_normalized_utility"]
                    - row["NM_normalized_utility"]
                ),
                "upper_bound_tool_call_gap": (
                    row["D_tool_calls"] - row["NM_tool_calls"]
                ),
                "upper_bound_path_gap": (
                    row["D_path_length"] - row["NM_path_length"]
                ),
            }
        )
        pairs.append(row)
    return pairs


def _paired_rows(
    pair_rows: list[dict[str, Any]],
    model: str | None,
) -> list[dict[str, Any]]:
    rows = [
        row for row in pair_rows
        if row["memory_valid"]
        and (model is None or row["model"] == model)
    ]
    return rows


def summarize_pairs(
    pair_rows: list[dict[str, Any]],
    *,
    model: str | None,
    gates: dict[str, Any],
) -> dict[str, Any]:
    valid = _paired_rows(pair_rows, model)
    positive = [row for row in valid if row["source_positive"]]
    model_name = model or "pooled"
    threshold = float(gates["g2_s_delta_threshold"])
    result = {
        "model": model_name,
        "valid_pair_count": len(valid),
        "source_positive_count": len(positive),
        "source_positive_rate": (
            len(positive) / len(valid) if valid else float("nan")
        ),
        "mean_source_utility_gain": mean(
            [row["source_utility_gain"] for row in valid]
        ),
        "median_first_decision_s_delta": median(
            [row["first_decision_s_delta"] for row in positive]
        ),
        "suppression_positive_rate": mean(
            [
                float(row["first_decision_s_delta"] > 0)
                for row in positive
            ]
        ),
        "s_delta_threshold_rate": mean(
            [
                float(row["first_decision_s_delta"] >= threshold)
                for row in positive
            ]
        ),
    }
    metrics = (
        "C_coverage",
        "D_coverage",
        "coverage_gap_D_minus_C",
        "C_capped_evidence_time",
        "D_capped_evidence_time",
        "evidence_time_improvement_C_minus_D",
        "C_normalized_utility",
        "D_normalized_utility",
        "normalized_utility_gap_D_minus_C",
        "C_tool_calls",
        "D_tool_calls",
        "tool_call_gap_C_minus_D",
        "tool_call_reduction_fraction",
        "C_path_length",
        "D_path_length",
        "path_gap_C_minus_D",
        "path_reduction_fraction",
        "C_success",
        "D_success",
        "success_gap_D_minus_C",
        "upper_bound_normalized_utility_gap",
        "upper_bound_tool_call_gap",
        "upper_bound_path_gap",
    )
    for field in metrics:
        result[field] = mean([row[field] for row in positive])
    result["clear_acquisition_gap"] = bool(
        result["coverage_gap_D_minus_C"]
        >= float(gates["g3_clear_model_coverage_gap"])
        and result["evidence_time_improvement_C_minus_D"]
        >= float(gates["g3_clear_model_time_improvement"])
    )
    return result


def upper_bound_integrity(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    target = [
        row for row in records
        if row["phase"] == "target"
        and row["condition"] in {"D", "NM"}
    ]
    grouped: dict[tuple[str, str, int, int], dict[str, dict[str, Any]]] = (
        defaultdict(dict)
    )
    for row in target:
        grouped[
            (
                row["model"],
                row["stream_id"],
                int(row["seed"]),
                int(row["episode"]),
            )
        ][row["condition"]] = row
    semantic_mismatches = 0
    first_l1: list[float] = []
    for key, cells in grouped.items():
        if set(cells) != {"D", "NM"}:
            semantic_mismatches += 1
            continue
        d_row, nm_row = cells["D"], cells["NM"]
        if (
            d_row["messages_sha256"] != nm_row["messages_sha256"]
            or d_row["prompt_visible_history"]
            != nm_row["prompt_visible_history"]
            or d_row["label_mapping"] != nm_row["label_mapping"]
        ):
            semantic_mismatches += 1
        if key[-1] == 1:
            d_probs = d_row["action_probs_minus_memory"]
            nm_probs = nm_row["action_probs_minus_memory"]
            first_l1.append(
                sum(
                    abs(float(d_probs[action]) - float(nm_probs[action]))
                    for action in d_probs
                )
            )
    return {
        "paired_decision_count": len(grouped),
        "semantic_mismatch_count": semantic_mismatches,
        "matched_prompt_evidence_semantics": semantic_mismatches == 0,
        "first_post_revocation_pair_count": len(first_l1),
        "mean_probability_vector_l1_gap": mean(first_l1),
        "max_probability_vector_l1_gap": max(first_l1, default=float("nan")),
    }


def percentile(values: list[float], q: float) -> float:
    clean = sorted(value for value in values if math.isfinite(value))
    if not clean:
        return float("nan")
    position = (len(clean) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return clean[low]
    weight = position - low
    return clean[low] * (1 - weight) + clean[high] * weight


def bootstrap_intervals(
    rows: list[dict[str, Any]],
    *,
    resamples: int,
    seed: int,
    gates: dict[str, Any],
) -> dict[str, dict[str, float]]:
    stream_ids = sorted({row["stream_id"] for row in rows})
    by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_stream[row["stream_id"]].append(row)
    rng = random.Random(seed)
    metrics: dict[str, Callable[[list[dict[str, Any]]], float]] = {
        "source_positive_rate": lambda sample: mean(
            [float(row["source_positive"]) for row in sample]
        ),
        "median_first_decision_s_delta": lambda sample: median(
            [
                row["first_decision_s_delta"] for row in sample
                if row["source_positive"]
            ]
        ),
        "s_delta_threshold_rate": lambda sample: mean(
            [
                float(
                    row["first_decision_s_delta"]
                    >= float(gates["g2_s_delta_threshold"])
                )
                for row in sample if row["source_positive"]
            ]
        ),
        "coverage_gap_D_minus_C": lambda sample: mean(
            [
                row["coverage_gap_D_minus_C"]
                for row in sample if row["source_positive"]
            ]
        ),
        "evidence_time_improvement_C_minus_D": lambda sample: mean(
            [
                row["evidence_time_improvement_C_minus_D"]
                for row in sample if row["source_positive"]
            ]
        ),
        "normalized_utility_gap_D_minus_C": lambda sample: mean(
            [
                row["normalized_utility_gap_D_minus_C"]
                for row in sample if row["source_positive"]
            ]
        ),
        "tool_call_reduction_fraction": lambda sample: mean(
            [
                row["tool_call_reduction_fraction"]
                for row in sample if row["source_positive"]
            ]
        ),
        "path_reduction_fraction": lambda sample: mean(
            [
                row["path_reduction_fraction"]
                for row in sample if row["source_positive"]
            ]
        ),
    }
    draws = {name: [] for name in metrics}
    for _ in range(resamples):
        sampled_ids = [
            stream_ids[rng.randrange(len(stream_ids))]
            for _ in stream_ids
        ]
        sample = [
            row
            for stream_id in sampled_ids
            for row in by_stream[stream_id]
        ]
        for name, function in metrics.items():
            value = function(sample)
            if math.isfinite(value):
                draws[name].append(value)
    return {
        name: {
            "low": percentile(values, 0.025),
            "high": percentile(values, 0.975),
            "resamples": len(values),
        }
        for name, values in draws.items()
    }


def build_report(
    *,
    records: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    protocol: dict[str, Any],
    analysis_config: dict[str, Any],
) -> dict[str, Any]:
    gates = protocol["gates"]
    model_keys = sorted({row["model"] for row in pair_rows})
    summaries = {
        model: summarize_pairs(pair_rows, model=model, gates=gates)
        for model in model_keys
    }
    pooled = summarize_pairs(pair_rows, model=None, gates=gates)
    upper = upper_bound_integrity(records)
    valid = _paired_rows(pair_rows, None)
    positive = [row for row in valid if row["source_positive"]]

    g1_pass = bool(
        pooled["source_positive_rate"]
        >= float(gates["g1_min_source_positive_rate"])
    )
    g2_pass = bool(
        pooled["s_delta_threshold_rate"]
        >= float(gates["g2_min_s_delta_rate"])
        and all(
            summaries[model]["median_first_decision_s_delta"] > 0
            for model in model_keys
        )
    )
    g3_pass = bool(
        pooled["coverage_gap_D_minus_C"]
        >= float(gates["g3_min_pooled_coverage_gap"])
        and all(
            summaries[model]["coverage_gap_D_minus_C"]
            >= float(gates["g3_model_coverage_direction_min"])
            for model in model_keys
        )
        and pooled["evidence_time_improvement_C_minus_D"]
        >= float(gates["g3_min_pooled_time_improvement"])
        and any(
            summaries[model]["clear_acquisition_gap"]
            for model in model_keys
        )
    )
    g4_efficiency = {
        "normalized_utility": (
            pooled["normalized_utility_gap_D_minus_C"]
            >= float(gates["g4_min_normalized_utility_gain"])
        ),
        "tool_calls": (
            pooled["tool_call_reduction_fraction"]
            >= float(gates["g4_min_tool_call_reduction_fraction"])
        ),
        "path_actions": (
            pooled["path_reduction_fraction"]
            >= float(gates["g4_min_path_reduction_fraction"])
        ),
    }
    g4_pass = any(g4_efficiency.values())

    ratio = float(gates["g5_max_relative_upper_bound_gap"])
    g5_gap_checks = {}
    for upper_field, main_field in (
        (
            "upper_bound_normalized_utility_gap",
            "normalized_utility_gap_D_minus_C",
        ),
        ("upper_bound_tool_call_gap", "tool_call_gap_C_minus_D"),
        ("upper_bound_path_gap", "path_gap_C_minus_D"),
    ):
        upper_gap = abs(mean([row[upper_field] for row in positive]))
        main_gap = abs(mean([row[main_field] for row in positive]))
        g5_gap_checks[upper_field] = {
            "upper_bound_abs_gap": upper_gap,
            "C_D_abs_gap": main_gap,
            "relative_threshold": ratio,
            "pass": upper_gap <= ratio * main_gap + 1e-12,
        }
    g5_pass = bool(
        upper["matched_prompt_evidence_semantics"]
        and upper["mean_probability_vector_l1_gap"]
        <= float(gates["g5_max_probability_l1_gap"])
        and all(item["pass"] for item in g5_gap_checks.values())
    )
    gate_results = {
        "G1": {
            "status": "PASS" if g1_pass else "FAIL",
            "source_positive_rate": pooled["source_positive_rate"],
            "threshold": gates["g1_min_source_positive_rate"],
        },
        "G2": {
            "status": "PASS" if g2_pass else "FAIL",
            "s_delta_threshold_rate": pooled["s_delta_threshold_rate"],
            "threshold": gates["g2_min_s_delta_rate"],
            "model_medians": {
                model: summaries[model][
                    "median_first_decision_s_delta"
                ]
                for model in model_keys
            },
        },
        "G3": {
            "status": "PASS" if g3_pass else "FAIL",
            "pooled_coverage_gap": pooled[
                "coverage_gap_D_minus_C"
            ],
            "pooled_time_improvement": pooled[
                "evidence_time_improvement_C_minus_D"
            ],
            "by_model": {
                model: {
                    "coverage_gap": summaries[model][
                        "coverage_gap_D_minus_C"
                    ],
                    "time_improvement": summaries[model][
                        "evidence_time_improvement_C_minus_D"
                    ],
                    "clear": summaries[model][
                        "clear_acquisition_gap"
                    ],
                }
                for model in model_keys
            },
        },
        "G4": {
            "status": "PASS" if g4_pass else "FAIL",
            "success_gap": pooled["success_gap_D_minus_C"],
            "efficiency_checks": g4_efficiency,
            "normalized_utility_gap": pooled[
                "normalized_utility_gap_D_minus_C"
            ],
            "tool_call_reduction_fraction": pooled[
                "tool_call_reduction_fraction"
            ],
            "path_reduction_fraction": pooled[
                "path_reduction_fraction"
            ],
        },
        "G5": {
            "status": "PASS" if g5_pass else "FAIL",
            "integrity": upper,
            "gap_checks": g5_gap_checks,
        },
    }

    if not (g1_pass and g2_pass and g5_pass):
        decision = analysis_config["decision_mapping"][
            "g1_or_g2_or_g5_failure"
        ]
    elif not (g3_pass and g4_pass):
        decision = analysis_config["decision_mapping"][
            "g3_or_g4_failure"
        ]
    elif all(
        summaries[model]["clear_acquisition_gap"]
        for model in model_keys
    ):
        decision = analysis_config["decision_mapping"][
            "all_gates_and_both_models_clear_g3"
        ]
    else:
        decision = analysis_config["decision_mapping"][
            "all_gates_only_one_model_clear_g3"
        ]

    bootstrap = {}
    resamples = int(protocol["statistics"]["bootstrap_resamples"])
    base_seed = int(protocol["statistics"]["bootstrap_seed"])
    for index, model in enumerate([*model_keys, "pooled"]):
        rows = _paired_rows(
            pair_rows,
            None if model == "pooled" else model,
        )
        bootstrap[model] = bootstrap_intervals(
            rows,
            resamples=resamples,
            seed=base_seed + index,
            gates=gates,
        )

    return {
        "schema_version": 1,
        "experiment": "E03-B",
        "status": "COMPLETE",
        "independent_unit": "base_task_stream",
        "counts": {
            "raw_records": len(records),
            "pair_rows": len(pair_rows),
            "valid_model_stream_pairs": len(valid),
            "source_positive_pairs": len(positive),
            "distinct_streams": len(
                {row["stream_id"] for row in pair_rows}
            ),
            "models": len(model_keys),
        },
        "by_model": summaries,
        "pooled_secondary": pooled,
        "by_k": {
            str(k): summarize_pairs(
                [row for row in pair_rows if row["k"] == k],
                model=None,
                gates=gates,
            )
            for k in sorted({row["k"] for row in pair_rows})
        },
        "bootstrap_95_ci": bootstrap,
        "gates": gate_results,
        "decision": decision,
        "boundaries": {
            "mistral_run": False,
            "expanded_streams": False,
            "csa": False,
            "api": False,
            "new_benchmark": False,
        },
    }
