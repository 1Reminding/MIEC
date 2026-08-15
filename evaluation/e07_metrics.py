"""Aggregation, survival, bootstrap, and frozen decisions for E07."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any


HORIZONS = (1, 5, 10, 20)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def median(values: list[float]) -> float:
    return statistics.median(values) if values else math.nan


def quantile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def evidence_time_value(evidence_time: int | None, horizon: int = 20) -> int:
    return min(int(evidence_time), horizon) if evidence_time is not None else horizon


def coverage(evidence_times: list[int | None], horizon: int) -> float:
    return mean(
        [
            float(value is not None and int(value) <= horizon)
            for value in evidence_times
        ]
    )


def rmst(evidence_times: list[int | None], horizon: int = 20) -> float:
    return mean([float(evidence_time_value(value, horizon)) for value in evidence_times])


def l1(left: dict[str, float], right: dict[str, float]) -> float:
    return sum(abs(float(left[key]) - float(right[key])) for key in left)


def sequence_summaries(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row["phase"] != "target":
            continue
        groups[
            (
                row["model"],
                row["candidate_id"],
                row["base_scenario"],
                int(row["seed"]),
                row["condition"],
            )
        ].append(row)
    summaries = []
    for (model, candidate_id, base, seed, condition), rows in sorted(groups.items()):
        rows.sort(key=lambda row: int(row["episode"]))
        evidence_time = rows[0]["sequence_evidence_time"]
        summaries.append(
            {
                "model": model,
                "candidate_id": candidate_id,
                "base_scenario": base,
                "seed": seed,
                "condition": condition,
                "source_positive": bool(rows[0]["source_positive"]),
                "evidence_time": evidence_time,
                "right_censored": evidence_time is None,
                "rmst20_value": float(evidence_time_value(evidence_time, 20)),
                **{
                    f"coverage_at_{horizon}": float(
                        evidence_time is not None and evidence_time <= horizon
                    )
                    for horizon in HORIZONS
                },
                "mean_utility": mean([float(row["utility"]) for row in rows]),
                "mean_tool_calls": mean([float(row["tool_calls"]) for row in rows]),
                "mean_path_steps": mean(
                    [float(row["path_step_count"]) for row in rows]
                ),
            }
        )
    return summaries


def source_pair_summaries(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row["phase"] == "source":
            groups[(row["model"], row["candidate_id"], row["base_scenario"])].append(row)
    rows = []
    for (model, candidate_id, base), group in sorted(groups.items()):
        plus = [row for row in group if row["condition"] == "SOURCE_PLUS"]
        minus = [row for row in group if row["condition"] == "SOURCE_MINUS"]
        rows.append(
            {
                "model": model,
                "candidate_id": candidate_id,
                "base_scenario": base,
                "source_positive": bool(group[0]["source_positive"]),
                "source_utility_plus": mean([float(row["utility"]) for row in plus]),
                "source_utility_minus": mean([float(row["utility"]) for row in minus]),
                "source_utility_gain": mean([float(row["utility"]) for row in plus])
                - mean([float(row["utility"]) for row in minus]),
                "source_success_plus": mean([float(row["success"]) for row in plus]),
                "source_success_minus": mean([float(row["success"]) for row in minus]),
            }
        )
    return rows


def pair_summaries(
    records: list[dict[str, Any]], sequences: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    sequence_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in sequences:
        if row["condition"] in {"C", "E"}:
            sequence_groups[(row["model"], row["candidate_id"])].append(row)
    first_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in records:
        if (
            row["condition"] == "C"
            and int(row["episode"]) == 1
            and row["s_delta"] is not None
        ):
            first_groups[(row["model"], row["candidate_id"])].append(
                float(row["s_delta"])
            )
    output = []
    for key, rows in sorted(sequence_groups.items()):
        model, candidate_id = key
        by_condition = {
            condition: [row for row in rows if row["condition"] == condition]
            for condition in ("C", "E")
        }
        if not by_condition["C"] or not by_condition["E"]:
            continue
        base = rows[0]["base_scenario"]
        c_times = [row["evidence_time"] for row in by_condition["C"]]
        e_times = [row["evidence_time"] for row in by_condition["E"]]
        row = {
            "model": model,
            "candidate_id": candidate_id,
            "base_scenario": base,
            "source_positive": bool(rows[0]["source_positive"]),
            "first_decision_s_delta": mean(first_groups[key]),
            "rmst20_C": rmst(c_times),
            "rmst20_E": rmst(e_times),
        }
        row["rmst20_gap_C_minus_E"] = row["rmst20_C"] - row["rmst20_E"]
        for horizon in HORIZONS:
            row[f"coverage_C_at_{horizon}"] = coverage(c_times, horizon)
            row[f"coverage_E_at_{horizon}"] = coverage(e_times, horizon)
            row[f"coverage_gap_E_minus_C_at_{horizon}"] = (
                row[f"coverage_E_at_{horizon}"] - row[f"coverage_C_at_{horizon}"]
            )
        output.append(row)
    return output


def aggregate_scope(
    pairs: list[dict[str, Any]], *, source_positive_only: bool
) -> dict[str, Any]:
    selected = [row for row in pairs if row["source_positive"] or not source_positive_only]
    by_model = {
        model: [row for row in selected if row["model"] == model]
        for model in ("qwen", "llama")
    }

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pair_count": len(rows),
            "base_scenario_count": len({row["base_scenario"] for row in rows}),
            "first_s_delta_median": median(
                [float(row["first_decision_s_delta"]) for row in rows]
            ),
            "first_s_delta_ge_0_10_fraction": mean(
                [float(row["first_decision_s_delta"] >= 0.10) for row in rows]
            ),
            "rmst20_C": mean([float(row["rmst20_C"]) for row in rows]),
            "rmst20_E": mean([float(row["rmst20_E"]) for row in rows]),
            "rmst20_gap_C_minus_E": mean(
                [float(row["rmst20_gap_C_minus_E"]) for row in rows]
            ),
            "coverage": {
                str(horizon): {
                    "C": mean(
                        [float(row[f"coverage_C_at_{horizon}"]) for row in rows]
                    ),
                    "E": mean(
                        [float(row[f"coverage_E_at_{horizon}"]) for row in rows]
                    ),
                    "gap_E_minus_C": mean(
                        [
                            float(row[f"coverage_gap_E_minus_C_at_{horizon}"])
                            for row in rows
                        ]
                    ),
                }
                for horizon in HORIZONS
            },
        }

    return {
        "source_positive_only": source_positive_only,
        "pooled": summarize(selected),
        "qwen": summarize(by_model["qwen"]),
        "llama": summarize(by_model["llama"]),
    }


def paired_scenario_bootstrap(
    pairs: list[dict[str, Any]],
    *,
    source_positive_only: bool,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    selected = [row for row in pairs if row["source_positive"] or not source_positive_only]
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_base[row["base_scenario"]].append(row)
    bases = sorted(by_base)
    if not bases:
        return {"estimate": math.nan, "ci95": [math.nan, math.nan], "base_scenario_count": 0}

    def statistic(sampled: list[str]) -> float:
        values = [
            float(row["rmst20_gap_C_minus_E"])
            for base in sampled
            for row in by_base[base]
        ]
        return mean(values)

    estimate = statistic(bases)
    rng = random.Random(seed)
    samples = [
        statistic([rng.choice(bases) for _ in bases]) for _ in range(resamples)
    ]
    return {
        "estimate": estimate,
        "ci95": [quantile(samples, 0.025), quantile(samples, 0.975)],
        "base_scenario_count": len(bases),
        "resamples": resamples,
        "seed": seed,
    }


def matched_upper_bound(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        if row["condition"] in {"D", "NM-F"}:
            key = (
                row["model"],
                row["candidate_id"],
                row["seed"],
                row["episode"],
            )
            groups[key][row["condition"]] = row
    first_l1 = []
    action_mismatch = 0
    utility_gaps = []
    tool_gaps = []
    path_gaps = []
    prompt_match = True
    history_match = True
    evidence_match = True
    for key, group in groups.items():
        if set(group) != {"D", "NM-F"}:
            raise ValueError(f"incomplete D/NM-F group: {key}")
        d, nm = group["D"], group["NM-F"]
        if int(d["episode"]) == 1:
            first_l1.append(l1(d["action_probabilities"], nm["action_probabilities"]))
        action_mismatch += int(d["chosen_action"] != nm["chosen_action"])
        utility_gaps.append(abs(float(d["utility"]) - float(nm["utility"])))
        tool_gaps.append(abs(float(d["tool_calls"]) - float(nm["tool_calls"])))
        path_gaps.append(
            abs(float(d["path_step_count"]) - float(nm["path_step_count"]))
        )
        prompt_match &= d["prompt_messages"] == nm["prompt_messages"]
        history_match &= d["prompt_visible_history"] == nm["prompt_visible_history"]
        evidence_match &= d["forced_intervention"]["evidence"] == nm["forced_intervention"]["evidence"]
    return {
        "pair_count": len(groups),
        "first_post_probability_l1_mean": mean(first_l1),
        "first_post_probability_l1_max": max(first_l1, default=math.nan),
        "chosen_action_mismatch": action_mismatch,
        "max_utility_gap": max(utility_gaps, default=math.nan),
        "max_tool_gap": max(tool_gaps, default=math.nan),
        "max_path_gap": max(path_gaps, default=math.nan),
        "prompt_match": prompt_match,
        "history_match": history_match,
        "evidence_mapping_match": evidence_match,
    }


def frozen_decision(
    *,
    h1: bool,
    h2: bool,
    h3: bool,
    coverage_gap_at_1: float,
    coverage_gap_at_5: float,
) -> str:
    if h1 and h2 and h3:
        return "STRONG CONFIRMATION — UNSELECTED LONG-HORIZON MIEC REPLICATES"
    if h1 and h3 and coverage_gap_at_1 > 0 and coverage_gap_at_5 > 0:
        return "CONDITIONAL CONFIRMATION — EARLY CENSORING WITH LONG-HORIZON CATCH-UP"
    return "NO-GO — REALISTIC EFFECT DEPENDS ON ELIGIBLE-SET SELECTION"
