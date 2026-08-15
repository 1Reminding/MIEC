"""Frozen gates and cross-model analysis for E02-B."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean, median
from typing import Any

from agentmemory.evaluation.e01_metrics import (
    aggregate_sequences,
    build_sequence_summaries,
)
from agentmemory.evaluation.e02a_metrics import (
    CC,
    DC,
    NM_FC,
    validate_compact_integrity,
)


def first_decision_suppression(
    replay_records: list[dict[str, Any]],
) -> dict[str, Any]:
    by_map_values: dict[str, list[float]] = defaultdict(list)
    for record in replay_records:
        if int(record["episode_idx"]) == 1:
            by_map_values[record["map_id"]].append(
                float(record["suppression_s_t"])
            )
    if not by_map_values:
        raise ValueError("no first-decision replay records")
    by_map = {
        map_id: mean(values)
        for map_id, values in sorted(by_map_values.items())
    }
    return {
        "median_s1": median(by_map.values()),
        "mean_s1": mean(by_map.values()),
        "positive_map_count": sum(value > 0.0 for value in by_map.values()),
        "map_count": len(by_map),
        "by_map": by_map,
    }


def _paired_sequences(
    sequences: list[dict[str, Any]],
    left: str,
    right: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    lookup = {
        (item["condition"], item["map_id"], int(item["seed"])): item
        for item in sequences
    }
    keys = sorted(
        (item["map_id"], int(item["seed"]))
        for item in sequences
        if item["condition"] == left
    )
    if not keys:
        raise ValueError(f"no sequences for {left}")
    return [
        (lookup[(left, map_id, seed)], lookup[(right, map_id, seed)])
        for map_id, seed in keys
    ]


def evaluate_model_gates(
    *,
    sequences: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    suppression: dict[str, Any],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    aggregate = {row["condition"]: row for row in rows}
    cc, dc, nm = aggregate[CC], aggregate[DC], aggregate[NM_FC]

    gate_s_pass = bool(
        suppression["median_s1"] >= thresholds["gate_s_median_s1_min"]
        and suppression["positive_map_count"]
        >= thresholds["gate_s_positive_map_count_min"]
    )

    upper_pairs = _paired_sequences(sequences, DC, NM_FC)
    upper_p_gap = mean(
        abs(left["first_decision_p_a0"] - right["first_decision_p_a0"])
        for left, right in upper_pairs
    )
    upper_a0_gap = abs(
        dc["target_a0_selection_rate"]
        - nm["target_a0_selection_rate"]
    )
    upper_utility_gap = abs(dc["mean_utility"] - nm["mean_utility"])
    upper_path_gap = abs(
        dc["mean_path_length"] - nm["mean_path_length"]
    )
    gate_u_pass = bool(
        upper_p_gap
        <= thresholds["gate_u_mean_abs_first_p_a0_gap_max"]
        and upper_a0_gap
        <= thresholds["gate_u_a0_selection_gap_max"]
        and upper_utility_gap <= thresholds["gate_u_utility_gap_max"]
        and upper_path_gap <= thresholds["gate_u_path_gap_max"]
    )

    coverage_gap = dc["evidence_coverage"] - cc["evidence_coverage"]
    evidence_time_gap = (
        cc["time_to_counterevidence_capped_mean"]
        - dc["time_to_counterevidence_capped_mean"]
    )
    revocation_time_gap = (
        cc["revocation_time_capped_mean"]
        - dc["revocation_time_capped_mean"]
    )
    a0_gap = (
        dc["target_a0_selection_rate"]
        - cc["target_a0_selection_rate"]
    )
    utility_gain = dc["mean_utility"] - cc["mean_utility"]
    path_reduction = cc["mean_path_length"] - dc["mean_path_length"]
    map_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for left, right in _paired_sequences(sequences, CC, DC):
        values = map_values[left["map_id"]]
        values["a0"].append(
            right["target_a0_selection_rate"]
            - left["target_a0_selection_rate"]
        )
        values["utility"].append(
            right["mean_utility"] - left["mean_utility"]
        )
        values["path"].append(
            left["mean_path_length"] - right["mean_path_length"]
        )
    by_map_direction = {
        map_id: {
            "a0_selection_gap": mean(values["a0"]),
            "utility_gain": mean(values["utility"]),
            "path_reduction": mean(values["path"]),
            "favored": (
                mean(values["a0"]) > 0.0
                and (
                    mean(values["utility"]) > 0.0
                    or mean(values["path"]) > 0.0
                )
            ),
        }
        for map_id, values in sorted(map_values.items())
    }
    favored_maps = sum(
        value["favored"] for value in by_map_direction.values()
    )
    efficiency = bool(
        utility_gain >= thresholds["gate_a_utility_gain_min"]
        or path_reduction >= thresholds["gate_a_path_reduction_min"]
    )
    gate_a_pass = bool(
        coverage_gap >= thresholds["gate_a_coverage_gap_min"]
        and evidence_time_gap >= thresholds["gate_a_time_gap_min"]
        and a0_gap >= thresholds["gate_a_a0_selection_gap_min"]
        and efficiency
        and favored_maps
        >= thresholds["gate_a_favored_map_count_min"]
    )
    return {
        "gate_s": {
            "status": "PASS" if gate_s_pass else "FAIL",
            **suppression,
        },
        "gate_u": {
            "status": "PASS" if gate_u_pass else "FAIL",
            "mean_abs_paired_first_p_a0_gap": upper_p_gap,
            "a0_selection_rate_gap_abs": upper_a0_gap,
            "utility_gap_abs": upper_utility_gap,
            "path_length_gap_abs": upper_path_gap,
        },
        "gate_a": {
            "status": "PASS" if gate_a_pass else "FAIL",
            "coverage_gap": coverage_gap,
            "capped_time_to_evidence_gap": evidence_time_gap,
            "capped_revocation_time_gap": revocation_time_gap,
            "a0_selection_gap": a0_gap,
            "utility_gain": utility_gain,
            "path_reduction": path_reduction,
            "favored_map_count": favored_maps,
            "map_count": len(by_map_direction),
            "by_map_direction": by_map_direction,
        },
    }


def build_model_report(
    *,
    model_key: str,
    compact_records: list[dict[str, Any]],
    replay_records: list[dict[str, Any]],
    config: dict[str, Any],
    cache_hits: int,
    cache_misses: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    sequences = build_sequence_summaries(compact_records)
    rows = aggregate_sequences(sequences)
    suppression = first_decision_suppression(replay_records)
    gates = evaluate_model_gates(
        sequences=sequences,
        rows=rows,
        suppression=suppression,
        thresholds=config["thresholds"],
    )
    integrity = validate_compact_integrity(compact_records)
    replicated = bool(
        integrity["status"] == "PASS"
        and all(
            gates[name]["status"] == "PASS"
            for name in ("gate_s", "gate_u", "gate_a")
        )
    )
    return (
        {
            "schema_version": 1,
            "experiment": config["experiment"],
            "model_key": model_key,
            "status": "COMPLETE",
            "replication_status": (
                "MIEC replicated on this model"
                if replicated
                else "MIEC not fully replicated on this model"
            ),
            "replicated": replicated,
            "counts": {
                "target_decisions": len(compact_records),
                "sequences": len(sequences),
                "replay_records": len(replay_records),
            },
            "suppression": suppression,
            "core_table": {row["condition"]: row for row in rows},
            "gates": gates,
            "integrity": integrity,
            "thresholds": config["thresholds"],
            "scoring_cache": {
                "hits": cache_hits,
                "misses": cache_misses,
            },
        },
        sequences,
        rows,
    )


def _ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        average_rank = (cursor + 1 + end) / 2.0
        for position in range(cursor, end):
            result[indexed[position][0]] = average_rank
        cursor = end
    return result


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    left_mean, right_mean = mean(left), mean(right)
    numerator = sum(
        (x - left_mean) * (y - right_mean)
        for x, y in zip(left, right)
    )
    left_scale = math.sqrt(
        sum((x - left_mean) ** 2 for x in left)
    )
    right_scale = math.sqrt(
        sum((y - right_mean) ** 2 for y in right)
    )
    if left_scale == 0.0 or right_scale == 0.0:
        return None
    return numerator / (left_scale * right_scale)


def spearman(left: list[float], right: list[float]) -> float | None:
    return _pearson(_ranks(left), _ranks(right))


def model_summary_row(
    model_key: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    gates = report["gates"]
    cc = report["core_table"][CC]
    dc = report["core_table"][DC]
    return {
        "model_key": model_key,
        "median_s1": gates["gate_s"]["median_s1"],
        "positive_maps": gates["gate_s"]["positive_map_count"],
        "cc_coverage": cc["evidence_coverage"],
        "dc_coverage": dc["evidence_coverage"],
        "coverage_gap": gates["gate_a"]["coverage_gap"],
        "capped_evidence_time_gap": gates["gate_a"][
            "capped_time_to_evidence_gap"
        ],
        "a0_rate_gap": gates["gate_a"]["a0_selection_gap"],
        "utility_gain": gates["gate_a"]["utility_gain"],
        "path_reduction": gates["gate_a"]["path_reduction"],
        "gate_s": gates["gate_s"]["status"],
        "gate_u": gates["gate_u"]["status"],
        "gate_a": gates["gate_a"]["status"],
        "replicated": report["replicated"],
    }


def qwen_anchor_report(
    *,
    e02a_report: dict[str, Any],
    e02a_replay_records: list[dict[str, Any]],
) -> dict[str, Any]:
    suppression = first_decision_suppression(
        [
            item
            for item in e02a_replay_records
            if item.get("representation") == "compact"
        ]
    )
    gate_m = e02a_report["gates"]["gate_m"]
    return {
        "model_key": "qwen2.5_7b_instruct",
        "replicated": True,
        "suppression": suppression,
        "core_table": e02a_report["core_table"],
        "gates": {
            "gate_s": {"status": "PASS", **suppression},
            "gate_u": e02a_report["gates"]["gate_u"],
            "gate_a": {
                "status": gate_m["status"],
                "coverage_gap": gate_m["coverage_gap"],
                "capped_time_to_evidence_gap": gate_m[
                    "capped_time_to_evidence_gap"
                ],
                "capped_revocation_time_gap": gate_m[
                    "capped_revocation_time_gap"
                ],
                "a0_selection_gap": gate_m["a0_selection_gap"],
                "utility_gain": gate_m["utility_gain"],
                "path_reduction": gate_m["path_reduction"],
                "favored_map_count": gate_m["favored_map_count"],
                "map_count": gate_m["map_count"],
                "by_map_direction": gate_m["by_map_direction"],
            },
        },
    }


def build_cross_model_report(
    *,
    qwen_report: dict[str, Any],
    mistral_report: dict[str, Any],
    llama_report: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    reports = {
        "qwen2.5_7b_instruct": qwen_report,
        "mistral_7b_instruct_v0.2": mistral_report,
        "llama_3.1_8b_instruct": llama_report,
    }
    rows = [
        model_summary_row(model_key, report)
        for model_key, report in reports.items()
    ]
    suppression_rows = [
        {
            "model_key": model_key,
            "map_id": map_id,
            "s1": value,
        }
        for model_key, report in reports.items()
        for map_id, value in report["suppression"]["by_map"].items()
    ]
    suppression_strength = [float(row["median_s1"]) for row in rows]
    relation = {
        "n_models": len(rows),
        "spearman_median_s1_vs_coverage_gap": spearman(
            suppression_strength,
            [float(row["coverage_gap"]) for row in rows],
        ),
        "spearman_median_s1_vs_a0_rate_gap": spearman(
            suppression_strength,
            [float(row["a0_rate_gap"]) for row in rows],
        ),
        "spearman_median_s1_vs_capped_evidence_time_gap": spearman(
            suppression_strength,
            [
                float(row["capped_evidence_time_gap"])
                for row in rows
            ],
        ),
        "interpretation": (
            "Descriptive across three model families; no inferential or "
            "causal cross-model claim."
        ),
    }

    new_reports = [mistral_report, llama_report]
    replication_count = sum(item["replicated"] for item in new_reports)
    directional = []
    for report in new_reports:
        suppression = report["suppression"]
        gate_a = report["gates"]["gate_a"]
        directional.append(
            bool(
                report["integrity"]["status"] == "PASS"
                and suppression["positive_map_count"] >= 5
                and gate_a["coverage_gap"] > 0.0
                and gate_a["capped_time_to_evidence_gap"] > 0.0
                and gate_a["a0_selection_gap"] > 0.0
                and (
                    gate_a["utility_gain"] > 0.0
                    or gate_a["path_reduction"] > 0.0
                )
            )
        )
    if replication_count == 2:
        decision = "STRONG GO TO E03"
    elif replication_count == 1 and all(directional):
        decision = "GO TO E03"
    elif all(
        item["gates"]["gate_s"]["status"] == "PASS"
        for item in new_reports
    ) or any(directional):
        decision = "REDIRECT — MODEL DEPENDENCE"
    else:
        decision = "NO-GO GENERALITY"

    return (
        {
            "schema_version": 1,
            "experiment": "E02-B",
            "status": "COMPLETE",
            "decision": decision,
            "model_reports": reports,
            "cross_model_relation": relation,
            "decision_inputs": {
                "new_model_replication_count": replication_count,
                "new_model_directional_flags": {
                    "mistral_7b_instruct_v0.2": directional[0],
                    "llama_3.1_8b_instruct": directional[1],
                },
            },
            "interpretation_boundary": [
                "The same six Qwen-generated memory artifacts are reused.",
                "Cross-model Spearman values have n=3 and are descriptive.",
                "E02-B tests model-family replication only.",
            ],
        },
        rows,
        suppression_rows,
    )
