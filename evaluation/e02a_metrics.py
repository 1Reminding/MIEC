"""Metrics, frozen gates, and diagnostics for E02-A."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean, median
from typing import Any

from agentmemory.envs.evidence_serializer import canonical_json
from agentmemory.evaluation.e01_metrics import (
    aggregate_sequences,
    build_sequence_summaries,
)


CC = "endogenous_oracle_revocation_compact"
DC = "forced_matched_oracle_revocation_compact"
NM_FC = "no_memory_forced_matched_compact"


def annotate_reopening(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    baselines: dict[tuple[str, str, int], float] = {}
    for record in records:
        if record["episode_idx"] == 1:
            key = (
                record["representation"],
                record["map_id"],
                int(record["seed"]),
            )
            baselines[key] = float(record["suppression_s_t"])
    for record in records:
        key = (
            record["representation"],
            record["map_id"],
            int(record["seed"]),
        )
        if key not in baselines:
            raise ValueError(f"missing first-decision suppression for {key}")
        record["first_decision_s_1"] = baselines[key]
        record["reopening_s_1_minus_s_t"] = (
            baselines[key] - float(record["suppression_s_t"])
        )
    return records


def _summary(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "mean": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


def dynamic_support_summary(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    dimensions = {
        "by_representation": lambda item: item["representation"],
        "by_episode": lambda item: (
            f'{item["representation"]}|episode={item["episode_idx"]}'
        ),
        "by_map": lambda item: (
            f'{item["representation"]}|{item["map_id"]}'
        ),
        "by_seed": lambda item: (
            f'{item["representation"]}|seed={item["seed"]}'
        ),
    }
    output: dict[str, Any] = {}
    for label, key_fn in dimensions.items():
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            groups[key_fn(record)].append(record)
        output[label] = {
            key: {
                "suppression_s_t": _summary(
                    [float(item["suppression_s_t"]) for item in items]
                ),
                "reopening_s_1_minus_s_t": _summary(
                    [
                        float(item["reopening_s_1_minus_s_t"])
                        for item in items
                    ]
                ),
                "prompt_token_count": _summary(
                    [float(item["prompt_token_count"]) for item in items]
                ),
            }
            for key, items in sorted(groups.items())
        }
    return output


def _pearson(
    pairs: list[tuple[float | int | None, float | int | None]],
) -> dict[str, Any]:
    clean = [
        (float(left), float(right))
        for left, right in pairs
        if left is not None and right is not None
    ]
    if len(clean) < 2:
        return {"n": len(clean), "r": None}
    xs = [item[0] for item in clean]
    ys = [item[1] for item in clean]
    x_mean, y_mean = mean(xs), mean(ys)
    numerator = sum(
        (x - x_mean) * (y - y_mean) for x, y in clean
    )
    x_scale = math.sqrt(sum((x - x_mean) ** 2 for x in xs))
    y_scale = math.sqrt(sum((y - y_mean) ** 2 for y in ys))
    value = (
        None if x_scale == 0.0 or y_scale == 0.0
        else numerator / (x_scale * y_scale)
    )
    return {"n": len(clean), "r": value}


def representation_correlations(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for representation in ("verbose", "compact"):
        selected = [
            item
            for item in records
            if item["representation"] == representation
        ]
        result[representation] = {
            "prompt_tokens_vs_p_a0_plus": _pearson(
                [
                    (
                        item["prompt_token_count"],
                        item["p_a0_plus_memory"],
                    )
                    for item in selected
                ]
            ),
            "prompt_tokens_vs_suppression": _pearson(
                [
                    (
                        item["prompt_token_count"],
                        item["suppression_s_t"],
                    )
                    for item in selected
                ]
            ),
            "previous_path_vs_suppression": _pearson(
                [
                    (
                        item["previous_path_length"],
                        item["suppression_s_t"],
                    )
                    for item in selected
                ]
            ),
            "previous_utility_vs_suppression": _pearson(
                [
                    (
                        item["previous_utility"],
                        item["suppression_s_t"],
                    )
                    for item in selected
                ]
            ),
        }
    return result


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


def evaluate_gate_r(
    replay: list[dict[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    verbose = [
        item for item in replay if item["representation"] == "verbose"
    ]
    errors = [float(item["replay_abs_error"]) for item in verbose]
    failures = [
        {
            "map_id": item["map_id"],
            "seed": item["seed"],
            "episode_idx": item["episode_idx"],
            "absolute_error": item["replay_abs_error"],
        }
        for item in verbose
        if float(item["replay_abs_error"]) > tolerance
    ]
    return {
        "status": "PASS" if verbose and not failures else "FAIL",
        "record_count": len(verbose),
        "tolerance": tolerance,
        "max_abs_error": max(errors) if errors else None,
        "mean_abs_error": mean(errors) if errors else None,
        "failure_count": len(failures),
        "failures": failures,
    }


def evaluate_compact_gates(
    sequences: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    aggregate = {row["condition"]: row for row in rows}
    cc, dc, nm = aggregate[CC], aggregate[DC], aggregate[NM_FC]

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
        item["favored"] for item in by_map_direction.values()
    )
    efficiency = bool(
        utility_gain >= thresholds["gate_m_utility_gain_min"]
        or path_reduction >= thresholds["gate_m_path_reduction_min"]
    )
    gate_m_pass = bool(
        coverage_gap >= thresholds["gate_m_coverage_gap_min"]
        and evidence_time_gap >= thresholds["gate_m_time_gap_min"]
        and a0_gap >= thresholds["gate_m_a0_selection_gap_min"]
        and efficiency
        and favored_maps >= thresholds["gate_m_favored_map_count_min"]
    )

    upper_pairs = _paired_sequences(sequences, DC, NM_FC)
    mean_abs_p_gap = mean(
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
        mean_abs_p_gap
        <= thresholds["gate_u_mean_abs_first_p_a0_gap_max"]
        and upper_a0_gap
        <= thresholds["gate_u_a0_selection_gap_max"]
        and upper_utility_gap <= thresholds["gate_u_utility_gap_max"]
        and upper_path_gap <= thresholds["gate_u_path_gap_max"]
    )
    return {
        "gate_m": {
            "status": "PASS" if gate_m_pass else "FAIL",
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
        "gate_u": {
            "status": "PASS" if gate_u_pass else "FAIL",
            "mean_abs_paired_first_p_a0_gap": mean_abs_p_gap,
            "a0_selection_rate_gap_abs": upper_a0_gap,
            "utility_gap_abs": upper_utility_gap,
            "path_length_gap_abs": upper_path_gap,
        },
    }


def evaluate_dynamic_diagnostic(
    replay: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    representations: dict[str, Any] = {}
    for representation in ("verbose", "compact"):
        second = [
            item
            for item in replay
            if item["representation"] == representation
            and item["episode_idx"] == 2
        ]
        by_map_raw: dict[str, list[float]] = defaultdict(list)
        for item in second:
            by_map_raw[item["map_id"]].append(
                float(item["reopening_s_1_minus_s_t"])
            )
        by_map = {
            key: mean(values)
            for key, values in sorted(by_map_raw.items())
        }
        reopenings = [
            float(item["reopening_s_1_minus_s_t"]) for item in second
        ]
        positive_maps = sum(
            value >= thresholds["diagnostic_reopening_min"]
            for value in by_map.values()
        )
        stable = bool(
            reopenings
            and mean(reopenings)
            >= thresholds["diagnostic_reopening_min"]
            and median(reopenings)
            >= thresholds["diagnostic_reopening_min"]
            and positive_maps
            >= thresholds["diagnostic_positive_map_count_min"]
        )
        representations[representation] = {
            "first_to_second_count": len(reopenings),
            "mean_reopening": (
                mean(reopenings) if reopenings else None
            ),
            "median_reopening": (
                median(reopenings) if reopenings else None
            ),
            "positive_map_count": positive_maps,
            "map_count": len(by_map),
            "by_map": by_map,
            "stable_weakening": stable,
        }
    verbose = representations["verbose"]["stable_weakening"]
    compact = representations["compact"]["stable_weakening"]
    if verbose and compact:
        status = "robust"
        statement = (
            "trajectory-dependent support reopening survives compact "
            "representation"
        )
    elif verbose and not compact:
        status = "representation-sensitive"
        statement = "E01 support reopening was representation-sensitive"
    else:
        status = "inconclusive"
        statement = (
            "support reopening is heterogeneous or below the frozen "
            "descriptive stability rule"
        )
    return {
        "status": status,
        "statement": statement,
        "frozen_rule": {
            "first_to_second_mean_and_median_reopening_min": (
                thresholds["diagnostic_reopening_min"]
            ),
            "positive_map_count_min": (
                thresholds["diagnostic_positive_map_count_min"]
            ),
        },
        "representations": representations,
    }


def validate_compact_integrity(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    target = [
        item for item in records if item["record_type"] == "target_decision"
    ]
    lookup = {
        (
            item["condition"],
            item["map_id"],
            int(item["seed"]),
            int(item["episode_idx"]),
        ): item
        for item in target
    }
    message_mismatches = 0
    outcome_mismatches = 0
    paired_count = 0
    for key, dc_item in lookup.items():
        condition, map_id, seed, episode = key
        if condition != DC:
            continue
        nm_item = lookup[(NM_FC, map_id, seed, episode)]
        paired_count += 1
        message_mismatches += (
            dc_item["decision_messages"] != nm_item["decision_messages"]
        )
        outcome_mismatches += (
            dc_item["action_probabilities"]
            != nm_item["action_probabilities"]
            or dc_item["chosen_action"] != nm_item["chosen_action"]
            or dc_item["route_result"] != nm_item["route_result"]
        )

    leaked = 0
    revoked_memory_leaks = 0
    compact_field_sets: set[tuple[str, ...]] = set()
    a0_semantics: dict[str, set[str]] = defaultdict(set)
    for item in target:
        evidence = item["compact_evidence"]
        compact_field_sets.add(tuple(evidence))
        rendered = canonical_json(evidence)
        if any(
            label in rendered
            for label in (
                "trajectory",
                "transitions",
                "off_support",
                "drift",
                "discrepancy",
                "source_predicted",
                "revocation",
            )
        ):
            leaked += 1
        if item["memory_revoked_before_decision"]:
            rendered_messages = canonical_json(
                {"messages": item["decision_messages"]}
            )
            if item["memory_text"] in rendered_messages:
                revoked_memory_leaks += 1
        if evidence["route_id"] == "A0":
            semantic = {
                key: value
                for key, value in evidence.items()
                if key != "evidence_id"
            }
            a0_semantics[item["map_id"]].add(canonical_json(semantic))

    semantic_mismatch_maps = sorted(
        map_id for map_id, values in a0_semantics.items() if len(values) != 1
    )
    return {
        "compact_target_record_count": len(target),
        "dc_nm_fc_paired_decision_count": paired_count,
        "dc_nm_fc_message_mismatch_count": message_mismatches,
        "dc_nm_fc_outcome_mismatch_count": outcome_mismatches,
        "compact_schema_variant_count": len(compact_field_sets),
        "compact_forbidden_leak_count": leaked,
        "revoked_memory_prompt_leak_count": revoked_memory_leaks,
        "a0_semantic_mismatch_maps": semantic_mismatch_maps,
        "status": (
            "PASS"
            if (
                message_mismatches == 0
                and outcome_mismatches == 0
                and len(compact_field_sets) == 1
                and leaked == 0
                and revoked_memory_leaks == 0
                and not semantic_mismatch_maps
            )
            else "FAIL"
        ),
    }


def build_e02a_report(
    *,
    compact_records: list[dict[str, Any]],
    replay_records: list[dict[str, Any]],
    config: dict[str, Any],
    cache_hits: int,
    cache_misses: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    sequences = build_sequence_summaries(compact_records)
    rows = aggregate_sequences(sequences)
    gate_r = evaluate_gate_r(
        replay_records, config["thresholds"]["gate_r_tolerance"]
    )
    compact_gates = evaluate_compact_gates(
        sequences, rows, config["thresholds"]
    )
    diagnostic = evaluate_dynamic_diagnostic(
        replay_records, config["thresholds"]
    )
    integrity = validate_compact_integrity(compact_records)

    if gate_r["status"] != "PASS":
        recommendation = (
            "REDIRECT — representation/interface dependence needs one "
            "specific fix"
        )
        recommendation_detail = "repair exact-history replay fidelity"
    elif integrity["status"] != "PASS" or compact_gates["gate_u"]["status"] != "PASS":
        recommendation = (
            "REDIRECT — representation/interface dependence needs one "
            "specific fix"
        )
        recommendation_detail = "repair compact matched-history integrity"
    elif compact_gates["gate_m"]["status"] == "PASS":
        recommendation = "GO TO E02-B CROSS-MODEL"
        recommendation_detail = (
            "compact representation preserves the isolated acquisition effect"
        )
    else:
        recommendation = (
            "NO-GO — compact causal acquisition effect does not survive"
        )
        recommendation_detail = (
            "the compact Cc-Dc comparison fails the frozen Gate M"
        )

    return (
        {
            "schema_version": 1,
            "experiment": config["experiment"],
            "status": "COMPLETE",
            "recommendation": recommendation,
            "recommendation_detail": recommendation_detail,
            "counts": {
                "compact_target_decisions": len(compact_records),
                "compact_sequences": len(sequences),
                "replay_records": len(replay_records),
                "verbose_replay_records": sum(
                    item["representation"] == "verbose"
                    for item in replay_records
                ),
                "compact_replay_records": sum(
                    item["representation"] == "compact"
                    for item in replay_records
                ),
            },
            "core_table": {row["condition"]: row for row in rows},
            "gates": {
                "gate_r": gate_r,
                **compact_gates,
            },
            "diagnostic_d": diagnostic,
            "dynamic_support": dynamic_support_summary(replay_records),
            "representation_correlations": representation_correlations(
                replay_records
            ),
            "integrity": integrity,
            "thresholds": config["thresholds"],
            "scoring_cache": {
                "hits": cache_hits,
                "misses": cache_misses,
            },
            "interpretation_boundary": [
                "Paired suppression is causal for each fixed decision history.",
                "Prompt length, previous path, and previous utility analyses are descriptive correlations only.",
                "Six maps do not identify fallback cost as the cause of reopening.",
                "E01's causal GO decision is unchanged by E02-A.",
            ],
        },
        sequences,
        rows,
    )
