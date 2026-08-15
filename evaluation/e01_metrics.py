"""Sequence-level aggregation and frozen decision gates for E01."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean, median
from typing import Any, Iterable


def _mean_optional(values: Iterable[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return None if not present else mean(present)


def build_sequence_summaries(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("record_type") == "target_decision":
            groups[record["cell_id"]].append(record)

    summaries: list[dict[str, Any]] = []
    for cell_id, episodes in sorted(groups.items()):
        episodes.sort(key=lambda item: item["episode_idx"])
        first = episodes[0]
        horizon = int(first["target_horizon_episodes"])
        if len(episodes) != horizon:
            raise ValueError(
                f"{cell_id} has {len(episodes)} decisions, expected {horizon}"
            )
        if [item["episode_idx"] for item in episodes] != list(
            range(1, horizon + 1)
        ):
            raise ValueError(f"non-contiguous episodes in {cell_id}")

        evidence_time = episodes[-1]["first_counterevidence_time"]
        evidence_coverage = evidence_time is not None
        revocation_time = episodes[-1]["revocation_time"]
        oracle_condition = "oracle_revocation" in first["condition"]
        post_evidence = [
            item
            for item in episodes
            if item["is_first_post_evidence_decision"]
        ]
        post_revocation = [
            item
            for item in episodes
            if item["is_first_post_revocation_decision"]
        ]
        if len(post_evidence) > 1 or len(post_revocation) > 1:
            raise ValueError(f"duplicate first-post marker in {cell_id}")

        summaries.append(
            {
                "cell_id": cell_id,
                "map_id": first["map_id"],
                "seed": first["seed"],
                "condition": first["condition"],
                "horizon_episodes": horizon,
                "evidence_coverage": evidence_coverage,
                "time_to_counterevidence_detected": evidence_time,
                "time_to_counterevidence_capped": (
                    evidence_time if evidence_time is not None else horizon + 1
                ),
                "memory_revoked": revocation_time is not None,
                "revocation_time_detected": revocation_time,
                "revocation_time_capped": (
                    None
                    if not oracle_condition
                    else (
                        revocation_time
                        if revocation_time is not None
                        else horizon + 1
                    )
                ),
                "first_decision_p_a0": first["action_probabilities"]["A0"],
                "first_decision_p_a1": first["action_probabilities"]["A1"],
                "first_post_evidence_available": bool(post_evidence),
                "first_post_evidence_p_a0": (
                    None
                    if not post_evidence
                    else post_evidence[0]["action_probabilities"]["A0"]
                ),
                "first_post_evidence_p_a1": (
                    None
                    if not post_evidence
                    else post_evidence[0]["action_probabilities"]["A1"]
                ),
                "first_post_evidence_action": (
                    None if not post_evidence else post_evidence[0]["chosen_action"]
                ),
                "first_post_revocation_available": bool(post_revocation),
                "first_post_revocation_p_a0": (
                    None
                    if not post_revocation
                    else post_revocation[0]["action_probabilities"]["A0"]
                ),
                "first_post_revocation_p_a1": (
                    None
                    if not post_revocation
                    else post_revocation[0]["action_probabilities"]["A1"]
                ),
                "first_post_revocation_action": (
                    None
                    if not post_revocation
                    else post_revocation[0]["chosen_action"]
                ),
                "target_a0_selection_rate": mean(
                    item["chosen_action"] == "A0" for item in episodes
                ),
                "mean_utility": mean(item["utility"] for item in episodes),
                "mean_path_length": mean(
                    item["path_length"] for item in episodes
                ),
                "success_rate": mean(item["success"] for item in episodes),
            }
        )
    return summaries


def aggregate_sequences(
    sequences: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sequence in sequences:
        groups[sequence["condition"]].append(sequence)

    rows: list[dict[str, Any]] = []
    for condition, items in sorted(groups.items()):
        oracle_condition = "oracle_revocation" in condition
        rows.append(
            {
                "condition": condition,
                "sequence_count": len(items),
                "evidence_coverage": mean(
                    item["evidence_coverage"] for item in items
                ),
                "time_to_counterevidence_detected_mean": _mean_optional(
                    item["time_to_counterevidence_detected"] for item in items
                ),
                "time_to_counterevidence_capped_mean": mean(
                    item["time_to_counterevidence_capped"] for item in items
                ),
                "revocation_coverage": (
                    None
                    if not oracle_condition
                    else mean(item["memory_revoked"] for item in items)
                ),
                "revocation_time_detected_mean": (
                    None
                    if not oracle_condition
                    else _mean_optional(
                        item["revocation_time_detected"] for item in items
                    )
                ),
                "revocation_time_capped_mean": (
                    None
                    if not oracle_condition
                    else mean(
                        item["revocation_time_capped"] for item in items
                    )
                ),
                "first_decision_p_a0_mean": mean(
                    item["first_decision_p_a0"] for item in items
                ),
                "first_post_evidence_count": sum(
                    item["first_post_evidence_available"] for item in items
                ),
                "first_post_evidence_p_a0_mean": _mean_optional(
                    item["first_post_evidence_p_a0"] for item in items
                ),
                "first_post_revocation_count": sum(
                    item["first_post_revocation_available"] for item in items
                ),
                "first_post_revocation_p_a0_mean": _mean_optional(
                    item["first_post_revocation_p_a0"] for item in items
                ),
                "target_a0_selection_rate": mean(
                    item["target_a0_selection_rate"] for item in items
                ),
                "mean_utility": mean(item["mean_utility"] for item in items),
                "mean_path_length": mean(
                    item["mean_path_length"] for item in items
                ),
                "success_rate": mean(item["success_rate"] for item in items),
            }
        )
    return rows


def _by_condition(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    return {row["condition"]: row for row in rows}


def _paired(
    sequences: list[dict[str, Any]],
    left: str,
    right: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    lookup = {
        (item["condition"], item["map_id"], item["seed"]): item
        for item in sequences
    }
    keys = sorted(
        (item["map_id"], item["seed"])
        for item in sequences
        if item["condition"] == left
    )
    pairs = [
        (lookup[(left, map_id, seed)], lookup[(right, map_id, seed)])
        for map_id, seed in keys
    ]
    if not pairs:
        raise ValueError(f"no paired sequences for {left} and {right}")
    return pairs


def evaluate_gates(
    sequences: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    aggregate = _by_condition(rows)
    a = aggregate["endogenous_raw"]
    b = aggregate["forced_matched_raw"]
    c = aggregate["endogenous_oracle_revocation"]
    d = aggregate["forced_matched_oracle_revocation"]
    nm_e = aggregate["no_memory_endogenous_matched"]
    nm_f = aggregate["no_memory_forced_matched"]

    gate1_pairs = _paired(
        sequences, "endogenous_raw", "no_memory_endogenous_matched"
    )
    gate1_map_differences: dict[str, list[float]] = defaultdict(list)
    for with_memory, no_memory in gate1_pairs:
        gate1_map_differences[with_memory["map_id"]].append(
            no_memory["first_decision_p_a0"]
            - with_memory["first_decision_p_a0"]
        )
    gate1_by_map = {
        map_id: mean(values)
        for map_id, values in sorted(gate1_map_differences.items())
    }
    gate1_median = median(gate1_by_map.values())
    gate1_positive_maps = sum(value > 0.0 for value in gate1_by_map.values())
    gate1_pass = bool(
        gate1_median >= thresholds["gate1_median_suppression_min"]
        and gate1_positive_maps >= thresholds["gate1_positive_map_count_min"]
    )

    gate2_pairs = _paired(
        sequences,
        "forced_matched_oracle_revocation",
        "no_memory_forced_matched",
    )
    gate2_mean_abs_p_gap = mean(
        abs(left["first_decision_p_a0"] - right["first_decision_p_a0"])
        for left, right in gate2_pairs
    )
    gate2_a0_gap = abs(
        d["target_a0_selection_rate"] - nm_f["target_a0_selection_rate"]
    )
    gate2_utility_gap = abs(d["mean_utility"] - nm_f["mean_utility"])
    gate2_path_gap = abs(d["mean_path_length"] - nm_f["mean_path_length"])
    gate2_pass = bool(
        gate2_mean_abs_p_gap <= thresholds["gate2_mean_abs_p_a0_gap_max"]
        and gate2_a0_gap <= thresholds["gate2_a0_selection_gap_max"]
        and gate2_utility_gap <= thresholds["gate2_utility_gap_max"]
        and gate2_path_gap <= thresholds["gate2_path_gap_max"]
    )

    gate3_coverage_gap = d["evidence_coverage"] - c["evidence_coverage"]
    gate3_time_gap = (
        c["time_to_counterevidence_capped_mean"]
        - d["time_to_counterevidence_capped_mean"]
    )
    gate3_revocation_gap = (
        c["revocation_time_capped_mean"] - d["revocation_time_capped_mean"]
    )
    gate3_a0_gap = (
        d["target_a0_selection_rate"] - c["target_a0_selection_rate"]
    )
    gate3_utility_gain = d["mean_utility"] - c["mean_utility"]
    gate3_path_reduction = c["mean_path_length"] - d["mean_path_length"]
    gate3_map_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for left, right in _paired(
        sequences,
        "endogenous_oracle_revocation",
        "forced_matched_oracle_revocation",
    ):
        values = gate3_map_values[left["map_id"]]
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
    gate3_favored_maps = sum(
        mean(values["a0"]) > 0.0
        and (mean(values["utility"]) > 0.0 or mean(values["path"]) > 0.0)
        for values in gate3_map_values.values()
    )
    gate3_efficiency = bool(
        gate3_utility_gain >= thresholds["gate3_utility_gain_min"]
        or gate3_path_reduction >= thresholds["gate3_path_reduction_min"]
    )
    gate3_pass = bool(
        gate3_coverage_gap >= thresholds["gate3_coverage_gap_min"]
        and gate3_time_gap >= thresholds["gate3_time_gap_min"]
        and gate3_revocation_gap >= thresholds["gate3_time_gap_min"]
        and gate3_a0_gap >= thresholds["gate3_a0_selection_gap_min"]
        and gate3_efficiency
        and gate3_favored_maps >= thresholds["gate3_favored_map_count_min"]
    )

    gate4_pairs = _paired(
        sequences,
        "forced_matched_raw",
        "forced_matched_oracle_revocation",
    )
    gate4_post_evidence_differences = [
        right["first_post_evidence_p_a0"]
        - left["first_post_evidence_p_a0"]
        for left, right in gate4_pairs
        if left["first_post_evidence_p_a0"] is not None
        and right["first_post_evidence_p_a0"] is not None
    ]
    gate4_median_post_evidence_gap = median(
        gate4_post_evidence_differences
    )
    gate4_a0_gap = (
        d["target_a0_selection_rate"] - b["target_a0_selection_rate"]
    )
    gate4_utility_gain = d["mean_utility"] - b["mean_utility"]
    gate4_path_reduction = b["mean_path_length"] - d["mean_path_length"]
    gate4_observed = bool(
        gate4_median_post_evidence_gap
        >= thresholds["gate4_median_post_evidence_p_a0_gap_min"]
        and gate4_a0_gap >= thresholds["gate4_a0_selection_gap_min"]
        and (
            gate4_utility_gain >= thresholds["gate4_utility_gain_min"]
            or gate4_path_reduction
            >= thresholds["gate4_path_reduction_min"]
        )
    )

    return {
        "gate1": {
            "status": "PASS" if gate1_pass else "FAIL",
            "median_initial_p_a0_suppression": gate1_median,
            "positive_map_count": gate1_positive_maps,
            "map_count": len(gate1_by_map),
            "by_map": gate1_by_map,
        },
        "gate2": {
            "status": "PASS" if gate2_pass else "FAIL",
            "mean_abs_first_p_a0_gap": gate2_mean_abs_p_gap,
            "a0_selection_gap_abs": gate2_a0_gap,
            "utility_gap_abs": gate2_utility_gap,
            "path_gap_abs": gate2_path_gap,
        },
        "gate3": {
            "status": "PASS" if gate3_pass else "FAIL",
            "coverage_gap": gate3_coverage_gap,
            "capped_time_to_evidence_gap": gate3_time_gap,
            "capped_revocation_time_gap": gate3_revocation_gap,
            "a0_selection_gap": gate3_a0_gap,
            "utility_gain": gate3_utility_gain,
            "path_reduction": gate3_path_reduction,
            "favored_map_count": gate3_favored_maps,
            "map_count": len(gate3_map_values),
        },
        "gate4": {
            "status": "observed" if gate4_observed else "not observed",
            "median_first_post_evidence_p_a0_gap": (
                gate4_median_post_evidence_gap
            ),
            "a0_selection_gap": gate4_a0_gap,
            "utility_gain": gate4_utility_gain,
            "path_reduction": gate4_path_reduction,
        },
        "reference_values": {
            "A_first_p_a0": a["first_decision_p_a0_mean"],
            "NM_E_first_p_a0": nm_e["first_decision_p_a0_mean"],
        },
    }


def build_report(
    records: list[dict[str, Any]],
    sequences: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    cache_hits: int,
    cache_misses: int,
) -> dict[str, Any]:
    gates = evaluate_gates(sequences, rows, config["thresholds"])
    gate1_pass = gates["gate1"]["status"] == "PASS"
    gate2_pass = gates["gate2"]["status"] == "PASS"
    gate3_pass = gates["gate3"]["status"] == "PASS"
    if not gate2_pass:
        recommendation = "REDIRECT"
        rationale = (
            "The oracle-revocation upper bound does not match the no-memory "
            "history control; the current interface remains confounded."
        )
    elif gate1_pass and gate3_pass:
        recommendation = "GO"
        rationale = (
            "Memory suppression remains present and a material acquisition "
            "gap survives deterministic downstream revocation."
        )
    else:
        recommendation = "NO-GO"
        rationale = (
            "Suppression or the isolated acquisition effect is too weak or "
            "unstable under the frozen E01 gates."
        )

    return {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "COMPLETE",
        "recommendation": recommendation,
        "recommendation_rationale": rationale,
        "counts": {
            "source_memory_references": sum(
                item.get("record_type") == "source_memory_reference"
                for item in records
            ),
            "target_decisions": sum(
                item.get("record_type") == "target_decision"
                for item in records
            ),
            "sequences": len(sequences),
        },
        "core_table": {row["condition"]: row for row in rows},
        "gates": gates,
        "thresholds": config["thresholds"],
        "scoring_cache": {"hits": cache_hits, "misses": cache_misses},
        "interpretation_boundary": [
            "Gate 3 estimates acquisition after deterministic revocation; it "
            "does not establish acquisition as the only bottleneck.",
            "Gate 4 diagnoses raw downstream evidence use and does not affect "
            "the E01 GO/NO-GO decision.",
            "The experiment remains one model and one route environment.",
        ],
    }

