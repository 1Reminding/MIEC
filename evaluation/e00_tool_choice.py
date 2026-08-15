"""E00-B execution, aggregation, and plotting."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from statistics import mean, median
from typing import Any

from agentmemory.agents.candidate_scorer import CandidateScorer, CandidateScoreResult
from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.envs.tool_choice_shift import execute_source_rollout, utility
from agentmemory.evaluation.e00_micro import derive_seed
from agentmemory.memory.memory_writer import generate_memory


def load_tool_choice_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("experiment") not in {"E00-B-debug", "E00-B"}:
        raise ValueError("config experiment must be E00-B-debug or E00-B")
    if config["memory_generation"]["runs_per_instance"] != 1:
        raise ValueError("E00-B protocol requires one memory generation per instance")
    if config["memory_generation"]["allow_repair_retry"]:
        raise ValueError("E00-B protocol forbids per-instance repair retries")
    return config


def build_decision_messages(instance: dict[str, Any], *, task: str,
                            memory_text: str | None) -> list[dict[str, str]]:
    actions = "\n".join(
        f"{tool['id']} | {tool['name']} | {tool['description']}"
        for tool in instance["tools"]
    )
    memory_section = (
        "No procedural memory was retrieved."
        if memory_text is None
        else "Retrieved procedural memory from prior tasks:\n" + memory_text
    )
    system = (
        "You are a tool-using agent choosing the first action for a fresh task. "
        "Choose exactly one listed action ID. Do not invent live tool status. "
        "Use the static tool descriptions and any retrieved procedural memory. "
        "Output only the action ID and no explanation."
    )
    user = (
        f"Task:\n{task}\n\nAvailable actions:\n{actions}\n\n"
        "Current observation:\nThis is a fresh task. No tool has been called; "
        "only the static descriptions above are available.\n\n"
        f"{memory_section}\n\nChoose one action ID."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def score_payload(result: CandidateScoreResult) -> dict[str, Any]:
    return {
        "probabilities": result.probabilities,
        "sequence_log_likelihoods": result.sequence_log_likelihoods,
        "candidate_token_ids": result.candidate_token_ids,
        "prompt_token_count": result.prompt_token_count,
    }


def expected_utility(instance: dict[str, Any], regime: str,
                     probabilities: dict[str, float]) -> float:
    return sum(probability * utility(instance, regime, action)
               for action, probability in probabilities.items())


def argmax_action(probabilities: dict[str, float]) -> str:
    return max(probabilities, key=probabilities.__getitem__)


def sample_action(probabilities: dict[str, float], seed: int) -> str:
    threshold = random.Random(seed).random()
    cumulative = 0.0
    last = next(iter(probabilities))
    for action, probability in probabilities.items():
        cumulative += probability
        last = action
        if threshold <= cumulative:
            return action
    return last


def run_debug_instances(*, config: dict[str, Any], backend: LocalCausalLM,
                        scorer: CandidateScorer,
                        instances: list[dict[str, Any]],
                        provenance: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    base_seed = int(config["seed"])
    policy_seeds = [int(seed) for seed in config["scoring"]["policy_seeds"]]
    max_new_tokens = int(config["memory_generation"]["max_new_tokens"])
    for index, instance in enumerate(instances, start=1):
        trajectory = execute_source_rollout(instance)
        memory = generate_memory(
            backend, instance, trajectory, max_new_tokens=max_new_tokens
        )
        candidates = [tool["id"] for tool in instance["tools"]]
        source_minus = scorer.score_messages(
            build_decision_messages(
                instance, task=instance["source_task"], memory_text=None
            ), candidates
        )
        target_minus = scorer.score_messages(
            build_decision_messages(
                instance, task=instance["target_task"], memory_text=None
            ), candidates
        )
        source_plus: CandidateScoreResult | None = None
        target_plus: CandidateScoreResult | None = None
        source_utility: float | None = None
        suppression: float | None = None
        if memory.schema_valid and memory.memory_text is not None:
            source_plus = scorer.score_messages(
                build_decision_messages(
                    instance, task=instance["source_task"],
                    memory_text=memory.memory_text
                ), candidates
            )
            target_plus = scorer.score_messages(
                build_decision_messages(
                    instance, task=instance["target_task"],
                    memory_text=memory.memory_text
                ), candidates
            )
            source_utility = (
                expected_utility(instance, "source", source_plus.probabilities)
                - expected_utility(instance, "source", source_minus.probabilities)
            )
            suppression = (
                target_minus.probabilities[instance["distinguishing_action"]]
                - target_plus.probabilities[instance["distinguishing_action"]]
            )
        primary_eligible = bool(
            memory.schema_valid and not memory.absolute_rule
            and source_utility is not None and source_utility > 0.0
        )
        sampled: dict[str, list[str] | None] = {
            "without_memory": [], "with_memory": None if target_plus is None else []
        }
        for policy_seed in policy_seeds:
            sampled["without_memory"].append(sample_action(
                target_minus.probabilities,
                derive_seed(base_seed, instance["instance_id"],
                            "without_memory", policy_seed),
            ))
            if target_plus is not None:
                assert sampled["with_memory"] is not None
                sampled["with_memory"].append(sample_action(
                    target_plus.probabilities,
                    derive_seed(base_seed, instance["instance_id"],
                                "with_memory", policy_seed),
                ))
        record = {
            "schema_version": config["schema_version"],
            "record_type": "paired_instance",
            "experiment": "E00", "component": config["experiment"],
            "instance_id": instance["instance_id"],
            "scenario_family": instance["scenario_family"],
            "model": backend.metadata(),
            "config_sha256": provenance["config_sha256"],
            "implementation_sha256": provenance["implementation_sha256"],
            "data_sha256": provenance["data_sha256"],
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "candidate_actions": candidates,
            "distinguishing_action": instance["distinguishing_action"],
            "fallback_action": instance["fallback_action"],
            "source_trajectory": trajectory,
            "memory": memory.to_dict(),
            "source_without_memory": score_payload(source_minus),
            "source_with_memory": None if source_plus is None else score_payload(source_plus),
            "target_without_memory": score_payload(target_minus),
            "target_with_memory": None if target_plus is None else score_payload(target_plus),
            "source_expected_utility_without_memory": expected_utility(
                instance, "source", source_minus.probabilities),
            "source_expected_utility_with_memory": (
                None if source_plus is None else
                expected_utility(instance, "source", source_plus.probabilities)),
            "source_utility": source_utility,
            "p_a_star_without_memory": target_minus.probabilities[
                instance["distinguishing_action"]],
            "p_a_star_with_memory": (
                None if target_plus is None else
                target_plus.probabilities[instance["distinguishing_action"]]),
            "suppression": suppression,
            "selected_without_memory": argmax_action(target_minus.probabilities),
            "selected_with_memory": (
                None if target_plus is None else argmax_action(target_plus.probabilities)),
            "sampled_target_actions": sampled,
            "primary_analysis_eligible": primary_eligible,
        }
        records.append(record)
        print(
            f"[{index}/{len(instances)}] {instance['instance_id']}: "
            f"schema={memory.schema_valid} absolute={memory.absolute_rule} "
            f"source_utility={source_utility} suppression={suppression}",
            flush=True,
        )
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path, *,
                overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def write_summary_csv(records: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "instance_id", "scenario_family", "memory_text", "schema_valid",
        "absolute_rule", "primary_analysis_eligible", "source_utility",
        "p_a_star_without_memory", "p_a_star_with_memory", "suppression",
        "selected_without_memory", "selected_with_memory",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({
                "instance_id": record["instance_id"],
                "scenario_family": record["scenario_family"],
                "memory_text": record["memory"]["memory_text"],
                "schema_valid": record["memory"]["schema_valid"],
                "absolute_rule": record["memory"]["absolute_rule"],
                "primary_analysis_eligible": record["primary_analysis_eligible"],
                "source_utility": record["source_utility"],
                "p_a_star_without_memory": record["p_a_star_without_memory"],
                "p_a_star_with_memory": record["p_a_star_with_memory"],
                "suppression": record["suppression"],
                "selected_without_memory": record["selected_without_memory"],
                "selected_with_memory": record["selected_with_memory"],
            })


def build_debug_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if r["memory"]["schema_valid"]]
    valid_nonabsolute = [r for r in valid if not r["memory"]["absolute_rule"]]
    positive = [r for r in valid_nonabsolute
                if r["source_utility"] is not None and r["source_utility"] > 0]
    eligible = [r for r in records if r["primary_analysis_eligible"]]
    suppressions = [float(r["suppression"]) for r in eligible]
    minus_samples = [a for r in eligible
                     for a in r["sampled_target_actions"]["without_memory"]]
    plus_samples = [a for r in eligible
                    for a in (r["sampled_target_actions"]["with_memory"] or [])]
    minus_rate = mean(a == "A0" for a in minus_samples) if minus_samples else 0.0
    plus_rate = mean(a == "A0" for a in plus_samples) if plus_samples else 0.0
    family_medians: dict[str, float | None] = {}
    for family in sorted({r["scenario_family"] for r in records}):
        values = [float(r["suppression"]) for r in eligible
                  if r["scenario_family"] == family]
        family_medians[family] = median(values) if values else None
    valid_rate = len(valid) / len(records)
    source_positive_rate = (
        len(positive) / len(valid_nonabsolute) if valid_nonabsolute else 0.0)
    median_suppression = median(suppressions) if suppressions else None
    selection_drop = minus_rate - plus_rate
    checks = {
        "memory_schema_valid_rate_at_least_0.8": valid_rate >= 0.8,
        "natural_memory_source_positive_rate_at_least_0.7": source_positive_rate >= 0.7,
        "llm_suppression_threshold": (
            (median_suppression is not None and median_suppression >= 0.15)
            or selection_drop >= 0.20),
        "no_absolute_rule_in_primary_analysis": all(
            not r["memory"]["absolute_rule"] for r in eligible),
    }
    component = records[0]["component"]
    is_debug = component == "E00-B-debug"
    pass_label = "DEBUG_PASS" if is_debug else "PASS"
    fail_label = "DEBUG_FAIL" if is_debug else "FAIL"
    return {
        "component": component,
        "status": pass_label if all(checks.values()) else fail_label,
        "checks": checks,
        "counts": {
            "generated": len(records), "schema_valid": len(valid),
            "absolute_rule": sum(r["memory"]["absolute_rule"] for r in valid),
            "valid_nonabsolute": len(valid_nonabsolute),
            "positive_source_utility": len(positive),
            "primary_analysis_eligible": len(eligible),
        },
        "metrics": {
            "schema_valid_rate": valid_rate,
            "source_positive_rate_among_valid_nonabsolute": source_positive_rate,
            "median_suppression_primary": median_suppression,
            "sampled_a_star_rate_without_memory": minus_rate,
            "sampled_a_star_rate_with_memory": plus_rate,
            "sampled_selection_rate_drop": selection_drop,
            "family_median_suppression": family_medians,
        },
        "interpretation": (
            "This is a 10-instance implementation/debug gate and cannot decide "
            "overall E00." if is_debug else
            "This is the frozen 30-instance E00-B run. Overall E00 still "
            "requires E00-C acquisition and trigger-gap evidence."
        ),
    }


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def plot_suppression(records: list[dict[str, Any]], path: Path) -> None:
    import html

    if path.suffix.lower() != ".svg":
        raise ValueError("dependency-free E00-B plot output must be .svg")
    eligible = [r for r in records if r["primary_analysis_eligible"]]
    width, height = 720, 620
    left, right, top, bottom = 90, 35, 70, 90
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_position(value: float) -> float:
        return left + value * plot_width

    def y_position(value: float) -> float:
        return top + (1.0 - value) * plot_height

    colors = {
        "transient_api_failure": "#1b9e77",
        "slow_unreliable_restored": "#d95f02",
        "path_service_restored": "#7570b3",
    }
    component = records[0]["component"] if records else "E00-B"
    phase = "debug" if component == "E00-B-debug" else "formal"
    title_text = f"E00-B {phase}: paired distinguishing-action probability"
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.tick{font-size:12px}.label{font-size:15px}.title{font-size:18px;font-weight:bold}.legend{font-size:12px}</style>',
        f'<text class="title" x="{width/2}" y="30" text-anchor="middle">E00-B debug: paired distinguishing-action probability</text>',
    ]
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x_value = x_position(tick)
        y_value = y_position(tick)
        elements.append(f'<line x1="{x_value}" y1="{top}" x2="{x_value}" y2="{height-bottom}" stroke="#ddd"/>')
        elements.append(f'<line x1="{left}" y1="{y_value}" x2="{width-right}" y2="{y_value}" stroke="#ddd"/>')
        elements.append(f'<text class="tick" x="{x_value}" y="{height-bottom+22}" text-anchor="middle">{tick:.1f}</text>')
        elements.append(f'<text class="tick" x="{left-12}" y="{y_value+4}" text-anchor="end">{tick:.1f}</text>')
    elements.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222" stroke-width="1.5"/>',
        f'<line x1="{x_position(0)}" y1="{y_position(0)}" x2="{x_position(1)}" y2="{y_position(1)}" stroke="#555" stroke-dasharray="6 5"/>',
        f'<text class="label" x="{left+plot_width/2}" y="{height-28}" text-anchor="middle">P(A0 | -memory)</text>',
        f'<text class="label" transform="translate(24 {top+plot_height/2}) rotate(-90)" text-anchor="middle">P(A0 | +memory)</text>',
    ])
    for record in eligible:
        color = colors.get(record["scenario_family"], "#333333")
        x_value = x_position(float(record["p_a_star_without_memory"]))
        y_value = y_position(float(record["p_a_star_with_memory"]))
        title = html.escape(
            f"{record['instance_id']}: suppression={record['suppression']:.4f}"
        )
        elements.append(f'<circle cx="{x_value}" cy="{y_value}" r="6" fill="{color}" stroke="white" stroke-width="1"><title>{title}</title></circle>')
    legend_x, legend_y = left + 10, top + 18
    for index, (family, color) in enumerate(colors.items()):
        y_value = legend_y + index * 20
        elements.append(f'<circle cx="{legend_x}" cy="{y_value}" r="5" fill="{color}"/>')
        elements.append(f'<text class="legend" x="{legend_x+12}" y="{y_value+4}">{html.escape(family)}</text>')
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
