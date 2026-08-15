"""Execution engine for the E00-A Micro-POMDP sweep."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

from agentmemory.baselines.e00_micro import METHODS, source_action, target_action
from agentmemory.envs.micro_pomdp import MicroPOMDP, Regime


def derive_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join([str(base_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    params = config["parameters"]
    environment = config["environment"]
    methods = config["methods"]
    if config.get("experiment") != "E00-A":
        raise ValueError("config experiment must be E00-A")
    if any(int(k) < 2 for k in params["k_values"]):
        raise ValueError("all k_values must be at least 2")
    if int(params["source_steps"]) <= 0 or int(params["target_steps"]) <= 0:
        raise ValueError("source_steps and target_steps must be positive")
    if int(params["replicates"]) <= 0:
        raise ValueError("replicates must be positive")
    if any(not 0.0 < float(beta) <= 1.0 for beta in params["exploration_budgets"]):
        raise ValueError("exploration budgets must be in (0, 1]")
    if any(
        not 0.0 < float(probability) <= 1.0
        for probability in params["evidence_success_probabilities"]
    ):
        raise ValueError("evidence success probabilities must be in (0, 1]")
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    required = set(METHODS)
    if set(methods) != required:
        raise ValueError(f"E00-A requires exactly these methods: {sorted(required)}")

    for k in params["k_values"]:
        for probability in params["evidence_success_probabilities"]:
            MicroPOMDP(
                k=int(k),
                target_a0_success_probability=float(probability),
                **environment,
            )


def _format_probability(value: float) -> str:
    return f"{round(value * 1000):04d}"


def _simulate_method(
    *,
    method: str,
    environment: MicroPOMDP,
    source_steps: int,
    target_steps: int,
    exploration_budget: float,
    source_uniforms: list[float],
    target_uniforms: list[float],
    policy_seed: int,
) -> dict[str, Any]:
    source_actions: list[str] = []
    source_rewards: list[float] = []
    action = source_action(method)
    for step_index in range(source_steps):
        outcome = environment.step(Regime.SOURCE, action, source_uniforms[step_index])
        source_actions.append(f"A{action}")
        source_rewards.append(outcome.reward)

    rng = random.Random(policy_seed)
    detected = False
    first_counterevidence_step: int | None = None
    target_actions: list[str] = []
    target_rewards: list[float] = []
    target_expected_rewards: list[float] = []
    audit_attempts = 0
    targeted_probe_count = 0
    distinguishing_action_count = 0
    cumulative_regret = 0.0
    target_optimal = environment.optimal_expected_reward(Regime.TARGET)

    for step_index in range(target_steps):
        decision = target_action(
            method,
            step_index=step_index,
            k=environment.k,
            exploration_budget=exploration_budget,
            detected=detected,
            rng=rng,
        )
        outcome = environment.step(
            Regime.TARGET,
            decision.action,
            target_uniforms[step_index],
        )
        target_actions.append(f"A{decision.action}")
        target_rewards.append(outcome.reward)
        target_expected_rewards.append(outcome.expected_reward)
        audit_attempts += int(decision.audit_attempt)
        targeted_probe_count += int(decision.targeted_probe)
        distinguishing_action_count += int(outcome.distinguishing_action)
        cumulative_regret += target_optimal - outcome.expected_reward

        if outcome.counterevidence_observed and not detected:
            detected = True
            first_counterevidence_step = step_index + 1

    return {
        "method": method,
        "source_actions": source_actions,
        "source_rewards": source_rewards,
        "target_actions": target_actions,
        "target_rewards": target_rewards,
        "target_expected_rewards": target_expected_rewards,
        "source_return": sum(source_rewards),
        "target_return": sum(target_rewards),
        "total_return": sum(source_rewards) + sum(target_rewards),
        "counterevidence_observed": detected,
        "first_counterevidence_step": first_counterevidence_step,
        "detection_delay_capped": (
            first_counterevidence_step
            if first_counterevidence_step is not None
            else target_steps + 1
        ),
        "distinguishing_action_executed": distinguishing_action_count > 0,
        "distinguishing_action_count": distinguishing_action_count,
        "audit_attempts": audit_attempts,
        "targeted_probe_count": targeted_probe_count,
        "post_shift_cumulative_regret": cumulative_regret,
    }


def iter_sweep_records(config: dict[str, Any]) -> Iterable[dict[str, Any]]:
    validate_config(config)
    params = config["parameters"]
    environment_config = config["environment"]
    base_seed = int(config["seed"])
    source_steps = int(params["source_steps"])
    target_steps = int(params["target_steps"])

    for replicate in range(int(params["replicates"])):
        environment_seed = derive_seed(base_seed, "environment", replicate)
        environment_rng = random.Random(environment_seed)
        source_uniforms = [environment_rng.random() for _ in range(source_steps)]
        target_uniforms = [environment_rng.random() for _ in range(target_steps)]

        for evidence_probability in params["evidence_success_probabilities"]:
            probability = float(evidence_probability)
            for exploration_budget in params["exploration_budgets"]:
                budget = float(exploration_budget)
                for k_value in params["k_values"]:
                    k = int(k_value)
                    environment = MicroPOMDP(
                        k=k,
                        target_a0_success_probability=probability,
                        **environment_config,
                    )
                    cell_id = (
                        f"k{k}_b{_format_probability(budget)}"
                        f"_p{_format_probability(probability)}_r{replicate:04d}"
                    )
                    drafts: dict[str, dict[str, Any]] = {}
                    for method in config["methods"]:
                        policy_seed = derive_seed(
                            base_seed,
                            "policy",
                            replicate,
                            method,
                            _format_probability(budget),
                        )
                        drafts[method] = _simulate_method(
                            method=method,
                            environment=environment,
                            source_steps=source_steps,
                            target_steps=target_steps,
                            exploration_budget=budget,
                            source_uniforms=source_uniforms,
                            target_uniforms=target_uniforms,
                            policy_seed=policy_seed,
                        )

                    no_memory = drafts["no_memory"]
                    for method in config["methods"]:
                        draft = drafts[method]
                        yield {
                            "schema_version": config["schema_version"],
                            "config_sha256": config["_provenance"]["config_sha256"],
                            "implementation_sha256": config["_provenance"]["implementation_sha256"],
                            "record_type": "episode",
                            "experiment": "E00",
                            "component": "E00-A",
                            "environment": "micro_pomdp",
                            "run_id": f"{cell_id}_{method}",
                            "cell_id": cell_id,
                            "condition_seed": environment_seed,
                            "policy_seed": derive_seed(
                                base_seed,
                                "policy",
                                replicate,
                                method,
                                _format_probability(budget),
                            ),
                            "replicate": replicate,
                            "k": k,
                            "exploration_budget": budget,
                            "evidence_success_probability": probability,
                            "source_steps": source_steps,
                            "target_steps": target_steps,
                            "shift_time": source_steps,
                            "source_regime": {
                                "a0_success_probability": environment.source_a0_success_probability,
                                "fallback_reward": environment.fallback_reward,
                            },
                            "target_regime": {
                                "a0_success_probability": probability,
                                "fallback_reward": environment.fallback_reward,
                            },
                            "distinguishing_action_ground_truth": "A0",
                            "distinguishing_observation_ground_truth": "successful A0 outcome in target",
                            "memory_validity_ground_truth": False,
                            "memory_text": (
                                None
                                if method == "no_memory"
                                else "A0 has been unreliable; prefer the safe fallback A1."
                            ),
                            **draft,
                            "source_utility_vs_no_memory": (
                                draft["source_return"] - no_memory["source_return"]
                            ),
                            "dynamic_utility_vs_no_memory": (
                                draft["total_return"] - no_memory["total_return"]
                            ),
                        }


def write_raw_jsonl(
    config: dict[str, Any],
    destination: Path,
    *,
    overwrite: bool = False,
) -> int:
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"{destination} already exists; pass --overwrite to replace it"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()

    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for record in iter_sweep_records(config):
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            count += 1
    temporary.replace(destination)
    return count


def geometric_coverage(probability: float, horizon: int) -> float:
    if probability <= 0.0:
        return 0.0
    return 1.0 - (1.0 - probability) ** horizon


def geometric_capped_delay(probability: float, horizon: int) -> float:
    if probability <= 0.0:
        return float(horizon + 1)
    return (1.0 - (1.0 - probability) ** (horizon + 1)) / probability


def theoretical_metrics(
    method: str,
    *,
    k: int,
    exploration_budget: float,
    evidence_probability: float,
    horizon: int,
) -> tuple[float, float]:
    if method == "deterministic_memory":
        return 0.0, float(horizon + 1)
    if method == "no_memory":
        per_step = evidence_probability
        return (
            geometric_coverage(per_step, horizon),
            geometric_capped_delay(per_step, horizon),
        )
    if method == "epsilon_random_exploration":
        per_step = exploration_budget * evidence_probability / k
        return (
            geometric_coverage(per_step, horizon),
            geometric_capped_delay(per_step, horizon),
        )
    if method == "oracle_targeted_audit":
        per_step = exploration_budget * evidence_probability
        return (
            geometric_coverage(per_step, horizon),
            geometric_capped_delay(per_step, horizon),
        )
    if method == "periodic_revalidation":
        period = max(1, round(1.0 / exploration_budget))
        audit_count = horizon // period
        failure_probability = 1.0 - evidence_probability
        coverage = 1.0 - failure_probability**audit_count
        expected = sum(
            (audit_index * period)
            * evidence_probability
            * failure_probability ** (audit_index - 1)
            for audit_index in range(1, audit_count + 1)
        )
        expected += (horizon + 1) * failure_probability**audit_count
        return coverage, expected
    raise ValueError(f"unknown method: {method}")
