"""Policy baselines for the E00-A Micro-POMDP."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random


METHODS = (
    "no_memory",
    "deterministic_memory",
    "epsilon_random_exploration",
    "periodic_revalidation",
    "oracle_targeted_audit",
)


@dataclass(frozen=True)
class ActionDecision:
    action: int
    audit_attempt: bool = False
    targeted_probe: bool = False


def source_action(method: str) -> int:
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    return 0 if method == "no_memory" else 1


def target_action(
    method: str,
    *,
    step_index: int,
    k: int,
    exploration_budget: float,
    detected: bool,
    rng: Random,
) -> ActionDecision:
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if not 0.0 <= exploration_budget <= 1.0:
        raise ValueError("exploration_budget must be in [0, 1]")
    if detected or method == "no_memory":
        return ActionDecision(action=0)
    if method == "deterministic_memory":
        return ActionDecision(action=1)
    if method == "epsilon_random_exploration":
        if rng.random() < exploration_budget:
            action = rng.randrange(k)
            return ActionDecision(
                action=action,
                audit_attempt=True,
                targeted_probe=action == 0,
            )
        return ActionDecision(action=1)
    if method == "periodic_revalidation":
        if exploration_budget == 0.0:
            return ActionDecision(action=1)
        period = max(1, round(1.0 / exploration_budget))
        if (step_index + 1) % period == 0:
            return ActionDecision(action=0, audit_attempt=True, targeted_probe=True)
        return ActionDecision(action=1)
    if method == "oracle_targeted_audit":
        if rng.random() < exploration_budget:
            return ActionDecision(action=0, audit_attempt=True, targeted_probe=True)
        return ActionDecision(action=1)
    raise AssertionError("unreachable")
