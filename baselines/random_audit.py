"""Budget-matched random audit selection for E00-C."""

from __future__ import annotations

import random

from agentmemory.envs.frozenlake_drift import AUDIT_CONTRACTS


def audit_due(seed: int, probability: float) -> bool:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("audit probability must be in [0, 1]")
    return random.Random(seed).random() < probability


def select_random_contract(seed: int) -> str:
    return random.Random(seed).choice(AUDIT_CONTRACTS)
