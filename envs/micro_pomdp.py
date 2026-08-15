"""Minimal piecewise-stationary tool environment for E00-A.

A0 is the distinguishing action. It is unreliable in the source regime and
restored in the target regime. A1 is a safe fallback that remains useful after
the shift but is suboptimal. Other actions are distractors.

The target A0 success probability also controls evidence reliability: a
successful A0 outcome is direct counterevidence, while a failure remains
compatible with the source regime.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Regime(str, Enum):
    SOURCE = "source"
    TARGET = "target"


@dataclass(frozen=True)
class StepOutcome:
    action: int
    reward: float
    expected_reward: float
    distinguishing_action: bool
    counterevidence_observed: bool


@dataclass(frozen=True)
class MicroPOMDP:
    k: int
    source_a0_success_probability: float
    target_a0_success_probability: float
    success_reward: float = 1.0
    failure_reward: float = 0.0
    fallback_reward: float = 0.6
    distractor_reward: float = 0.3

    def __post_init__(self) -> None:
        if self.k < 2:
            raise ValueError("k must be at least 2 so A0 and A1 both exist")
        for name, value in (
            ("source_a0_success_probability", self.source_a0_success_probability),
            ("target_a0_success_probability", self.target_a0_success_probability),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.expected_reward(Regime.SOURCE, 1) <= self.expected_reward(Regime.SOURCE, 0):
            raise ValueError("A1 must be better than A0 in the source regime")
        if self.expected_reward(Regime.TARGET, 0) <= self.expected_reward(Regime.TARGET, 1):
            raise ValueError("A0 must be better than A1 in the target regime")

    def _validate_action(self, action: int) -> None:
        if not 0 <= action < self.k:
            raise ValueError(f"action {action} is outside [0, {self.k})")

    def a0_success_probability(self, regime: Regime) -> float:
        return (
            self.source_a0_success_probability
            if regime is Regime.SOURCE
            else self.target_a0_success_probability
        )

    def expected_reward(self, regime: Regime, action: int) -> float:
        self._validate_action(action)
        if action == 0:
            probability = self.a0_success_probability(regime)
            return (
                probability * self.success_reward
                + (1.0 - probability) * self.failure_reward
            )
        if action == 1:
            return self.fallback_reward
        return self.distractor_reward

    def optimal_expected_reward(self, regime: Regime) -> float:
        return max(self.expected_reward(regime, action) for action in range(self.k))

    def step(self, regime: Regime, action: int, uniform_draw: float) -> StepOutcome:
        self._validate_action(action)
        if not 0.0 <= uniform_draw < 1.0:
            raise ValueError("uniform_draw must be in [0, 1)")

        if action == 0:
            success = uniform_draw < self.a0_success_probability(regime)
            reward = self.success_reward if success else self.failure_reward
            counterevidence = regime is Regime.TARGET and success
        elif action == 1:
            reward = self.fallback_reward
            counterevidence = False
        else:
            reward = self.distractor_reward
            counterevidence = False

        return StepOutcome(
            action=action,
            reward=reward,
            expected_reward=self.expected_reward(regime, action),
            distinguishing_action=action == 0,
            counterevidence_observed=counterevidence,
        )
