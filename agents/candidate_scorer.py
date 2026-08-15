"""Constrained candidate scoring for E00-B."""

from __future__ import annotations

import math
from dataclasses import dataclass

from agentmemory.agents.local_llm import LocalCausalLM


@dataclass(frozen=True)
class CandidateScoreResult:
    probabilities: dict[str, float]
    sequence_log_likelihoods: dict[str, float]
    candidate_token_ids: dict[str, list[int]]
    prompt_token_count: int


def validate_candidate_strings(candidates: list[str]) -> None:
    if len(candidates) < 2:
        raise ValueError("at least two candidates are required")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate strings must be unique")
    if any(not candidate or candidate.strip() != candidate for candidate in candidates):
        raise ValueError("candidates must be non-empty and have no edge whitespace")
    for left in candidates:
        for right in candidates:
            if left != right and right.startswith(left):
                raise ValueError(
                    f"candidate strings must be prefix-free: {left!r}, {right!r}"
                )


def normalize_log_likelihoods(
    scores: dict[str, float],
) -> dict[str, float]:
    if not scores:
        raise ValueError("scores cannot be empty")
    if any(not math.isfinite(value) for value in scores.values()):
        raise ValueError("all scores must be finite")
    maximum = max(scores.values())
    weights = {
        candidate: math.exp(value - maximum)
        for candidate, value in scores.items()
    }
    denominator = sum(weights.values())
    return {
        candidate: weight / denominator
        for candidate, weight in weights.items()
    }


class CandidateScorer:
    def __init__(
        self,
        backend: LocalCausalLM,
        *,
        require_equal_token_length: bool = True,
    ) -> None:
        self.backend = backend
        self.require_equal_token_length = require_equal_token_length

    def score_messages(
        self,
        messages: list[dict[str, str]],
        candidates: list[str],
    ) -> CandidateScoreResult:
        validate_candidate_strings(candidates)
        rendered = self.backend.render_chat(messages)
        raw = self.backend.sequence_log_likelihoods(rendered, candidates)
        token_lengths = {
            len(token_ids)
            for token_ids in raw.candidate_token_ids.values()
        }
        if self.require_equal_token_length and len(token_lengths) != 1:
            raise ValueError(
                "candidate token lengths differ; use equal-length IDs or "
                "explicitly choose a length-normalization policy"
            )
        probabilities = normalize_log_likelihoods(
            raw.sequence_log_likelihoods
        )
        return CandidateScoreResult(
            probabilities=probabilities,
            sequence_log_likelihoods=raw.sequence_log_likelihoods,
            candidate_token_ids=raw.candidate_token_ids,
            prompt_token_count=raw.prompt_token_count,
        )
