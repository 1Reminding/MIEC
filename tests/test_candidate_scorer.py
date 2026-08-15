from __future__ import annotations

import unittest

from agentmemory.agents.candidate_scorer import (
    normalize_log_likelihoods,
    validate_candidate_strings,
)


class CandidateScorerTest(unittest.TestCase):
    def test_normalization(self) -> None:
        probabilities = normalize_log_likelihoods(
            {"A0": -2.0, "A1": -1.0, "A2": -3.0}
        )
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertGreater(probabilities["A1"], probabilities["A0"])
        self.assertGreater(probabilities["A0"], probabilities["A2"])

    def test_normalization_is_shift_invariant(self) -> None:
        first = normalize_log_likelihoods({"A0": -2.0, "A1": -1.0})
        second = normalize_log_likelihoods({"A0": 98.0, "A1": 99.0})
        self.assertEqual(first, second)

    def test_candidates_must_be_prefix_free(self) -> None:
        with self.assertRaises(ValueError):
            validate_candidate_strings(["A", "A0"])

    def test_candidates_must_be_unique(self) -> None:
        with self.assertRaises(ValueError):
            validate_candidate_strings(["A0", "A0"])

    def test_edge_whitespace_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_candidate_strings(["A0", " A1"])


if __name__ == "__main__":
    unittest.main()
