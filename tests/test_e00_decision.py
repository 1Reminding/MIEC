from __future__ import annotations

import unittest

from agentmemory.scripts.finalize_e00 import determine_decision


class E00DecisionTest(unittest.TestCase):
    def test_all_gates_produce_go(self) -> None:
        decision, reasons = determine_decision(
            True, True, True, True, forced_behavior_improves=True
        )
        self.assertEqual(decision, "GO")
        self.assertEqual(reasons, [])

    def test_failed_forced_behavior_is_predeclared_no_go(self) -> None:
        decision, reasons = determine_decision(
            True, True, False, True, forced_behavior_improves=False
        )
        self.assertEqual(decision, "NO-GO / REDIRECT")
        self.assertIn("NO-GO criterion 3", reasons[0])

    def test_small_acquisition_gap_can_be_conditional(self) -> None:
        decision, _ = determine_decision(
            True, True, False, True, forced_behavior_improves=True
        )
        self.assertEqual(decision, "CONDITIONAL GO")


if __name__ == "__main__":
    unittest.main()
