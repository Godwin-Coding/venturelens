from __future__ import annotations

import unittest

from src.evaluation.proposal_metrics import field_level_accuracy, sizing_backtest


class ProposalMetricsTests(unittest.TestCase):
    def test_field_accuracy(self):
        result = field_level_accuracy(
            [{"employees": {"value": 5}, "security": {"value": "safe"}}],
            [{"employees": 5, "security": "equity"}],
        )
        self.assertEqual(result["accuracy"], 0.5)

    def test_sizing_backtest(self):
        result = sizing_backtest([100, 0, 50], [1, 0, 0])
        self.assertGreater(result["allocated_hit_rate"], result["equal_weight_hit_rate"])


if __name__ == "__main__":
    unittest.main()
