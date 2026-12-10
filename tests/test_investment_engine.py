from __future__ import annotations

import unittest

from src.finance.investment_engine import (
    build_scenarios,
    discrete_kelly_fraction,
    expected_multiple,
    funding_allocation_checks,
    size_investment,
)


class InvestmentEngineTests(unittest.TestCase):
    def scenarios(self):
        return build_scenarios(
            followon_probability=0.4,
            current_revenue=1_000_000,
            valuation_or_cap=5_000_000,
            growth={"base": 0.20, "bull": 0.40},
            ev_sales={"base": 4.0, "bull": 6.0},
            dilution_per_round=0.10,
            future_rounds=2,
            base_split=0.5,
        )

    def test_scenario_probabilities_and_expected_multiple(self):
        scenarios = self.scenarios()
        self.assertAlmostEqual(sum(item.probability for item in scenarios), 1.0)
        self.assertGreater(expected_multiple(scenarios), 1.0)
        self.assertEqual(scenarios[0].proceeds_per_dollar, 0.0)

    def test_kelly_and_caps(self):
        scenarios = self.scenarios()
        full = discrete_kelly_fraction(scenarios)
        self.assertGreater(full, 0)
        result = size_investment(
            scenarios, investor_budget=100_000, round_remaining=2_000,
            completeness=0.8, fractional_kelly=0.25, portfolio_cap=0.05,
        )
        self.assertEqual(result.recommended_amount, 2_000)
        self.assertEqual(result.limiting_factor, "Remaining round capacity")

    def test_funding_allocation_warnings(self):
        warnings = funding_allocation_checks({
            "Product": 30, "Hiring": 20, "Marketing": 10, "Operations": 5,
            "Debt repayment": 30, "Founder compensation": 10, "Other": 0,
        })
        self.assertTrue(any("105.0%" in warning for warning in warnings))
        self.assertTrue(any("Debt repayment" in warning for warning in warnings))
        self.assertTrue(any("Founder compensation" in warning for warning in warnings))


if __name__ == "__main__":
    unittest.main()
