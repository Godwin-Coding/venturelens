"""Transparent ROI scenarios, funding checks, and capped Kelly sizing.

The predictive model estimates follow-on fundraising probability.  This module keeps
all investment arithmetic deterministic and editable, as specified in the proposal.
It is decision support only and does not execute or approve investments.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    probability: float
    year5_revenue: float
    exit_value: float
    proceeds_per_dollar: float


@dataclass(frozen=True)
class SizingResult:
    expected_multiple: float
    full_kelly_fraction: float
    adjusted_fraction: float
    recommended_amount: float
    decision: str
    limiting_factor: str


def _finite_nonnegative(value: float, name: str) -> float:
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


def projected_revenue(current_revenue: float, annual_growth: float, years: int = 5) -> float:
    """Compound revenue using an editable annual growth assumption."""
    revenue = _finite_nonnegative(current_revenue, "Current revenue")
    growth = float(annual_growth)
    if not isfinite(growth) or growth <= -1:
        raise ValueError("Annual growth must be greater than -100%")
    if years < 0:
        raise ValueError("Years must be non-negative")
    return revenue * (1 + growth) ** years


def entry_ownership(investment: float, post_money_or_cap: float) -> float:
    """Ownership proxy for priced equity or assumed SAFE/note conversion cap."""
    investment = _finite_nonnegative(investment, "Investment")
    valuation = _finite_nonnegative(post_money_or_cap, "Post-money valuation or cap")
    if valuation <= 0:
        raise ValueError("Post-money valuation or cap must be greater than zero")
    return investment / valuation


def exit_ownership(entry_fraction: float, dilution_per_round: float, future_rounds: int) -> float:
    entry_fraction = float(entry_fraction)
    dilution = float(dilution_per_round)
    if not 0 <= entry_fraction <= 1:
        raise ValueError("Entry ownership must be between 0 and 1")
    if not 0 <= dilution < 1:
        raise ValueError("Dilution per round must be between 0% and 100%")
    if future_rounds < 0:
        raise ValueError("Future rounds must be non-negative")
    return entry_fraction * (1 - dilution) ** int(future_rounds)


def build_scenarios(
    followon_probability: float,
    current_revenue: float,
    valuation_or_cap: float,
    growth: dict[str, float],
    ev_sales: dict[str, float],
    dilution_per_round: float,
    future_rounds: int,
    base_split: float = 0.5,
    bear_recovery_multiple: float = 0.0,
    horizon_years: int = 5,
) -> list[ScenarioResult]:
    """Return bear/base/bull outcomes expressed per $1 invested."""
    p = float(followon_probability)
    split = float(base_split)
    if not 0 <= p <= 1:
        raise ValueError("Follow-on probability must be between 0 and 1")
    if not 0 <= split <= 1:
        raise ValueError("Base probability split must be between 0 and 1")
    recovery = _finite_nonnegative(bear_recovery_multiple, "Bear recovery multiple")

    ownership = exit_ownership(
        entry_ownership(1.0, valuation_or_cap), dilution_per_round, future_rounds
    )
    results = [ScenarioResult("Bear", 1 - p, 0.0, 0.0, recovery)]
    for name, probability in (("Base", p * split), ("Bull", p * (1 - split))):
        rate = float(growth[name.lower()])
        multiple = _finite_nonnegative(ev_sales[name.lower()], f"{name} EV/Sales multiple")
        revenue = projected_revenue(current_revenue, rate, horizon_years)
        exit_value = revenue * multiple
        results.append(ScenarioResult(name, probability, revenue, exit_value, ownership * exit_value))
    return results


def expected_multiple(scenarios: list[ScenarioResult]) -> float:
    probability_sum = sum(item.probability for item in scenarios)
    if not np.isclose(probability_sum, 1.0, atol=1e-8):
        raise ValueError("Scenario probabilities must sum to 1")
    return float(sum(item.probability * item.proceeds_per_dollar for item in scenarios))


def discrete_kelly_fraction(scenarios: list[ScenarioResult], resolution: int = 10_000) -> float:
    """Numerically maximise sum(pi * log(1 + f * (M - 1))) for 0 <= f <= 1."""
    if resolution < 100:
        raise ValueError("Kelly resolution must be at least 100")
    probabilities = np.asarray([item.probability for item in scenarios], dtype=float)
    multiples = np.asarray([item.proceeds_per_dollar for item in scenarios], dtype=float)
    if np.any(probabilities < 0) or np.any(multiples < 0):
        raise ValueError("Scenario probabilities and multiples cannot be negative")
    if not np.isclose(probabilities.sum(), 1.0, atol=1e-8):
        raise ValueError("Scenario probabilities must sum to 1")

    fractions = np.linspace(0.0, 1.0, resolution + 1)
    wealth = 1 + fractions[:, None] * (multiples[None, :] - 1)
    utility = np.full(len(fractions), -np.inf)
    valid = np.all(wealth > 0, axis=1)
    utility[valid] = np.sum(probabilities * np.log(wealth[valid]), axis=1)
    return float(fractions[int(np.argmax(utility))])


def size_investment(
    scenarios: list[ScenarioResult],
    investor_budget: float,
    round_remaining: float,
    completeness: float,
    fractional_kelly: float = 0.25,
    portfolio_cap: float = 0.05,
) -> SizingResult:
    budget = _finite_nonnegative(investor_budget, "Investor budget")
    remaining = _finite_nonnegative(round_remaining, "Remaining round capacity")
    completeness = float(completeness)
    k = float(fractional_kelly)
    cap = float(portfolio_cap)
    if not 0.5 <= completeness <= 1:
        raise ValueError("Completeness adjustment must be between 0.5 and 1")
    if not 0 <= k <= 1 or not 0 <= cap <= 1:
        raise ValueError("Fractional Kelly and portfolio cap must be between 0 and 1")

    exp_multiple = expected_multiple(scenarios)
    full_kelly = discrete_kelly_fraction(scenarios)
    adjusted = min(k * completeness * full_kelly, cap)
    unconstrained = budget * adjusted
    amount = min(unconstrained, remaining)

    if exp_multiple <= 1 or full_kelly == 0 or amount <= 0:
        return SizingResult(exp_multiple, full_kelly, 0.0, 0.0, "Pass", "Expected return is not above 1×")
    limiting = "Remaining round capacity" if remaining < unconstrained else (
        "Portfolio cap" if adjusted == cap else "Fractional Kelly and completeness"
    )
    return SizingResult(exp_multiple, full_kelly, adjusted, amount, "Review investment", limiting)


def funding_allocation_checks(
    allocations: dict[str, float], debt_warning_pct: float = 25.0,
    founder_warning_pct: float = 10.0,
) -> list[str]:
    """Validate use-of-funds percentages and return deterministic diligence warnings."""
    clean = {name: _finite_nonnegative(value, name) for name, value in allocations.items()}
    warnings: list[str] = []
    total = sum(clean.values())
    if not np.isclose(total, 100.0, atol=0.01):
        warnings.append(f"Funding allocations total {total:.1f}%; they must total 100%.")
    if clean.get("Debt repayment", 0) >= debt_warning_pct:
        warnings.append(
            f"Debt repayment is {clean['Debt repayment']:.1f}% of the raise; review whether new capital funds growth."
        )
    if clean.get("Founder compensation", 0) >= founder_warning_pct:
        warnings.append(
            f"Founder compensation is {clean['Founder compensation']:.1f}% of the raise; request supporting detail."
        )
    return warnings
