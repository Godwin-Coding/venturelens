"""Tests for src/roi/roi_engine.py.  Run from the repo root:  python -m pytest tests -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "roi"))
from roi_engine import (AssumptionError, Assumptions, Deal, Scenario, allocation_checks,  # noqa: E402
                        build_scenarios, completeness_score, expected_multiple, kelly_growth,
                        kelly_optimal_fraction, ownership_at_exit, recommend, scenario_weights)


def brute_force_kelly(scen, n=200_001):
    """Independent check: evaluate the log-growth objective on a fine grid."""
    upper = 1 - 1e-9 if any(s.weight > 0 and s.multiple == 0 for s in scen) else 1.0
    fs = np.linspace(0, upper, n)
    vals = np.zeros_like(fs)
    for s in scen:
        if s.weight > 0:
            vals += s.weight * np.log(1 + fs * (s.multiple - 1))
    return float(fs[np.argmax(vals)])


# ---- the worked example used in the proposal discussion --------------------------------
def worked_example():
    w = scenario_weights(0.30, 0.80)                    # bear 0.70, base 0.24, bull 0.06
    return [Scenario("bear", w["bear"], 0, 0.0), Scenario("base", w["base"], 0, 3.0),
            Scenario("bull", w["bull"], 0, 10.0)]


def test_worked_example_weights_and_expected_multiple():
    scen = worked_example()
    assert [round(s.weight, 10) for s in scen] == [0.70, 0.24, 0.06]
    assert expected_multiple(scen) == pytest.approx(1.32)


def test_worked_example_kelly_about_7_percent_and_recommendation_1_4_percent():
    scen = worked_example()
    f = kelly_optimal_fraction(scen)
    assert f == pytest.approx(brute_force_kelly(scen), abs=1e-4)
    assert 0.065 < f < 0.075
    assert 0.25 * 0.8 * f == pytest.approx(0.014, abs=0.001)   # quarter Kelly x completeness 0.8


@pytest.mark.parametrize("seed", range(25))
def test_kelly_matches_brute_force_on_random_scenarios(seed):
    rng = np.random.default_rng(seed)
    w = rng.dirichlet([1, 1, 1])
    m = [0.0, rng.uniform(0.5, 6), rng.uniform(2, 40)]
    scen = [Scenario(n, float(wi), 0, float(mi)) for n, wi, mi in zip(["bear", "base", "bull"], w, m)]
    f = kelly_optimal_fraction(scen)
    if expected_multiple(scen) <= 1:
        assert f == 0.0
    else:
        bf = brute_force_kelly(scen)
        # compare objective values (robust when the optimum is flat)
        assert kelly_growth(f, scen) >= kelly_growth(bf, scen) - 1e-9


def test_no_edge_means_pass():
    scen = [Scenario("bear", 0.9, 0, 0.0), Scenario("base", 0.1, 0, 5.0)]   # E[M] = 0.5
    assert kelly_optimal_fraction(scen) == 0.0


def test_all_scenarios_gain_gives_full_kelly():
    scen = [Scenario("a", 0.5, 0, 1.2), Scenario("b", 0.5, 0, 2.0)]
    assert kelly_optimal_fraction(scen) == pytest.approx(1.0)


# ---- ownership and scenarios -------------------------------------------------------------
def test_ownership_example_from_proposal_explainer():
    # $10k at $5M post-money, two rounds of 20% dilution -> 0.128%
    assert ownership_at_exit(10_000, 5_000_000, 0.20, 2) == pytest.approx(0.00128)


def test_multiple_matches_explainer_6_4x():
    # exit $50M with 0.128% -> $64k on $10k -> 6.4x. Revenue $10M x EV/Sales 5 = $50M.
    a = Assumptions(ev_sales_multiple=5.0, dilution_per_round=0.20, future_rounds=2,
                    year5_revenue_base=10_000_000, year5_revenue_bull=10_000_000)
    scen = build_scenarios(0.3, Deal("equity", post_money_valuation=5_000_000), 0, a)
    base = next(s for s in scen if s.name == "base")
    assert base.exit_value == pytest.approx(50_000_000)
    assert base.multiple == pytest.approx(6.4)


def test_growth_projection_when_revenue_positive():
    a = Assumptions(ev_sales_multiple=2.0, growth_base=0.5, growth_bull=1.0, horizon_years=5)
    scen = build_scenarios(0.2, Deal("safe", valuation_cap=10_000_000), 100_000, a)
    base, bull = scen[1], scen[2]
    assert base.exit_value == pytest.approx(100_000 * 1.5 ** 5 * 2)
    assert bull.exit_value == pytest.approx(100_000 * 2.0 ** 5 * 2)
    assert sum(s.weight for s in scen) == pytest.approx(1.0)


def test_pre_revenue_requires_explicit_year5_revenue():
    a = Assumptions(ev_sales_multiple=3.0)
    with pytest.raises(AssumptionError, match="Pre-revenue"):
        build_scenarios(0.2, Deal("equity", post_money_valuation=4e6), 0, a)
    a2 = Assumptions(ev_sales_multiple=3.0, year5_revenue_base=2e6, year5_revenue_bull=15e6)
    assert len(build_scenarios(0.2, Deal("equity", post_money_valuation=4e6), 0, a2)) == 3


def test_security_types():
    a = Assumptions(ev_sales_multiple=3.0)
    with pytest.raises(AssumptionError, match="not supported"):
        build_scenarios(0.2, Deal("debt"), 1e5, a)
    with pytest.raises(AssumptionError, match="valuation cap"):
        build_scenarios(0.2, Deal("safe"), 1e5, a)
    with pytest.raises(AssumptionError, match="post-money"):
        build_scenarios(0.2, Deal("equity"), 1e5, a)


def test_invalid_assumptions_rejected():
    with pytest.raises(AssumptionError):
        build_scenarios(0.2, Deal("safe", valuation_cap=1e7), 1e5, Assumptions(ev_sales_multiple=3, dilution_per_round=1.2))
    with pytest.raises(AssumptionError):
        scenario_weights(1.5, 0.8)


# ---- recommendation ----------------------------------------------------------------------
def deal_and_assumptions():
    return (Deal("safe", valuation_cap=8_000_000, max_round_amount=1_000_000),
            Assumptions(ev_sales_multiple=3.0, year5_revenue_base=6e6, year5_revenue_bull=40e6))


def test_recommendation_formula_and_caps():
    deal, a = deal_and_assumptions()
    r = recommend(0.4, deal, 0, budget=100_000, assumptions=a, completeness=0.8)   # E[M] about 1.23x
    expected_frac = min(0.25 * 0.8 * r.kelly_f_star, 0.05)
    assert r.fraction_of_budget == pytest.approx(expected_frac)
    assert r.amount == pytest.approx(expected_frac * 100_000)
    assert r.decision == "invest"


def test_per_company_cap_binds():
    deal, a = deal_and_assumptions()
    a.max_fraction_per_deal = 0.001
    r = recommend(0.6, deal, 0, budget=100_000, assumptions=a)
    assert r.fraction_of_budget == pytest.approx(0.001)
    assert any("per-company" in x for x in r.reasons)


def test_round_maximum_binds():
    deal, a = deal_and_assumptions()
    deal.max_round_amount = 500
    r = recommend(0.6, deal, 0, budget=10_000_000, assumptions=a)
    assert r.amount == 500
    assert any("round's maximum" in x for x in r.reasons)


def test_pass_when_expected_multiple_below_one():
    deal = Deal("equity", post_money_valuation=50_000_000)
    a = Assumptions(ev_sales_multiple=1.0, year5_revenue_base=1e6, year5_revenue_bull=2e6)
    r = recommend(0.2, deal, 0, budget=100_000, assumptions=a)
    assert r.decision == "pass" and r.amount == 0


def test_sensitivity_is_monotonic_in_probability():
    deal, a = deal_and_assumptions()
    r = recommend(0.4, deal, 0, budget=100_000, assumptions=a, p_low=0.35, p_high=0.5)
    assert 0 < r.sensitivity["low"]["amount"] < r.amount < r.sensitivity["high"]["amount"]
    assert r.sensitivity["low"]["expected_multiple"] < r.expected_multiple < r.sensitivity["high"]["expected_multiple"]


def test_low_probability_same_deal_is_a_pass():
    deal, a = deal_and_assumptions()
    r = recommend(0.2, deal, 0, budget=100_000, assumptions=a)      # E[M] about 0.61x
    assert r.decision == "pass" and r.expected_multiple == pytest.approx(0.8 * 0 + 0.16 * 1.44 + 0.04 * 9.6)


def test_completeness_bounds_checked():
    deal, a = deal_and_assumptions()
    with pytest.raises(AssumptionError):
        recommend(0.2, deal, 0, budget=100_000, assumptions=a, completeness=0.3)


# ---- allocation checks and completeness --------------------------------------------------
def test_allocation_checks_flags():
    alloc = {"product": 30, "hiring": 20, "marketing": 10, "debt_repayment": 30, "founder_compensation": 25}
    out = allocation_checks(alloc, cash=10_000, raise_amount=50_000, annual_net_burn=240_000)
    text = " ".join(out["flags"])
    assert "sums to 115%" in text and "repays debt" in text and "founder compensation" in text
    assert out["runway_months"] == pytest.approx(3.0)
    assert "3 months" in text


def test_allocation_clean_case_has_no_flags():
    alloc = {"product": 50, "hiring": 30, "marketing": 20}
    out = allocation_checks(alloc, cash=200_000, raise_amount=500_000, annual_net_burn=300_000)
    assert out["flags"] == [] and out["runway_months"] == pytest.approx(28.0)


def test_completeness_score():
    assert completeness_score(14, 14) == 1.0
    assert completeness_score(7, 14) == pytest.approx(0.75)
    assert completeness_score(14, 14, n_flags=2) == pytest.approx(0.8)
    assert completeness_score(0, 14, n_flags=5) == 0.5          # floor
    assert not math.isnan(completeness_score(3, 14, n_unverified=2))
