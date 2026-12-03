"""
VentureLens - ROI scenario and investment sizing engine (proposal sections 3.3 to 3.5)
=====================================================================================

Deterministic: no machine learning here. It takes the model's calibrated probability of a
follow-on raise and turns it into

  * ownership at entry and at exit,
  * bear / base / bull scenarios with an investor multiple (proceeds per $1 invested),
  * a probability-weighted expected multiple,
  * a recommended investment amount using capped, scaled-down Kelly sizing,
  * funding-allocation checks that lower the confidence score.

Every assumption lives in `Assumptions` and is meant to be shown and editable in the app.
The defaults marked PLACEHOLDER are team choices to be confirmed by the finance lead, not
market facts.

Quick example:
    from roi_engine import Deal, Assumptions, recommend
    deal = Deal(security_type="safe", valuation_cap=8_000_000, max_round_amount=1_000_000)
    a = Assumptions(ev_sales_multiple=3.0)
    r = recommend(p=0.20, deal=deal, current_revenue=400_000, budget=100_000, assumptions=a,
                  completeness=0.8, p_low=0.15, p_high=0.25)
    print(r.summary())
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from scipy.optimize import minimize_scalar

EQUITY_LIKE = {"equity", "safe", "convertible_note"}


class AssumptionError(ValueError):
    """Raised when an input needed for the calculation is missing or invalid."""


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------
@dataclass
class Deal:
    """What the startup is offering."""
    security_type: str                          # equity | safe | convertible_note (debt/revenue_share unsupported)
    post_money_valuation: Optional[float] = None  # required for equity
    valuation_cap: Optional[float] = None         # required for safe / convertible_note (treated as post-money cap)
    max_round_amount: Optional[float] = None      # most the company will accept; caps the recommendation

    def entry_valuation(self) -> float:
        st = (self.security_type or "").lower()
        if st not in EQUITY_LIKE:
            raise AssumptionError(f"Security type '{self.security_type}' is not supported by the ROI model "
                                  "(MVP covers equity, SAFE and convertible notes).")
        v = self.post_money_valuation if st == "equity" else self.valuation_cap
        if v is None or v <= 0:
            need = "post-money valuation" if st == "equity" else "valuation cap"
            raise AssumptionError(f"A positive {need} is required for {st}.")
        return float(v)


@dataclass
class Assumptions:
    """Editable assumptions. PLACEHOLDER defaults must be confirmed by the team."""
    ev_sales_multiple: float                   # industry EV/Sales at exit (Damodaran); required
    horizon_years: int = 5                     # proposal: 5-year horizon
    dilution_per_round: float = 0.20           # PLACEHOLDER: share of ownership lost per future round
    future_rounds: int = 2                     # PLACEHOLDER: expected rounds before exit
    growth_base: float = 0.40                  # PLACEHOLDER: annual revenue growth, base scenario
    growth_bull: float = 0.80                  # PLACEHOLDER: annual revenue growth, bull scenario
    year5_revenue_base: Optional[float] = None  # overrides growth_base (needed for pre-revenue companies)
    year5_revenue_bull: Optional[float] = None  # overrides growth_bull
    bear_recovery_multiple: float = 0.0        # proposal: bear = no follow-on, recovers 0x by default
    base_share_of_success: float = 0.80        # proposal: w, split of success probability between base and bull
    kelly_fraction: float = 0.25               # proposal: quarter Kelly
    max_fraction_per_deal: float = 0.05        # proposal: cap 5% of budget per company

    def validate(self) -> None:
        checks = [
            (self.ev_sales_multiple > 0, "EV/Sales multiple must be positive"),
            (self.horizon_years >= 1, "horizon must be at least 1 year"),
            (0 <= self.dilution_per_round < 1, "dilution per round must be in [0, 1)"),
            (self.future_rounds >= 0, "future rounds cannot be negative"),
            (self.growth_base > -1 and self.growth_bull > -1, "growth rates must be above -100%"),
            (self.bear_recovery_multiple >= 0, "bear recovery multiple cannot be negative"),
            (0 <= self.base_share_of_success <= 1, "base share of success must be in [0, 1]"),
            (0 < self.kelly_fraction <= 1, "Kelly fraction must be in (0, 1]"),
            (0 < self.max_fraction_per_deal <= 1, "max fraction per deal must be in (0, 1]"),
        ]
        for ok, msg in checks:
            if not ok:
                raise AssumptionError(msg)


# --------------------------------------------------------------------------------------
# Section 3.3: ownership and scenarios
# --------------------------------------------------------------------------------------
def ownership_at_exit(investment: float, entry_valuation: float, dilution: float, rounds: int) -> float:
    """o_exit = (I / V_entry) * (1 - d)^n"""
    return (investment / entry_valuation) * (1 - dilution) ** rounds


def year5_revenues(current_revenue: float, a: Assumptions) -> tuple[float, float]:
    """Projected revenue at the horizon for the base and bull scenarios."""
    def one(override, growth, name):
        if override is not None:
            if override < 0:
                raise AssumptionError(f"{name} year-{a.horizon_years} revenue cannot be negative")
            return float(override)
        if current_revenue is None or current_revenue <= 0:
            raise AssumptionError(f"Pre-revenue company: enter a {name} year-{a.horizon_years} revenue "
                                  "assumption (growth from $0 is undefined).")
        return float(current_revenue) * (1 + growth) ** a.horizon_years
    return one(a.year5_revenue_base, a.growth_base, "base"), one(a.year5_revenue_bull, a.growth_bull, "bull")


@dataclass
class Scenario:
    name: str
    weight: float          # probability of the scenario
    exit_value: float      # company value at exit (USD); bear uses the recovery multiple instead
    multiple: float        # investor proceeds per $1 invested


def scenario_weights(p: float, w: float) -> dict[str, float]:
    """Bear = 1 - p, base = p * w, bull = p * (1 - w)."""
    if not 0 <= p <= 1:
        raise AssumptionError("probability must be in [0, 1]")
    return {"bear": 1 - p, "base": p * w, "bull": p * (1 - w)}


def build_scenarios(p: float, deal: Deal, current_revenue: float, a: Assumptions) -> list[Scenario]:
    a.validate()
    v_entry = deal.entry_valuation()
    rev_base, rev_bull = year5_revenues(current_revenue, a)
    keep = (1 - a.dilution_per_round) ** a.future_rounds      # share of entry ownership left at exit
    w = scenario_weights(p, a.base_share_of_success)
    out = [Scenario("bear", w["bear"], 0.0, a.bear_recovery_multiple)]
    for name, rev in (("base", rev_base), ("bull", rev_bull)):
        exit_value = rev * a.ev_sales_multiple
        # proceeds / I = o_exit * exit_value / I = keep * exit_value / V_entry  (I cancels out)
        out.append(Scenario(name, w[name], exit_value, keep * exit_value / v_entry))
    return out


def expected_multiple(scenarios: list[Scenario]) -> float:
    return sum(s.weight * s.multiple for s in scenarios)


# --------------------------------------------------------------------------------------
# Section 3.4: Kelly sizing
# --------------------------------------------------------------------------------------
def kelly_growth(f: float, scenarios: list[Scenario]) -> float:
    """Expected log growth of the whole budget when a fraction f is invested."""
    total = 0.0
    for s in scenarios:
        if s.weight == 0:
            continue
        wealth = 1 + f * (s.multiple - 1)
        if wealth <= 0:
            return -math.inf
        total += s.weight * math.log(wealth)
    return total


def kelly_optimal_fraction(scenarios: list[Scenario]) -> float:
    """f* = argmax_{0 <= f <= 1} sum_s pi_s log(1 + f (M_s - 1)).

    The derivative at f = 0 equals E[M] - 1, so if the expected multiple is at most 1 the
    optimum is f* = 0 (do not invest). Otherwise the objective is concave and has a single
    maximum, found with a bounded scalar search."""
    if expected_multiple(scenarios) <= 1:
        return 0.0
    # if a scenario loses everything, f must stay below 1 to keep log wealth finite
    upper = 1.0 - 1e-9 if any(s.weight > 0 and s.multiple == 0 for s in scenarios) else 1.0
    res = minimize_scalar(lambda f: -kelly_growth(f, scenarios), bounds=(0.0, upper),
                          method="bounded", options={"xatol": 1e-10})
    f_opt = float(min(max(res.x, 0.0), upper))  # type: ignore[union-attr]
    # the optimum can sit exactly on the upper bound when every scenario gains
    return upper if kelly_growth(upper, scenarios) > kelly_growth(f_opt, scenarios) else f_opt


# --------------------------------------------------------------------------------------
# Section 3.5: funding allocation checks and the completeness score
# --------------------------------------------------------------------------------------
@dataclass
class AllocationCheckConfig:
    """PLACEHOLDER thresholds for red flags; team choices, editable."""
    min_runway_months: float = 12.0
    max_debt_repayment_pct: float = 25.0
    max_founder_compensation_pct: float = 20.0
    sum_tolerance_pct: float = 1.0


def allocation_checks(allocation: dict[str, float], cash: float, raise_amount: float,
                      annual_net_burn: float, cfg: AllocationCheckConfig | None = None) -> dict:
    """allocation: spending category -> percent of the raise, e.g.
    {"product": 40, "hiring": 30, "marketing": 20, "debt_repayment": 5, "founder_compensation": 5}"""
    cfg = cfg or AllocationCheckConfig()
    flags: list[str] = []
    total = sum(allocation.values()) if allocation else 0.0
    if abs(total - 100) > cfg.sum_tolerance_pct:
        flags.append(f"Allocation sums to {total:.0f}%, not 100%.")
    if any(v < 0 for v in allocation.values()):
        flags.append("Allocation has a negative percentage.")
    runway = None
    if annual_net_burn and annual_net_burn > 0:
        runway = (max(cash, 0) + max(raise_amount, 0)) / (annual_net_burn / 12)
        if runway < cfg.min_runway_months:
            flags.append(f"Cash plus this raise covers about {runway:.0f} months at last year's burn "
                         f"(below {cfg.min_runway_months:.0f}).")
    debt = allocation.get("debt_repayment", 0.0)
    if debt > cfg.max_debt_repayment_pct:
        flags.append(f"{debt:.0f}% of the raise repays debt (above {cfg.max_debt_repayment_pct:.0f}%).")
    comp = allocation.get("founder_compensation", 0.0)
    if comp > cfg.max_founder_compensation_pct:
        flags.append(f"{comp:.0f}% of the raise goes to founder compensation "
                     f"(above {cfg.max_founder_compensation_pct:.0f}%).")
    return {"runway_months": runway, "flags": flags, "allocation_total_pct": total}


def completeness_score(answered: int, required: int, n_flags: int = 0, n_unverified: int = 0,
                       flag_penalty: float = 0.10, unverified_penalty: float = 0.05) -> float:
    """c in [0.5, 1]: starts from the share of required fields answered, minus penalties for
    allocation red flags and fields the deck could not verify. Never below 0.5 (proposal 3.4)."""
    if required <= 0:
        raise AssumptionError("required must be positive")
    base = 0.5 + 0.5 * min(max(answered, 0), required) / required
    return max(0.5, min(1.0, base - flag_penalty * n_flags - unverified_penalty * n_unverified))


# --------------------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------------------
@dataclass
class Recommendation:
    decision: str                       # "invest" or "pass"
    amount: float                       # recommended dollars
    fraction_of_budget: float
    kelly_f_star: float                 # unscaled Kelly fraction
    expected_multiple: float
    ownership_entry_per_dollar: float   # ownership bought per $1 (1 / V_entry)
    scenarios: list[Scenario]
    completeness: float
    reasons: list[str] = field(default_factory=list)
    sensitivity: dict = field(default_factory=dict)   # results at the probability range ends

    def summary(self) -> str:
        lines = [f"Decision: {self.decision.upper()}  |  recommended ${self.amount:,.0f} "
                 f"({self.fraction_of_budget:.2%} of budget)",
                 f"Expected multiple: {self.expected_multiple:.2f}x  |  Kelly f*: {self.kelly_f_star:.2%}  |  "
                 f"completeness c: {self.completeness:.2f}"]
        for s in self.scenarios:
            lines.append(f"  {s.name:<4}  weight {s.weight:6.1%}  exit ${s.exit_value:,.0f}  -> {s.multiple:.2f}x")
        for k, v in self.sensitivity.items():
            lines.append(f"  if p = {v['p']:.1%} ({k}): expected {v['expected_multiple']:.2f}x, "
                         f"recommend ${v['amount']:,.0f}")
        lines += [f"  note: {r}" for r in self.reasons]
        return "\n".join(lines)


def _size(scenarios, budget, a: Assumptions, completeness, deal: Deal):
    f_star = kelly_optimal_fraction(scenarios)
    e_m = expected_multiple(scenarios)
    reasons = []
    if e_m <= 1:
        return 0.0, 0.0, f_star, e_m, [f"Expected multiple {e_m:.2f}x is not above 1x: pass."]
    frac = min(a.kelly_fraction * completeness * f_star, a.max_fraction_per_deal)
    if frac == a.max_fraction_per_deal:
        reasons.append(f"Capped at the {a.max_fraction_per_deal:.0%} per-company limit.")
    amount = frac * budget
    if deal.max_round_amount is not None and amount > deal.max_round_amount:
        amount = float(deal.max_round_amount)
        frac = amount / budget
        reasons.append("Capped at the round's maximum amount.")
    return frac, amount, f_star, e_m, reasons


def recommend(p: float, deal: Deal, current_revenue: float, budget: float, assumptions: Assumptions,
              completeness: float = 1.0, p_low: float | None = None, p_high: float | None = None) -> Recommendation:
    """Full calculation: scenarios -> expected multiple -> capped Kelly amount (+ sensitivity)."""
    if budget <= 0:
        raise AssumptionError("budget must be positive")
    if not 0.5 <= completeness <= 1.0:
        raise AssumptionError("completeness must be in [0.5, 1]")
    scen = build_scenarios(p, deal, current_revenue, assumptions)
    frac, amount, f_star, e_m, reasons = _size(scen, budget, assumptions, completeness, deal)
    sens = {}
    for label, pp in (("low", p_low), ("high", p_high)):
        if pp is not None:
            s2 = build_scenarios(pp, deal, current_revenue, assumptions)
            _, amt2, _, em2, _ = _size(s2, budget, assumptions, completeness, deal)
            sens[label] = {"p": pp, "expected_multiple": em2, "amount": amt2}
    return Recommendation(decision="invest" if amount > 0 else "pass", amount=amount, fraction_of_budget=frac,
                          kelly_f_star=f_star, expected_multiple=e_m,
                          ownership_entry_per_dollar=1 / deal.entry_valuation(), scenarios=scen,
                          completeness=completeness, reasons=reasons, sensitivity=sens)
