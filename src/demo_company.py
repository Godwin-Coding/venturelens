#!/usr/bin/env python3
"""
VentureLens demo: run a made-up company through the whole pipeline.

    questionnaire answers -> model probability (+ range, reasons) -> allocation checks
    -> ROI scenarios -> recommended investment

Edit COMPANY, DEAL, ALLOCATION, INVESTOR and ASSUMPTIONS below, then run from the repo root:

    python src/demo_company.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "model"))
sys.path.insert(0, str(ROOT / "src" / "roi"))
import vl_model  # noqa: E402,F401  (needed so the saved model bundle can be loaded)
from questionnaire import answers_to_row, market_features, pretty  # noqa: E402
from roi_engine import (AssumptionError, Assumptions, Deal, allocation_checks,  # noqa: E402
                        completeness_score, recommend)

# ======================================================================================
# 1. The made-up company (questionnaire answers). None = "don't know".
# ======================================================================================
COMPANY = {
    "name": "Brightloop Analytics (made up)",
    "founded_date": date(2023, 3, 1),
    "employees": 8,
    "revenue_recent_usd": 650_000,      # last financial year
    "revenue_prior_usd": 280_000,       # year before
    "net_income_recent_usd": -310_000,  # negative = loss
    "net_income_prior_usd": -190_000,
    "cash_recent_usd": 220_000,
    "total_debt_recent_usd": 60_000,
    "total_assets_recent_usd": 400_000,
    "target_amount_usd": 150_000,       # minimum raise
    "max_amount_usd": 1_200_000,        # maximum raise
    "security_type": "safe",            # equity | safe | convertible_note | debt | revenue_share | other
    "accepts_above_target": True,
    "round_close_date": date(2027, 3, 31),
    "prior_crowdfunding_rounds": 0,
    "prior_private_rounds": 1,
}

# ======================================================================================
# 2. Deal terms, funding allocation, investor
# ======================================================================================
DEAL = Deal(security_type=COMPANY["security_type"], valuation_cap=9_000_000,   # post-money cap (SAFE/note)
            post_money_valuation=None,                                         # use this for equity
            max_round_amount=COMPANY["max_amount_usd"])
ALLOCATION = {"product": 45, "hiring": 30, "marketing": 20, "founder_compensation": 5}   # % of the raise
INVESTOR_BUDGET = 100_000

# ======================================================================================
# 3. ROI assumptions (PLACEHOLDERS - the finance lead should set these)
# ======================================================================================
ASSUMPTIONS = Assumptions(
    ev_sales_multiple=4.0,        # industry EV/Sales from Damodaran (example value)
    growth_base=0.40, growth_bull=1.00,
    dilution_per_round=0.20, future_rounds=2,
    # pre-revenue companies need these instead of growth rates:
    year5_revenue_base=None, year5_revenue_bull=None,
)

# used only if FRED can't be reached (fill with current values from fred.stlouisfed.org)
MANUAL_MARKET = {"nasdaq_return_3m": 0.03, "nasdaq_return_12m": 0.15, "vix_close": 17.0,
                 "treasury_10y_yield_pct": 4.2, "fed_funds_rate_pct": 3.9}

REQUIRED_ANSWERS = ["founded_date", "employees", "revenue_recent_usd", "revenue_prior_usd",
                    "net_income_recent_usd", "net_income_prior_usd", "cash_recent_usd",
                    "total_debt_recent_usd", "total_assets_recent_usd", "target_amount_usd",
                    "max_amount_usd", "security_type", "round_close_date", "prior_private_rounds"]


def main() -> int:
    bundle_path = ROOT / "model_output" / "model_bundle.joblib"
    if not bundle_path.exists():
        print(f"Model not found at {bundle_path}. Run src/model/train_models.py first.")
        return 1
    bundle = joblib.load(bundle_path)

    today = date.today()
    row = answers_to_row(COMPANY, as_of=today)
    market, source = market_features(today, manual=MANUAL_MARKET)
    for k, v in market.items():
        row[k] = v

    print("=" * 78)
    print(f"{COMPANY['name']}   (as of {today}; market data: {source})")
    print("=" * 78)
    d = row.iloc[0]
    print(f"Stage: {d.stage_bucket.replace('_', ' ')} | age {d.company_age_months:.0f} months | "
          f"revenue growth {d.revenue_growth:+.0%} | runway {d.runway_months_proxy:.1f} months")

    # ---- model -----------------------------------------------------------------------
    pred = bundle.predict(row).iloc[0]
    p, lo, hi = float(pred["p"]), float(pred.get("p_low", pred["p"])), float(pred.get("p_high", pred["p"]))
    base_rate = bundle.metadata.get("validation_base_rate")
    print(f"\nMODEL ({bundle.metadata.get('selected')})")
    print(f"  Probability of a follow-on raise within 24 months: {p:.1%}  (range {lo:.1%} - {hi:.1%})")
    if base_rate:
        print(f"  For comparison, the average company in 2022: {base_rate:.1%}")
    print("  Main reasons (+ raises, - lowers the estimate):")
    for feat, val in bundle.explain(row, top_k=5)[0]:
        print(f"    {'+' if val > 0 else '-'} {pretty(feat):<32} {val:+.2f}")

    # ---- allocation checks and completeness ------------------------------------------
    burn = max(-(COMPANY["net_income_recent_usd"] or 0), 0)
    chk = allocation_checks(ALLOCATION, COMPANY["cash_recent_usd"] or 0, COMPANY["target_amount_usd"] or 0, burn)
    answered = sum(COMPANY.get(k) is not None for k in REQUIRED_ANSWERS)
    c = completeness_score(answered, len(REQUIRED_ANSWERS), n_flags=len(chk["flags"]))
    print("\nFUNDING ALLOCATION CHECKS")
    print("  " + ("No red flags." if not chk["flags"] else "\n  ".join("! " + f for f in chk["flags"])))
    print(f"  Inputs answered: {answered}/{len(REQUIRED_ANSWERS)}  ->  completeness score c = {c:.2f}")

    # ---- ROI and sizing ---------------------------------------------------------------
    print("\nROI AND INVESTMENT RECOMMENDATION")
    try:
        rec = recommend(p, DEAL, COMPANY["revenue_recent_usd"] or 0, INVESTOR_BUDGET, ASSUMPTIONS,
                        completeness=c, p_low=lo, p_high=hi)
    except AssumptionError as exc:
        print(f"  Cannot calculate: {exc}")
        return 1
    print("  " + rec.summary().replace("\n", "\n  "))
    print("\nNote: decision-support prototype, not financial advice. Assumptions above are editable placeholders.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
