"""
Turn questionnaire answers into the exact feature row the model was trained on.

The derived fields below copy the definitions in src/data/build_dataset.py, so a company
typed into the app is described the same way as the SEC companies the model learned from.
Used by src/demo_company.py now and by the Streamlit app later.
"""
from __future__ import annotations

from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

SECURITY_TYPES = ["equity", "safe", "convertible_note", "debt", "revenue_share", "other"]

# market series: FRED id -> (feature, max staleness in days); same as build_dataset.py
FRED_SERIES = {"NASDAQCOM": ("nasdaq_close", 10), "VIXCLS": ("vix_close", 10),
               "DGS10": ("treasury_10y_yield_pct", 10), "FEDFUNDS": ("fed_funds_rate_pct", 45)}
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def _num(x) -> float:
    return np.nan if x is None else float(x)


def answers_to_row(a: dict[str, Any], as_of: Optional[date] = None) -> pd.DataFrame:
    """a: questionnaire answers (see EXAMPLE in demo_company.py). Missing answers may be None.
    as_of: the prediction date, playing the role of the Form C filing date (default: today)."""
    as_of = as_of or date.today()
    rev, rev_prior = _num(a.get("revenue_recent_usd")), _num(a.get("revenue_prior_usd"))
    ni = _num(a.get("net_income_recent_usd"))
    cash, debt, assets = _num(a.get("cash_recent_usd")), _num(a.get("total_debt_recent_usd")), _num(a.get("total_assets_recent_usd"))
    target, maximum = _num(a.get("target_amount_usd")), _num(a.get("max_amount_usd"))

    founded = a.get("founded_date")
    age = round((as_of - founded).days / 30.4375, 1) if founded and founded <= as_of else np.nan
    close = a.get("round_close_date")
    campaign = (close - as_of).days if close else np.nan

    burn = max(-ni, 0.0) if not np.isnan(ni) else np.nan
    runway = (round(((0.0 if np.isnan(cash) else cash) + target) / (burn / 12), 1)
              if burn == burn and burn > 0 and not np.isnan(target) else np.nan)
    recent_fin = [rev, ni, cash, debt, assets]   # the questionnaire subset of build_dataset's 9 fields
    stage = ("unknown" if np.isnan(rev) else "pre_revenue" if rev <= 0
             else "early_revenue" if rev < 1_000_000 else "scaling_revenue")

    row = {
        "company_age_months": age,
        "employees": _num(a.get("employees")),
        "revenue_recent_usd": rev, "revenue_prior_usd": rev_prior,
        "net_income_recent_usd": ni, "net_income_prior_usd": _num(a.get("net_income_prior_usd")),
        "cash_recent_usd": cash, "total_debt_recent_usd": debt, "total_assets_recent_usd": assets,
        "target_amount_usd": target, "max_amount_usd": maximum,
        "revenue_growth": (rev - rev_prior) / rev_prior if rev_prior == rev_prior and rev_prior > 0 else np.nan,
        "runway_months_proxy": runway,
        "debt_to_assets_recent": debt / assets if assets == assets and assets > 0 and debt == debt else np.nan,
        "max_to_target_ratio": maximum / target if target == target and target > 0 else np.nan,
        "campaign_length_days": campaign,
        "prior_regcf_offerings": int(a.get("prior_crowdfunding_rounds") or 0),
        "prior_formd_raises": int(a.get("prior_private_rounds") or 0),
        "oversubscription_accepted": 1 if a.get("accepts_above_target", True) else 0,
        "no_operating_history": int(all(np.isnan(v) or v == 0 for v in recent_fin)),
        "security_type": a.get("security_type", "other") if a.get("security_type") in SECURITY_TYPES else "other",
        "stage_bucket": stage,
    }
    return pd.DataFrame([row])


def _fetch_fred_series(session, sid: str, timeout: tuple[int, int]) -> pd.DataFrame:
    r = session.get(FRED_CSV_URL.format(series=sid), timeout=timeout)
    r.raise_for_status()
    if "<html" in r.text[:500].lower():
        raise ValueError("FRED returned a web page instead of CSV data (maintenance or block page)")
    df = pd.read_csv(StringIO(r.text))
    if df.shape[1] < 2:
        raise ValueError(f"unexpected CSV layout: columns {list(df.columns)}")
    df = df.iloc[:, :2]
    df.columns = ["date", "value"]
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Accepts both layouts: FRED's own (observation_date, SERIES_ID) and ours (date, value)."""
    if df.shape[1] < 2:
        raise ValueError(f"unexpected FRED file layout: columns {list(df.columns)}")
    out = pd.DataFrame({"date": pd.to_datetime(df.iloc[:, 0], errors="coerce"),
                        "value": pd.to_numeric(df.iloc[:, 1], errors="coerce")})
    return out.dropna()


def _features_from(series: dict[str, pd.DataFrame], as_of: date) -> dict:
    def asof(sid, d, max_stale):
        s = series[sid]
        before = s.loc[s["date"] <= pd.Timestamp(d)]
        if before.empty:
            return np.nan
        last_date, last_value = before.iloc[-1]["date"], before.iloc[-1]["value"]
        if (pd.Timestamp(d) - pd.Timestamp(last_date)).days > max_stale:
            return np.nan
        return float(last_value)

    nq = asof("NASDAQCOM", as_of, 10)
    return {
        "nasdaq_return_3m": nq / asof("NASDAQCOM", as_of - timedelta(days=91), 10) - 1,
        "nasdaq_return_12m": nq / asof("NASDAQCOM", as_of - timedelta(days=365), 10) - 1,
        "vix_close": asof("VIXCLS", as_of, 10),
        "treasury_10y_yield_pct": asof("DGS10", as_of, 10),
        "fed_funds_rate_pct": asof("FEDFUNDS", as_of, 45),
    }


def market_features(as_of: Optional[date] = None, manual: Optional[dict] = None,
                    cache_dirs: tuple[str, ...] = ("data_cache/fred_live", "data_cache/fred"),
                    timeout: tuple[int, int] = (10, 30), retries: int = 2) -> tuple[dict, str]:
    """Market context as of a date, from the best available source:

      1. live FRED download (2 retries with backoff, 30 s read timeout); saved to data_cache/fred_live/
      2. the most recent FRED files already on disk (from an earlier live run or build_dataset.py),
         using their latest date if that is before `as_of`
      3. the `manual` values

    Returns (features, description of the source used, including the error if live download failed)."""
    as_of = as_of or date.today()
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    # Keep requests' default User-Agent: FRED drops connections that send a custom or
    # browser-like one (diagnosed with tools/check_fred.py).
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=retries, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"], respect_retry_after_header=True)))

    errors, live = [], {}
    for sid in FRED_SERIES:
        try:
            live[sid] = _clean(_fetch_fred_series(session, sid, timeout))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{sid}: {type(exc).__name__}: {str(exc)[:160]}")
            break                      # same cause for all series; don't wait four times
    if len(live) == len(FRED_SERIES):
        save_dir = Path(cache_dirs[0])
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
            for sid, df in live.items():
                df.to_csv(save_dir / f"{sid}.csv", index=False)
        except OSError:
            pass                       # caching is optional
        return _features_from(live, as_of), f"FRED live download, as of {as_of}"

    reason = errors[0] if errors else "unknown error"
    # fallback 2: FRED files already on disk
    for d in cache_dirs:
        folder = Path(d)
        if all((folder / f"{sid}.csv").exists() for sid in FRED_SERIES):
            cached = {sid: _clean(pd.read_csv(folder / f"{sid}.csv")) for sid in FRED_SERIES}
            # date the lookup by the daily NASDAQ series; monthly fed funds has its own 45-day allowance
            latest = pd.to_datetime(cached["NASDAQCOM"]["date"]).max().date()
            use = min(as_of, latest)
            return (_features_from(cached, use),
                    f"cached FRED files in {folder} (data up to {latest}); live download failed - {reason}")
    # fallback 3: manual values
    if manual is None:
        raise RuntimeError(f"Could not get FRED data ({reason}) and no manual market values given")
    return dict(manual), f"manual values; live download failed - {reason}"


PRETTY = {
    "company_age_months": "Company age", "employees": "Employees", "revenue_recent_usd": "Revenue (last year)",
    "revenue_prior_usd": "Revenue (year before)", "net_income_recent_usd": "Net income (last year)",
    "net_income_prior_usd": "Net income (year before)", "cash_recent_usd": "Cash", "total_debt_recent_usd": "Total debt",
    "total_assets_recent_usd": "Total assets", "target_amount_usd": "Minimum raise", "max_amount_usd": "Maximum raise",
    "revenue_growth": "Revenue growth", "runway_months_proxy": "Runway", "debt_to_assets_recent": "Debt to assets",
    "max_to_target_ratio": "Max / min raise", "campaign_length_days": "Round length",
    "prior_regcf_offerings": "Earlier crowdfunding rounds", "prior_formd_raises": "Earlier private rounds",
    "oversubscription_accepted": "Accepts above target", "no_operating_history": "No operating history",
    "nasdaq_return_3m": "NASDAQ 3-month return", "nasdaq_return_12m": "NASDAQ 12-month return",
    "vix_close": "Market volatility (VIX)", "treasury_10y_yield_pct": "10-year Treasury yield",
    "fed_funds_rate_pct": "Fed funds rate",
}


def pretty(feature: str) -> str:
    """Human-readable name for a model feature, incl. one-hot and missing-flag columns."""
    if "=" in feature:
        col, val = feature.split("=", 1)
        return f"{'Security' if col == 'security_type' else 'Stage'}: {val.replace('_', ' ')}"
    if feature.endswith("_missing"):
        return PRETTY.get(feature[:-8], feature[:-8]) + " not available"
    return PRETTY.get(feature, feature)
