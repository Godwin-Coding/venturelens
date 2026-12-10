"""Live FRED market context used by the deployed questionnaire."""
from __future__ import annotations

from io import StringIO

import pandas as pd
import requests


FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def _series(series: str, timeout: int = 20) -> pd.Series:
    response = requests.get(FRED_CSV.format(series=series), timeout=timeout)
    response.raise_for_status()
    frame = pd.read_csv(StringIO(response.text))
    dates = pd.to_datetime(frame.iloc[:, 0], errors="coerce")
    values = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
    index = pd.DatetimeIndex(dates.to_numpy(dtype="datetime64[ns]"))
    result = pd.Series(values.to_numpy(), index=index).dropna().sort_index()
    if result.empty:
        raise RuntimeError(f"FRED returned no usable observations for {series}")
    return result


def latest_market_context() -> dict[str, float | str]:
    nasdaq = _series("NASDAQCOM")
    latest_date = nasdaq.index[-1]

    def return_before(months: int) -> float:
        target = latest_date - pd.DateOffset(months=months)
        earlier = nasdaq.loc[nasdaq.index <= target]
        if earlier.empty:
            raise RuntimeError(f"NASDAQ history is insufficient for a {months}-month return")
        return float(nasdaq.iloc[-1] / earlier.iloc[-1] - 1)

    vix = _series("VIXCLS")
    treasury = _series("DGS10")
    fed_funds = _series("FEDFUNDS")
    return {
        "nasdaq_return_3m": return_before(3),
        "nasdaq_return_12m": return_before(12),
        "vix_close": float(vix.iloc[-1]),
        "treasury_10y_yield_pct": float(treasury.iloc[-1]),
        "fed_funds_rate_pct": float(fed_funds.iloc[-1]),
        "as_of": str(max(latest_date, vix.index[-1], treasury.index[-1], fed_funds.index[-1]).date()),
    }
