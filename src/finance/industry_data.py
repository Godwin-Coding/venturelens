"""Load the versioned Damodaran US industry revenue-multiple table."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_damodaran_multiples(path: str | Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Industry Averages", header=None, skiprows=8)
    table = raw.iloc[:, :6].copy()
    table.columns = [
        "industry", "firms", "price_sales", "net_margin", "ev_sales",
        "pretax_operating_margin",
    ]
    table["industry"] = table["industry"].astype(str).str.strip()
    table["ev_sales"] = pd.to_numeric(table["ev_sales"], errors="coerce")
    table = table.dropna(subset=["industry", "ev_sales"])
    return table[~table["industry"].str.startswith("Total Market")].reset_index(drop=True)


def multiple_for_industry(table: pd.DataFrame, industry: str) -> float:
    match = table.loc[table["industry"] == industry, "ev_sales"]
    if match.empty:
        raise KeyError(f"Unknown Damodaran industry: {industry}")
    return float(match.iloc[0])
