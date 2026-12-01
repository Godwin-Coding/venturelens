"""
VentureLens model library
=========================

Shared by the training script and the app. Holds:
  * the frozen feature lists (only fields the questionnaire can also collect),
  * a preprocessor fitted on the training split only,
  * probability calibrators,
  * ModelBundle: one object the app loads to get a calibrated probability, an
    uncertainty range and the top reasons behind each prediction.

Usage in the app:
    import joblib, pandas as pd
    import vl_model                                   # must be importable to unpickle
    bundle = joblib.load("model_output/model_bundle.joblib")
    row = pd.DataFrame([questionnaire_answers])       # same column names as the dataset
    bundle.predict(row)        # -> p, p_low, p_high
    bundle.explain(row)        # -> top features pushing the probability up or down
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

# --------------------------------------------------------------------------------------
# Frozen feature lists. Every field here must also be asked for by the questionnaire.
# --------------------------------------------------------------------------------------
MONEY_FEATURES = [            # signed log1p transform
    "revenue_recent_usd", "revenue_prior_usd", "net_income_recent_usd", "net_income_prior_usd",
    "cash_recent_usd", "total_debt_recent_usd", "total_assets_recent_usd",
    "target_amount_usd", "max_amount_usd",
]
OTHER_NUMERIC = [
    "company_age_months", "employees", "revenue_growth", "runway_months_proxy",
    "debt_to_assets_recent", "max_to_target_ratio", "campaign_length_days",
    "prior_regcf_offerings", "prior_formd_raises", "oversubscription_accepted", "no_operating_history",
]
CATEGORICAL = {
    "security_type": ["equity", "safe", "convertible_note", "debt", "revenue_share", "other"],
    "stage_bucket": ["pre_revenue", "early_revenue", "scaling_revenue", "unknown"],
}
MARKET_FEATURES = ["nasdaq_return_3m", "nasdaq_return_12m", "vix_close", "treasury_10y_yield_pct",
                   "fed_funds_rate_pct"]

STARTUP_FEATURES = MONEY_FEATURES + OTHER_NUMERIC + list(CATEGORICAL)
FEATURE_SETS = {"startup_only": STARTUP_FEATURES, "startup_plus_market": STARTUP_FEATURES + MARKET_FEATURES}

# Columns that must never reach a model: outcomes, identifiers, split, timing of the label.
FORBIDDEN_PREFIXES = ("followon_", "label_", "months_to_followon", "split", "offering_id", "cik",
                      "company_group_id", "company_name", "filing_url", "source_file", "intermediary")


def assert_no_leakage(features: list[str]) -> None:
    bad = [f for f in features if f.startswith(FORBIDDEN_PREFIXES)]
    if bad:
        raise ValueError(f"Leakage guard: forbidden columns in feature list: {bad}")


def signed_log1p(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log1p(np.abs(x))


# --------------------------------------------------------------------------------------
# Preprocessing (fitted on the training split only)
# --------------------------------------------------------------------------------------
@dataclass
class Preprocessor:
    features: list[str]
    lo: dict = field(default_factory=dict)
    hi: dict = field(default_factory=dict)
    median: dict = field(default_factory=dict)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    missing_cols: list = field(default_factory=list)
    numeric: list = field(default_factory=list)
    categorical: list = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        assert_no_leakage(self.features)
        self.categorical = [f for f in self.features if f in CATEGORICAL]
        self.numeric = [f for f in self.features if f not in CATEGORICAL]
        num = self._numeric_raw(df)
        for c in self.numeric:
            s = num[c].dropna()
            self.lo[c], self.hi[c] = (float(s.quantile(0.01)), float(s.quantile(0.99))) if len(s) else (0.0, 0.0)
        clipped = self._clip(num)
        self.missing_cols = [c for c in self.numeric if clipped[c].isna().any()]
        for c in self.numeric:
            s = clipped[c]
            self.median[c] = float(s.median()) if s.notna().any() else 0.0
            filled = s.fillna(self.median[c])
            self.mean[c], self.std[c] = float(filled.mean()), float(filled.std() or 1.0)
        return self

    def _numeric_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in self.numeric:
            s = pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
            out[c] = signed_log1p(s) if c in MONEY_FEATURES else s
        return out

    def _clip(self, num: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: num[c].clip(self.lo[c], self.hi[c]) for c in self.numeric}, index=num.index)

    def _onehot(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in self.categorical:
            vals = df[c].astype(str) if c in df else pd.Series("", index=df.index)
            for level in CATEGORICAL[c]:
                out[f"{c}={level}"] = (vals == level).astype(float)
        return out

    def transform_tree(self, df: pd.DataFrame) -> pd.DataFrame:
        """Winsorised numeric features with NaN kept (LightGBM handles missing values)."""
        return pd.concat([self._clip(self._numeric_raw(df)), self._onehot(df)], axis=1)

    def transform_linear(self, df: pd.DataFrame) -> pd.DataFrame:
        """Winsorised, median-imputed, standardised, plus missing-value indicators."""
        num = self._clip(self._numeric_raw(df))
        miss = pd.DataFrame({f"{c}_missing": num[c].isna().astype(float) for c in self.missing_cols}, index=df.index)
        std = pd.DataFrame({c: (num[c].fillna(self.median[c]) - self.mean[c]) / self.std[c] for c in self.numeric},
                           index=df.index)
        return pd.concat([std, miss, self._onehot(df)], axis=1)


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------
_EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


@dataclass
class Calibrator:
    method: str                      # "platt" or "isotonic"
    model: object = None

    def fit(self, p_raw, y) -> "Calibrator":
        if self.method == "platt":
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_raw).reshape(-1, 1), y)
        else:
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_raw, y)
        return self

    def transform(self, p_raw) -> np.ndarray:
        if self.method == "platt":
            return self.model.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1]
        return np.clip(self.model.predict(np.asarray(p_raw, dtype=float)), 0.001, 0.999)


# --------------------------------------------------------------------------------------
# The deployable bundle
# --------------------------------------------------------------------------------------
@dataclass
class ModelBundle:
    kind: str                         # "lightgbm" or "logistic"
    label: str
    features: list
    preprocessor: Preprocessor
    model: object
    calibrator: Calibrator
    ensemble: list = field(default_factory=list)   # [(model, calibrator), ...] bootstrap members
    metadata: dict = field(default_factory=dict)

    def _X(self, df):
        return (self.preprocessor.transform_tree(df) if self.kind == "lightgbm"
                else self.preprocessor.transform_linear(df))

    def _raw(self, model, X):
        return model.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame, low_q: float = 0.10, high_q: float = 0.90) -> pd.DataFrame:
        """Calibrated probability plus a bootstrap range (10th to 90th percentile by default)."""
        X = self._X(df)
        p = self.calibrator.transform(self._raw(self.model, X))
        out = pd.DataFrame({"p": p}, index=df.index)
        if self.ensemble:
            members = np.column_stack([cal.transform(self._raw(m, X)) for m, cal in self.ensemble])
            out["p_low"] = np.quantile(members, low_q, axis=1)
            out["p_high"] = np.quantile(members, high_q, axis=1)
        return out

    def explain(self, df: pd.DataFrame, top_k: int = 5) -> list[list[tuple[str, float]]]:
        """Top features by contribution to the (uncalibrated) log-odds for each row.
        Positive = pushes the probability up. LightGBM uses exact TreeSHAP; logistic uses coef * x."""
        X = self._X(df)
        if self.kind == "lightgbm":
            contrib = np.asarray(self.model.predict(X, pred_contrib=True))[:, :-1]
        else:
            contrib = X.values * self.model.coef_[0]
        cols = list(X.columns)
        result = []
        for row in contrib:
            order = np.argsort(-np.abs(row))[:top_k]
            result.append([(cols[i], float(row[i])) for i in order])
        return result
