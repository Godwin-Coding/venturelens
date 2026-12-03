#!/usr/bin/env python3
"""
VentureLens - model training and evaluation (proposal steps 1-5)
================================================================

  1. Label comparison: main label vs a >= 3-month-gap variant vs the Form D-only label
  2. Baselines: transparent stage-and-traction scorecard, regularised logistic regression
  3. Candidate: LightGBM, tuned on the validation split by PR AUC
  4. Calibration: Platt vs isotonic chosen by 5-fold CV on validation, then fitted on all of it
  5. Uncertainty: 20 bootstrap retrains (grouped by company) -> 10th-90th percentile range
  6. One untouched test-set evaluation with 95% cluster-bootstrap confidence intervals
  7. Ablation: startup features only vs startup + market features
  8. Go/no-go decision against pre-stated criteria, plus the fallback rate table

Usage:
  pip install pandas numpy scikit-learn lightgbm matplotlib joblib
  python train_models.py --data output/venturelens_dataset.csv --out model_output

Outputs in --out: model_report.md, metrics.json, model_bundle.joblib (for the app),
test_predictions.csv, fallback_rates.csv and PNG plots.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vl_model as vm  # noqa: E402

LOG = logging.getLogger("train")
warnings.filterwarnings("ignore", category=UserWarning)

REQUIRED = ["split", "company_group_id", "followon_raise_24m", "followon_formd_24m", "months_to_followon",
            "followon_first_date", "label_window_complete"] + vm.FEATURE_SETS["startup_plus_market"]

# Pre-stated go/no-go criteria (written before looking at test results)
GO_VAL_LIFT = 1.25          # validation PR AUC must be >= 1.25 x validation base rate
ECE_WARN = 0.05             # calibration warning threshold on test


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def ece(y, p, bins=10):
    """Expected calibration error with equal-frequency bins."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            total += len(chunk) / len(p) * abs(y[chunk].mean() - p[chunk].mean())
    return float(total)


def metrics(y, p, base_rate_for_brier):
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p)),
            "ece": ece(y, p), "base_rate": float(y.mean()),
            "brier_constant_forecast": float(brier_score_loss(y, np.full(len(y), base_rate_for_brier))),
            "precision_top_decile": float(y[np.argsort(-p)[: max(1, len(y) // 10)]].mean())}


def cluster_bootstrap_ci(y, p, groups, n=1000, seed=0):
    """95% CIs resampling companies (not rows), since offerings by one company are correlated."""
    rng = np.random.default_rng(seed)
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    stats = {"pr_auc": [], "roc_auc": [], "brier": []}
    for _ in range(n):
        idx = np.concatenate([idx_by_group[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max():
            continue
        stats["pr_auc"].append(average_precision_score(yb, pb))
        stats["roc_auc"].append(roc_auc_score(yb, pb))
        stats["brier"].append(brier_score_loss(yb, pb))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load(path: Path, drop_implausible: bool):
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Dataset is missing columns {missing}. Re-run build_dataset.py with the latest version.")
    if drop_implausible and "flag_target_implausible" in df:
        n = int(df["flag_target_implausible"].sum())
        df = df[df["flag_target_implausible"] != 1]
        LOG.info("Dropped %d rows with flag_target_implausible", n)
    # leakage guard: no company in two splits
    per = df.groupby("company_group_id")["split"].nunique()
    if (per > 1).any():
        raise SystemExit("A company appears in more than one split - rebuild the dataset.")
    return df


def add_label_variants(df):
    """Variant: follow-on must come >= 3 months after the deadline (screens out quick relaunches of a
    failed campaign). We only know the FIRST follow-on, so rows whose first follow-on came sooner are
    ambiguous (a later qualifying raise is possible) and are dropped for this variant only."""
    v = df["followon_raise_24m"].copy()
    quick = (df["followon_raise_24m"] == 1) & (df["months_to_followon"] < 3)
    v[quick] = np.nan
    df["followon_raise_24m_min3m"] = v
    return df, int(quick.sum())


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def scorecard_points(df):
    """Transparent heuristic: 0-7 points from stage, history, age, team and cash."""
    pts = df["stage_bucket"].map({"early_revenue": 1, "scaling_revenue": 2}).fillna(0)
    pts += (df["prior_regcf_offerings"] > 0).astype(int) + (df["prior_formd_raises"] > 0).astype(int)
    pts += (df["company_age_months"] >= 24).astype(int)
    pts += (df["employees"] >= 5).astype(int)
    pts += (df["cash_recent_usd"] >= 50_000).astype(int)
    return pts


def fit_scorecard(train, y):
    """Map points to the smoothed training follow-on rate for that score."""
    pts = scorecard_points(train)
    prior, k = y.mean(), 20
    table = pd.DataFrame({"pts": pts, "y": y}).groupby("pts")["y"].agg(["sum", "count"])
    rates = ((table["sum"] + k * prior) / (table["count"] + k)).to_dict()
    return lambda d: scorecard_points(d).map(rates).fillna(prior).values


def tune_logistic(Xtr, ytr, Xva, yva, seed):
    best = None
    for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
        m = LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(Xtr, ytr)
        s = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        if best is None or s > best[0]:
            best = (s, C, m)
    return best


def lgbm_params(rng):
    return dict(num_leaves=int(rng.choice([7, 15, 31])), learning_rate=float(rng.choice([0.02, 0.05, 0.1])),
                n_estimators=int(rng.choice([100, 200, 400, 800])),
                min_child_samples=int(rng.choice([20, 50, 100])),
                subsample=float(rng.uniform(0.7, 1.0)), subsample_freq=1,
                colsample_bytree=float(rng.uniform(0.6, 1.0)), reg_lambda=float(rng.choice([0, 1, 5, 10])))


def make_lgbm(params, seed):
    return lgb.LGBMClassifier(objective="binary", random_state=seed, verbose=-1, n_jobs=-1, **params)


def tune_lgbm(Xtr, ytr, Xva, yva, n_trials, seed):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_trials):
        params = lgbm_params(rng)
        m = make_lgbm(params, seed).fit(Xtr, ytr)
        p = m.predict_proba(Xva)[:, 1]
        s = average_precision_score(yva, p)
        if best is None or s > best[0] + 1e-9 or (abs(s - best[0]) < 1e-9 and log_loss(yva, p) < best[3]):
            best = (s, params, m, log_loss(yva, p))
    return best[:3]


def choose_calibrator(p_val, y_val, seed):
    """5-fold CV on the validation set; pick the method with the lower out-of-fold Brier score."""
    scores, oofs = {}, {}
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for method in ("platt", "isotonic"):
        oof = np.zeros(len(y_val))
        for tr, te in skf.split(p_val, y_val):
            oof[te] = vm.Calibrator(method).fit(p_val[tr], y_val[tr]).transform(p_val[te])
        scores[method], oofs[method] = brier_score_loss(y_val, oof), oof
    method = min(scores, key=scores.get)
    return vm.Calibrator(method).fit(p_val, y_val), scores, oofs[method]


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("output/venturelens_dataset.csv"))
    ap.add_argument("--out", type=Path, default=Path("model_output"))
    ap.add_argument("--label", default="followon_raise_24m",
                    choices=["followon_raise_24m", "followon_raise_24m_min3m", "followon_formd_24m"])
    ap.add_argument("--n-trials", type=int, default=40)
    ap.add_argument("--n-bootstrap", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-implausible", action="store_true", help="keep rows flagged flag_target_implausible")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args.out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)

    df = load(args.data, not args.keep_implausible)
    df, n_quick = add_label_variants(df)
    R = {"label": args.label, "rows_total": len(df), "quick_relaunch_rows": n_quick}

    # ---------------- 1. label comparison (logistic, startup features, validation) ----------------
    LOG.info("Step 1: comparing label definitions")
    feats = vm.FEATURE_SETS["startup_plus_market"]
    label_rows = []
    for lab in ["followon_raise_24m", "followon_raise_24m_min3m", "followon_formd_24m"]:
        d = df[df[lab].notna()]
        tr, va = d[d.split == "train"], d[d.split == "validation"]
        if tr[lab].nunique() < 2 or va[lab].nunique() < 2:
            LOG.warning("Label %s has only one class in train or validation - skipped in comparison", lab)
            label_rows.append({"label": lab, "labelled_rows": len(d), "rate_train": float(tr[lab].mean()),
                               "rate_validation": float(va[lab].mean()), "rate_test": float("nan"),
                               "val_pr_auc_logistic": float("nan"), "val_lift": float("nan")})
            continue
        pre = vm.Preprocessor(feats).fit(tr)
        s, C, _ = tune_logistic(pre.transform_linear(tr), tr[lab], pre.transform_linear(va), va[lab], args.seed)
        rates = {sp: d.loc[d.split == sp, lab].mean() for sp in ["train", "validation", "test"]}
        label_rows.append({"label": lab, "labelled_rows": int(d.split.isin(["train", "validation", "test"]).sum()),
                           **{f"rate_{k}": float(v) for k, v in rates.items()},
                           "val_pr_auc_logistic": float(s), "val_lift": float(s / rates["validation"])})
    R["label_comparison"] = label_rows

    # ---------------- data for the chosen label ----------------
    lab = args.label
    d = df[df[lab].notna() & df.split.isin(["train", "validation", "test"])].copy()
    tr, va, te = (d[d.split == s].reset_index(drop=True) for s in ["train", "validation", "test"])
    ytr, yva, yte = (x[lab].astype(int).values for x in (tr, va, te))
    LOG.info("Label %s: train %d (%.1f%%), validation %d (%.1f%%), test %d (%.1f%%)", lab,
             len(tr), 100 * ytr.mean(), len(va), 100 * yva.mean(), len(te), 100 * yte.mean())
    R["splits"] = {s: {"rows": int(len(x)), "positive_rate": float(x[lab].mean())}
                   for s, x in (("train", tr), ("validation", va), ("test", te))}
    val_rate = yva.mean()

    # ---------------- 2-4. models per feature set (tuned and calibrated on validation) -----------
    candidates = {}
    sc = fit_scorecard(tr, ytr)
    cal, cal_scores, oof_va = choose_calibrator(sc(va), yva, args.seed)
    candidates["scorecard"] = dict(kind="scorecard", feats=None, raw_va=sc(va), raw_te=sc(te), cal=cal, oof_va=oof_va,
                                   cal_scores=cal_scores, detail="0-7 points; smoothed training rate per score")
    for fs_name, fs in vm.FEATURE_SETS.items():
        pre = vm.Preprocessor(fs).fit(tr)
        LOG.info("Step 2-4 [%s]: logistic regression", fs_name)
        s, C, mlog = tune_logistic(pre.transform_linear(tr), ytr, pre.transform_linear(va), yva, args.seed)
        raw_va, raw_te = mlog.predict_proba(pre.transform_linear(va))[:, 1], mlog.predict_proba(pre.transform_linear(te))[:, 1]
        cal, cal_scores, oof_va = choose_calibrator(raw_va, yva, args.seed)
        candidates[f"logistic[{fs_name}]"] = dict(kind="logistic", feats=fs, pre=pre, model=mlog, params={"C": C},
                                                 oof_va=oof_va, raw_va=raw_va, raw_te=raw_te, cal=cal, cal_scores=cal_scores)
        LOG.info("Step 2-4 [%s]: LightGBM random search (%d trials)", fs_name, args.n_trials)
        s, params, mg = tune_lgbm(pre.transform_tree(tr), ytr, pre.transform_tree(va), yva, args.n_trials, args.seed)
        raw_va, raw_te = mg.predict_proba(pre.transform_tree(va))[:, 1], mg.predict_proba(pre.transform_tree(te))[:, 1]
        cal, cal_scores, oof_va = choose_calibrator(raw_va, yva, args.seed)
        candidates[f"lightgbm[{fs_name}]"] = dict(kind="lightgbm", feats=fs, pre=pre, model=mg, params=params,
                                                 oof_va=oof_va, raw_va=raw_va, raw_te=raw_te, cal=cal, cal_scores=cal_scores)

    # validation metrics are computed on calibrated predictions where calibration was fitted on the
    # same validation set, so use the UNcalibrated scores for ranking metrics (PR/ROC AUC are unchanged
    # by monotone calibration) and the out-of-fold Brier for probability quality.
    rows = []
    for name, c in candidates.items():
        c["p_te"] = c["cal"].transform(c["raw_te"])
        full = metrics(yva, c["oof_va"], ytr.mean())   # probability metrics use out-of-fold calibration
        vm_ = {"val_pr_auc": float(average_precision_score(yva, c["raw_va"])),
               "val_roc_auc": float(roc_auc_score(yva, c["raw_va"])),
               "val_brier_oof": float(min(c["cal_scores"].values())), "calibration": c["cal"].method,
               "val_log_loss_oof": full["log_loss"], "val_ece_oof": full["ece"],
               "val_precision_top_decile": float(yva[np.argsort(-c["raw_va"])[: max(1, len(yva) // 10)]].mean()),
               "val_brier_constant_train_rate": full["brier_constant_forecast"]}
        c["val"] = vm_
        rows.append({"model": name, **vm_})
    R["validation"] = rows

    # ---------------- model selection (validation only) ----------------
    ml = {k: v for k, v in candidates.items() if v["kind"] != "scorecard"}
    best_name = max(ml, key=lambda k: (ml[k]["val"]["val_pr_auc"], -ml[k]["val"]["val_brier_oof"]))
    best = candidates[best_name]
    LOG.info("Selected on validation: %s (PR AUC %.3f)", best_name, best["val"]["val_pr_auc"])
    R["selected_model"] = best_name

    # ---------------- 5. bootstrap ensemble for uncertainty ranges ----------------
    LOG.info("Step 5: %d grouped bootstrap retrains of %s", args.n_bootstrap, best_name)
    to_X = best["pre"].transform_tree if best["kind"] == "lightgbm" else best["pre"].transform_linear
    Xtr, Xva, Xte = (to_X(x) for x in (tr, va, te))
    rng = np.random.default_rng(args.seed + 1)
    groups = tr["company_group_id"].values
    uniq = np.unique(groups)
    by_g = {g: np.where(groups == g)[0] for g in uniq}
    ensemble = []
    for b in range(args.n_bootstrap):
        idx = np.concatenate([by_g[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if best["kind"] == "lightgbm":
            m = make_lgbm(best["params"], args.seed + 100 + b)
        else:
            m = LogisticRegression(C=best["params"]["C"], max_iter=5000, random_state=args.seed)
        m.fit(Xtr.iloc[idx], ytr[idx])
        ensemble.append((m, vm.Calibrator(best["cal"].method).fit(m.predict_proba(Xva)[:, 1], yva)))
    members = np.column_stack([cb.transform(m.predict_proba(Xte)[:, 1]) for m, cb in ensemble])
    lo, hi = np.quantile(members, 0.1, axis=1), np.quantile(members, 0.9, axis=1)
    R["bootstrap_range"] = {"median_width": float(np.median(hi - lo)), "mean_width": float(np.mean(hi - lo)),
                            "share_containing_point_estimate": float(np.mean((best["cal"].transform(best["raw_te"]) >= lo - 1e-9)
                                                                            & (best["cal"].transform(best["raw_te"]) <= hi + 1e-9)))}

    bundle = vm.ModelBundle(kind=best["kind"], label=lab, features=best["feats"], preprocessor=best["pre"],
                            model=best["model"], calibrator=best["cal"], ensemble=ensemble,
                            metadata={"selected": best_name, "params": best["params"], "seed": args.seed,
                                      "trained_on": str(args.data), "validation_base_rate": float(val_rate)})
    joblib.dump(bundle, args.out / "model_bundle.joblib")
    # round-trip check: reloaded bundle reproduces the test predictions
    re = joblib.load(args.out / "model_bundle.joblib").predict(te)["p"].values
    assert np.allclose(re, best["p_te"], atol=1e-9), "bundle reload mismatch"

    # ---------------- 6. single test evaluation ----------------
    LOG.info("Step 6: test-set evaluation")
    test_rows = []
    for name, c in candidates.items():
        m_ = metrics(yte, c["p_te"], val_rate)
        m_["ci95"] = cluster_bootstrap_ci(yte, c["p_te"], te["company_group_id"].values, seed=args.seed)
        c["test"] = m_
        test_rows.append({"model": name, **m_})
    R["test"] = test_rows

    # ---------------- 7. ablation ----------------
    R["ablation"] = {fs: {k: candidates[f"lightgbm[{fs}]"][k] for k in ("val",)} | {
        "test_pr_auc": candidates[f"lightgbm[{fs}]"]["test"]["pr_auc"],
        "test_brier": candidates[f"lightgbm[{fs}]"]["test"]["brier"]} for fs in vm.FEATURE_SETS}

    # ---------------- 8. go / no-go ----------------
    bt = best["test"]
    crit = [
        ("Validation PR AUC >= 1.25 x validation base rate",
         best["val"]["val_pr_auc"] >= GO_VAL_LIFT * val_rate,
         f"{best['val']['val_pr_auc']:.3f} vs {GO_VAL_LIFT * val_rate:.3f}"),
        ("Test PR AUC 95% CI lower bound above test base rate",
         bt["ci95"]["pr_auc"][0] > bt["base_rate"], f"{bt['ci95']['pr_auc'][0]:.3f} vs {bt['base_rate']:.3f}"),
        ("Test Brier better than a constant forecast at the validation base rate",
         bt["brier"] < bt["brier_constant_forecast"], f"{bt['brier']:.4f} vs {bt['brier_constant_forecast']:.4f}"),
        ("Beats the scorecard and logistic baselines on test PR AUC (informative)",
         bt["pr_auc"] > max(v["test"]["pr_auc"] for k, v in candidates.items()
                            if k != best_name and v["kind"] in ("scorecard", "logistic")) or best["kind"] == "logistic",
         "selected model is itself the logistic baseline" if best["kind"] == "logistic" else ""),
    ]
    go = all(ok for _, ok, _ in crit[:3])
    R["go_no_go"] = {"decision": "GO" if go else "NO-GO (use fallback rates)",
                     "criteria": [{"criterion": n, "pass": bool(ok), "detail": dtl} for n, ok, dtl in crit],
                     "calibration_warning": bool(bt["ece"] > ECE_WARN)}

    # fallback table: smoothed follow-on rates by stage x security type (train + validation)
    tv = pd.concat([tr, va])
    prior, k = tv[lab].mean(), 20
    fb = tv.groupby(["stage_bucket", "security_type"])[lab].agg(["sum", "count"]).reset_index()
    fb["smoothed_rate"] = (fb["sum"] + k * prior) / (fb["count"] + k)
    fb.rename(columns={"sum": "positives", "count": "offerings"}).to_csv(args.out / "fallback_rates.csv", index=False)

    # ---------------- outputs ----------------
    pred = te[["offering_id", "company_name", "company_group_id", "deadline_date", lab]].copy()
    for name, c in candidates.items():
        pred[f"p_{name}"] = c["p_te"]
    pred["p_low"], pred["p_high"] = lo, hi
    pred.to_csv(args.out / "test_predictions.csv", index=False)
    # mean absolute contribution to the log-odds on test (TreeSHAP for LightGBM, coef * x for logistic)
    if best["kind"] == "lightgbm":
        Xte = best["pre"].transform_tree(te)
        contrib = np.asarray(best["model"].predict(Xte, pred_contrib=True))[:, :-1]
    else:
        Xte = best["pre"].transform_linear(te)
        contrib = (Xte.values - Xte.values.mean(0)) * best["model"].coef_[0]
    importance = pd.Series(np.abs(contrib).mean(0), index=Xte.columns).sort_values(ascending=False)
    R["top_features"] = importance.head(15).round(4).to_dict()
    plot_all(candidates, yte, importance, args.out)
    (args.out / "metrics.json").write_text(json.dumps(R, indent=2, default=float))
    write_report(R, candidates, args.out)
    LOG.info("Decision: %s. Report: %s", R["go_no_go"]["decision"], args.out / "model_report.md")
    return 0


def plot_all(c, yte, importance, out):
    show = [k for k in c if k == "scorecard" or "plus_market" in k]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k in show:
        frac, mean = calibration_curve(yte, c[k]["p_te"], n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=3, label=k)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    lim = max(0.6, float(yte.mean()) * 3)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted probability", ylabel="Observed follow-on rate",
           title="Calibration on the test set")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "calibration_test.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k in show:
        pr, rc, _ = precision_recall_curve(yte, c[k]["p_te"])
        ax.plot(rc, pr, label=f"{k} (AP {c[k]['test']['pr_auc']:.3f})")
    ax.axhline(yte.mean(), color="k", ls="--", lw=0.8, label=f"base rate {yte.mean():.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall on the test set")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "pr_curve_test.png", dpi=150); plt.close(fig)

    if importance is not None and len(importance):
        top = importance.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(top.index, top.values)
        ax.set(xlabel="Mean |contribution| to log-odds", title="What drives the selected model")
        fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)


def write_report(R, c, out):
    f = lambda x: f"{x:.3f}"
    L = ["# VentureLens - model report", "",
         f"Label: `{R['label']}`. Selected on validation: **{R['selected_model']}**. "
         f"Decision: **{R['go_no_go']['decision']}**.", "",
         "## Go / no-go criteria (stated before evaluation)", "", "| Criterion | Result | Detail |", "| --- | --- | --- |"]
    L += [f"| {x['criterion']} | {'PASS' if x['pass'] else 'FAIL'} | {x['detail']} |" for x in R["go_no_go"]["criteria"]]
    L += ["", "The fourth criterion is informative only; the decision uses the first three."]
    if R["go_no_go"]["calibration_warning"]:
        L += ["", f"Warning: test ECE above {ECE_WARN}. Probabilities may be off on the test period; check calibration_test.png."]
    L += ["", "## Splits", "", "| Split | Rows | Positive rate |", "| --- | --- | --- |"]
    L += [f"| {k} | {v['rows']:,} | {v['positive_rate']:.1%} |" for k, v in R["splits"].items()]
    L += ["", "## Test set (single evaluation, 95% CIs resample companies)", "",
          "| Model | PR AUC [95% CI] | ROC AUC [95% CI] | Brier | Log loss | ECE | Precision in top 10% |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in R["test"]:
        ci = r["ci95"]
        L.append(f"| {r['model']} | {f(r['pr_auc'])} [{f(ci['pr_auc'][0])}, {f(ci['pr_auc'][1])}] | "
                 f"{f(r['roc_auc'])} [{f(ci['roc_auc'][0])}, {f(ci['roc_auc'][1])}] | {r['brier']:.4f} | "
                 f"{f(r['log_loss'])} | {f(r['ece'])} | {r['precision_top_decile']:.1%} |")
    t0 = R["test"][0]
    L += ["", f"Test base rate {t0['base_rate']:.1%}; a model with no skill has PR AUC about equal to it. "
          f"Brier of a constant forecast at the validation rate: {t0['brier_constant_forecast']:.4f}."]
    L += ["", "## Validation (used for tuning, calibration and model selection)", "",
          "Brier, log loss and ECE use out-of-fold calibrated predictions (5-fold within validation).", "",
          "| Model | PR AUC | ROC AUC | Brier | Log loss | ECE | Precision in top 10% | Calibration |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    L += [f"| {r['model']} | {f(r['val_pr_auc'])} | {f(r['val_roc_auc'])} | {r['val_brier_oof']:.4f} | "
          f"{f(r['val_log_loss_oof'])} | {f(r['val_ece_oof'])} | {r['val_precision_top_decile']:.1%} | {r['calibration']} |"
          for r in R["validation"]]
    L += ["", f"Validation base rate {R['splits']['validation']['positive_rate']:.1%}. Brier of a constant forecast at the "
          f"training rate: {R['validation'][0]['val_brier_constant_train_rate']:.4f}."]
    L += ["", "## Ablation: does market context help?", "", "| LightGBM features | Val PR AUC | Test PR AUC | Test Brier |",
          "| --- | --- | --- | --- |"]
    L += [f"| {k} | {f(v['val']['val_pr_auc'])} | {f(v['test_pr_auc'])} | {v['test_brier']:.4f} |" for k, v in R["ablation"].items()]
    L += ["", "## Label comparison (logistic regression, validation)", "",
          "| Label | Labelled rows | Train rate | Val rate | Test rate | Val PR AUC | Lift over base rate |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    L += [f"| {r['label']} | {r['labelled_rows']:,} | {r['rate_train']:.1%} | {r['rate_validation']:.1%} | "
          f"{r['rate_test']:.1%} | {f(r['val_pr_auc_logistic'])} | {r['val_lift']:.2f}x |" for r in R["label_comparison"]]
    L += ["", f"The min-3-month variant drops {R['quick_relaunch_rows']:,} rows whose first follow-on came within 3 months "
          "(likely relaunches of a failed campaign; a later qualifying raise cannot be ruled out)."]
    if "bootstrap_range" in R:
        L += ["", "## Uncertainty range", "",
              f"20 bootstrap models give each prediction a 10th-90th percentile range; median width on test "
              f"{R['bootstrap_range']['median_width']:.3f}."]
    if "top_features" in R:
        L += ["", "## Top features (mean absolute contribution to log-odds on test)", "", "| Feature | Mean abs contribution |", "| --- | --- |"]
        L += [f"| {k} | {v:.4f} |" for k, v in R["top_features"].items()]
    L += ["", "Files: calibration_test.png, pr_curve_test.png, feature_importance.png, test_predictions.csv, "
          "fallback_rates.csv, model_bundle.joblib, metrics.json."]
    (out / "model_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
