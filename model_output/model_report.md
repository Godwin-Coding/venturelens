# VentureLens - model report

Label: `followon_raise_24m`. Selected on validation: **logistic[startup_plus_market]**. Decision: **GO**.

## Go / no-go criteria (stated before evaluation)

| Criterion | Result | Detail |
| --- | --- | --- |
| Validation PR AUC >= 1.25 x validation base rate | PASS | 0.334 vs 0.228 |
| Test PR AUC 95% CI lower bound above test base rate | PASS | 0.193 vs 0.133 |
| Test Brier better than a constant forecast at the validation base rate | PASS | 0.1106 vs 0.1179 |
| Beats the scorecard and logistic baselines on test PR AUC (informative) | PASS | selected model is itself the logistic baseline |

The fourth criterion is informative only; the decision uses the first three.

## Splits

| Split | Rows | Positive rate |
| --- | --- | --- |
| train | 4,054 | 25.1% |
| validation | 1,371 | 18.2% |
| test | 2,123 | 13.3% |

## Test set (single evaluation, 95% CIs resample companies)

| Model | PR AUC [95% CI] | ROC AUC [95% CI] | Brier | Log loss | ECE | Precision in top 10% |
| --- | --- | --- | --- | --- | --- | --- |
| scorecard | 0.189 [0.159, 0.220] | 0.620 [0.587, 0.657] | 0.1168 | 0.393 | 0.048 | 25.5% |
| logistic[startup_only] | 0.265 [0.215, 0.323] | 0.647 [0.611, 0.684] | 0.1114 | 0.378 | 0.035 | 32.5% |
| lightgbm[startup_only] | 0.232 [0.190, 0.277] | 0.654 [0.618, 0.690] | 0.1148 | 0.387 | 0.046 | 31.1% |
| logistic[startup_plus_market] | 0.237 [0.193, 0.286] | 0.644 [0.608, 0.680] | 0.1106 | 0.374 | 0.024 | 32.5% |
| lightgbm[startup_plus_market] | 0.249 [0.205, 0.302] | 0.658 [0.624, 0.692] | 0.1123 | 0.379 | 0.036 | 30.7% |

Test base rate 13.3%; a model with no skill has PR AUC about equal to it. Brier of a constant forecast at the validation rate: 0.1179.

## Validation (used for tuning, calibration and model selection)

Brier, log loss and ECE use out-of-fold calibrated predictions (5-fold within validation).

| Model | PR AUC | ROC AUC | Brier | Log loss | ECE | Precision in top 10% | Calibration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scorecard | 0.288 | 0.617 | 0.1414 | 0.454 | 0.024 | 40.1% | isotonic |
| logistic[startup_only] | 0.331 | 0.650 | 0.1402 | 0.450 | 0.032 | 45.3% | platt |
| lightgbm[startup_only] | 0.333 | 0.651 | 0.1395 | 0.453 | 0.020 | 46.7% | isotonic |
| logistic[startup_plus_market] | 0.334 | 0.652 | 0.1390 | 0.446 | 0.032 | 46.0% | isotonic |
| lightgbm[startup_plus_market] | 0.331 | 0.650 | 0.1405 | 0.450 | 0.038 | 43.1% | platt |

Validation base rate 18.2%. Brier of a constant forecast at the training rate: 0.1538.

## Ablation: does market context help?

| LightGBM features | Val PR AUC | Test PR AUC | Test Brier |
| --- | --- | --- | --- |
| startup_only | 0.333 | 0.232 | 0.1148 |
| startup_plus_market | 0.331 | 0.249 | 0.1123 |

## Label comparison (logistic regression, validation)

| Label | Labelled rows | Train rate | Val rate | Test rate | Val PR AUC | Lift over base rate |
| --- | --- | --- | --- | --- | --- | --- |
| followon_raise_24m | 7,548 | 25.1% | 18.2% | 13.3% | 0.334 | 1.83x |
| followon_raise_24m_min3m | 7,167 | 19.7% | 15.3% | 10.8% | 0.269 | 1.76x |
| followon_formd_24m | 7,548 | 10.1% | 6.5% | 4.7% | 0.204 | 3.14x |

The min-3-month variant drops 381 rows whose first follow-on came within 3 months (likely relaunches of a failed campaign; a later qualifying raise cannot be ruled out).

## Uncertainty range

20 bootstrap models give each prediction a 10th-90th percentile range; median width on test 0.048.

## Top features (mean absolute contribution to log-odds on test)

| Feature | Mean abs contribution |
| --- | --- |
| max_amount_usd | 0.2094 |
| campaign_length_days | 0.1528 |
| prior_formd_raises | 0.0882 |
| net_income_prior_usd | 0.0772 |
| cash_recent_usd | 0.0742 |
| net_income_recent_usd | 0.0532 |
| max_to_target_ratio | 0.0450 |
| nasdaq_return_3m | 0.0394 |
| prior_regcf_offerings | 0.0310 |
| employees | 0.0310 |
| revenue_prior_usd | 0.0305 |
| total_assets_recent_usd | 0.0288 |
| security_type=equity | 0.0249 |
| revenue_recent_usd | 0.0213 |
| vix_close | 0.0196 |

Files: calibration_test.png, pr_curve_test.png, feature_importance.png, test_predictions.csv, fallback_rates.csv, model_bundle.joblib, metrics.json.