# VentureLens

**Evidence-grounded startup screening and investment sizing.**
NUS Fintech Society ML capstone, December 2026.

VentureLens reads a startup's pitch deck and deal terms, estimates how likely the startup is to
raise money again, converts that into return scenarios per $1 invested, and recommends a
cautious, Kelly-sized amount, with every extracted figure traced back to the page it came from.

> **Disclaimer:** VentureLens is a research decision-support prototype. It is not financial
> advice, and it does not approve or execute investments.

---

## What it does

`pitch deck + notes + questionnaire → extracted, cited fields → calibrated ML probability → bear / base / bull returns per $1 → capped Kelly amount → cited memo + audit record`

| Input | Output |
|---|---|
| One or more PDF or PowerPoint pitch decks (up to 40 pages each) | Probability that the startup raises again within 24 months, with a 10th–90th percentile range |
| Analyst or meeting notes, and an optional pitch transcript | Confidence profile: range width, completeness, unverified or conflicting fields, evidence coverage |
| Maturity: age, team, revenue, profit or loss, cash, debt, assets | Bear, base and bull return per $1 invested |
| Funding ask and deal terms: target, maximum, security type, valuation or SAFE cap | Recommended investment amount (quarter Kelly, completeness-adjusted, capped) |
| Use of funds (allocation percentages) | Allocation warnings, a cited evidence memo and an optional saved audit record |

---

## Quick start

### 1. Install Python packages

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

Optional, for dense (FAISS) retrieval in the evidence memo:

```bash
pip install -r requirements-rag.txt
```

### 2. Install the deck-reading tools

The app reads decks locally. **Poppler is required for any PDF upload**; Tesseract adds OCR for
text inside images; LibreOffice is needed for `.pptx` uploads.

| Tool | macOS | Windows |
|---|---|---|
| Poppler (`pdftoppm`) | `brew install poppler` | Download a release from [poppler-windows](https://github.com/oschwartz10612/poppler-windows/releases), extract it, and add its `Library\bin` folder to PATH |
| Tesseract | `brew install tesseract` | `winget install UB-Mannheim.TesseractOCR`, then add `C:\Program Files\Tesseract-OCR` to PATH |
| LibreOffice (`soffice`) | `brew install --cask libreoffice` | `winget install TheDocumentFoundation.LibreOffice`, then add `C:\Program Files\LibreOffice\program` to PATH |

Restart your terminal (or VS Code) after changing PATH, then check with `pdftoppm -v` and
`tesseract --version`.

### 3. Run the app

```bash
streamlit run src/app/app.py
```

The app opens at <http://localhost:8501>. The trained model in `model_output/` and the Damodaran
table in `data/reference/` are already in the repository, so no training or downloading is needed.

### 4. Optional: AI vision scan and AI-written memo

Copy `.env.example` to `.env` and add an OpenAI API key. Both features are off by default; deck
pages are only sent to the API after you tick the consent checkbox in the app. `.env` is ignored by Git.

---

## How the app works

The app has three tabs.

1. **Input.** Upload decks, paste notes or a transcript, and click **Scan & extract details**.
   Text is read from each page and, where needed, by local OCR.
2. **Extracted details.** 13 fields (founding date, employees, revenue, net income, cash, assets,
   debt, target, maximum, campaign length, security type and more) are read only from explicitly
   labelled figures. Each value shows its page and the surrounding text. When the deck and notes
   disagree, the app flags a conflict instead of guessing. The analyst reviews and completes the
   questionnaire, and can load live market data from FRED with one click.
3. **Generated results.** Follow-on probability versus the 18.2% benchmark, prediction range,
   main influences, confidence profile, ROI scenarios, Kelly sizing, allocation checks and a cited
   memo. Clicking **Save audited case locally** stores the structured case in a local SQLite database
   (never the deck itself).

### Try it with the demo company

`src/demo_company.py` scores a made-up company, *Brightloop Analytics*, end to end from the
command line, with no app or deck needed:

```bash
python src/demo_company.py
```

---

## The pipeline, stage by stage

### Stage 1: Data (`src/data/build_dataset.py`)

Builds one row per US Regulation Crowdfunding offering from public data:

| Data | Source | Joined on |
|---|---|---|
| Company profile, financials, funding ask, deal terms | SEC Regulation Crowdfunding data sets (Form C), 2016 Q2 onwards | Accession number |
| Amendments and withdrawals | Same data sets (Form C/A, C-W) | CIK and SEC file number |
| Crowdfunding vehicles (SPVs) | `FORM_C_COISSUER_INFORMATION` | Co-issuer CIK |
| Follow-on raises (the label) | SEC Form D data sets, 2014 Q1 onwards, plus later Form C filings | CIK; exact name + state as a fallback |
| Market context | FRED: NASDAQCOM, VIXCLS, DGS10, FEDFUNDS | Latest value on or before the filing date |

**Label.** `followon_raise_24m = 1` if, within 24 months after the campaign deadline, the company
files a new non-withdrawn Form C, or a Form D with an amount sold above $0.

**Leakage controls.**
- Market data is taken as of the filing date.
- History features count only earlier filings.
- Data ends 30 Sep 2026, so only deadlines up to 30 Sep 2024 are labelled.
- Splits are by time **and** by company. Each company is placed by its first campaign:

| Split | Deadlines | Offerings | Raised again |
|---|---|---|---|
| Train | 2016 to 2021 | 4,054 | 25.1% |
| Validation | 2022 | 1,371 | 18.2% |
| Test | 2023 to Sep 2024 | 2,123 | 13.3% |

**Quality.** 19 automated checks run on every build (including a check that each filing date agrees
with the year in its SEC accession number). If any check fails, the CSV is not written.

The frozen dataset used for the results below is committed as `data/venturelens_dataset_v1.csv`
(10,037 offerings × 88 columns), with its build record in `data/run_manifest_v1.json` and every
column documented in `docs/data_dictionary.md`.

To rebuild it from scratch (about 15 to 30 minutes the first time):

```bash
# The SEC requires a name and email in automated requests:
export SEC_USER_AGENT="Your Name your.email@example.com"
# Windows PowerShell: $env:SEC_USER_AGENT="Your Name your.email@example.com"
python src/data/build_dataset.py
```

Outputs go to `output/` (dataset, data dictionary, quality report and run manifest). Downloads
are rate-limited (at most 4 requests a second to the SEC), retried with backoff, integrity-checked
and cached in `data_cache/`; `--offline` rebuilds from the cache alone.

### Stage 2: Model (`src/model/`)

```bash
python src/model/train_models.py --data data/venturelens_dataset_v1.csv
```

- **Features:** 22 startup and deal features (9 money, 11 other numeric, 2 categorical), with and
  without 5 market features as an ablation.
- **Models compared:** a 0–7 points scorecard baseline, L2-regularised logistic regression and
  LightGBM (40-trial random search).
- **Calibration:** Platt or isotonic, chosen by 5-fold cross-validation inside the 2022 validation set.
- **Uncertainty:** 20 models refit on company-level bootstrap samples give the prediction range.
- **Selection:** on validation only. The test set is used once, at the end.
- **Go/no-go criteria, fixed before testing:**
  1. Validation PR AUC ≥ 1.25 × the 2022 base rate.
  2. The lower 95% bound of the test PR AUC is above the test base rate.
  3. Test Brier score beats a constant forecast at the 2022 rate.

  If any criterion failed, the plan was to fall back to `fallback_rates.csv`.

**Results (test set, 2,123 offerings). Selected model: logistic regression with market features, isotonic calibration.**

| Metric | Model | Reference |
|---|---|---|
| PR AUC | 0.237 (95% CI 0.193–0.286) | 0.133 base rate |
| Share that raised again among the top-scored 10% | 32.5% | 13.3% (2.4× lift) |
| ROC AUC | 0.644 | 0.5 |
| Brier score | 0.1106 | 0.1179 (constant 18.2%) |
| Expected calibration error | 0.024 | |

All three go/no-go criteria passed. The scorecard reached a PR AUC of 0.189, and LightGBM 0.249
(within the confidence interval). Full results are in `model_output/model_report.md`.

| File in `model_output/` | Purpose |
|---|---|
| `model_bundle.joblib` | Preprocessing, model, calibrator and bootstrap models, which the app loads |
| `metrics.json` | Exact machine-readable evaluation results |
| `model_report.md` | The same results in readable form |
| `test_predictions.csv` | Every test prediction, for auditing and recomputing metrics |
| `pr_curve_test.png` | Precision–recall curves (suited to the 13% positive rate) |
| `calibration_test.png` | Predicted versus observed follow-on rates |
| `feature_importance.png` | Which inputs move predictions most |
| `fallback_rates.csv` | Backup table of historical rates by revenue stage and security type |

`src/model/questionnaire.py` turns questionnaire answers into the model's 22 features using the
same formulas as the dataset builder.

### Stage 3: Returns and sizing (`src/finance/`, `src/roi/`)

The model supplies only the probability *p*. Everything else is explicit, editable assumptions.

- **Scenarios:** bear = 1 − p (default recovery 0×); base = p × base share; bull = p × (1 − base share).
- **Return per $1:** ownership = (1 / valuation or cap) × (1 − dilution)^rounds;
  exit value = revenue × (1 + growth)^years × EV/Sales; return = ownership × exit value.
- **EV/Sales:** industry averages from Damodaran's January 2026 US table
  (`data/reference/damodaran_psdata_2026.xls`, with a SHA-256 record in `damodaran_manifest.json`).
  The bull case uses 1.5× the industry multiple by default.
- **Sizing:** full Kelly fraction f\* maximises expected log wealth across the three scenarios;
  recommended fraction = min(Kelly fraction (25%) × completeness × f\*, 5% cap); amount is also
  capped by the room left in the round. If the expected return per $1 is 1 or less, the
  recommendation is **Pass**.
- **Completeness:** c = 0.5 + 0.5 × (share of the 16 required fields filled).

The app uses `src/finance/investment_engine.py`. `src/roi/roi_engine.py` is an earlier,
independently tested implementation of the same approach, used by `src/demo_company.py`.

### Stage 4: Evidence and audit (`src/extraction/`, `src/evidence/`, `src/audit/`)

- **Extraction:** selectable text via pypdf, page rendering via Poppler, local OCR via Tesseract;
  `.pptx` converted with LibreOffice; an optional vision model for charts.
- **Retrieval:** BM25, optionally combined with FAISS dense embeddings using reciprocal rank
  fusion, to cite the most relevant passage for each memo topic.
- **Audit:** structured cases saved to local SQLite.

---

## Repository layout

```
├── src/
│   ├── app/            Streamlit app (app.py)
│   ├── data/           build_dataset.py, market_data.py (live FRED)
│   ├── model/          vl_model.py, train_models.py, questionnaire.py
│   ├── finance/        investment_engine.py, industry_data.py (Damodaran)
│   ├── roi/            roi_engine.py
│   ├── extraction/     PDF/PPTX parsing, OCR, field extraction, optional vision
│   ├── evidence/       BM25 / hybrid retrieval for the memo
│   ├── audit/          SQLite case store
│   ├── evaluation/     extraction, retrieval and backtest metrics
│   └── demo_company.py command-line demo
├── data/
│   ├── venturelens_dataset_v1.csv   frozen training dataset
│   ├── run_manifest_v1.json         how it was built (sources, hashes, cutoff)
│   ├── reference/                   Damodaran EV/Sales table + manifest
│   └── evaluation/                  instructions for the labelled evaluation set
├── docs/               data dictionary
├── model_output/       trained model bundle, metrics, report and plots
├── tests/              pytest suite
└── tools/check_fred.py FRED connection diagnostic
```

## Tests

```bash
pip install pytest
python -m pytest -q tests
```

Tests that need Poppler, Tesseract or LibreOffice are skipped when those tools are not installed.

## Troubleshooting

- **"Poppler pdftoppm is required"**: Poppler is not installed or not on PATH (see step 2).
- **Market data falls back to cached or manual values**: run `python tools/check_fred.py` to test
  the connection to FRED.
- **A scikit-learn version warning when the model loads**: the bundle was saved with
  scikit-learn 1.9.1. It still loads; `pip install scikit-learn==1.9.1` silences the warning.

## Limitations

- A follow-on raise is a proxy for success, not an investor return.
- Covers US Regulation Crowdfunding companies only.
- Follow-on rates fell from 25% to 13% across the splits, so the model mildly over-predicts on recent data.
- The two strongest features (maximum raise, campaign length) may partly reflect the 2021 rule
  change that raised the crowdfunding cap.
- Growth, EV/Sales, base-share and dilution assumptions move recommendations more than the model's own uncertainty.
- Extraction accuracy, retrieval Recall@5 and citation correctness are implemented in
  `src/evaluation/` but not yet reported: they need the labelled deck set described in
  `data/evaluation/README.md`.

Never upload confidential pitch decks to a public demo.
