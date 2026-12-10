# VentureLens

VentureLens is an evidence-grounded startup screening and investment-sizing prototype. It:

- reads one or more PDF/PPTX pitch decks with local OCR and optional vision extraction;
- prefills an auditable startup/deal questionnaire with page or slide evidence;
- estimates a calibrated probability of an observed follow-on raise within 24 months;
- reports a 10th–90th percentile bootstrap prediction range and model influences;
- calculates bear/base/bull ROI per dollar using dilution and versioned Damodaran EV/Sales data;
- applies completeness-adjusted, fractional Kelly sizing with portfolio and round caps;
- validates funding allocation and produces a cited evidence memo using BM25 or optional hybrid retrieval;
- explicitly saves structured audit cases to local SQLite without storing deck bytes/full text.

It is a research decision-support prototype, not financial advice, and does not execute or
approve investments.

## Run the app

```bash
pip install -r requirements.txt
streamlit run src/app/app.py
```

For optional dense FAISS retrieval:

```bash
pip install -r requirements-rag.txt
```

Configure optional vision and AI memo generation by copying `.env.example` to `.env` and
adding an OpenAI API key. Deck material is sent externally only after the relevant user action.

## Implemented proposal flow

`deck + questionnaire → derived features → calibrated ML probability → ROI scenarios → capped Kelly sizing → cited memo + audit record`

The official January 2026 Damodaran US industry table is versioned under `data/reference/`.
The app can load current NASDAQ, VIX, Treasury and federal-funds observations from FRED.
Evaluation functions for extraction accuracy, Recall@5, citation correctness and sizing backtests
are included. Numerical extraction/retrieval claims remain pending until the labelled evaluation
set described in `data/evaluation/README.md` is supplied.

## Training dataset: how to build it

`build_dataset.py` downloads the public data, joins it on the SEC company identifier (CIK), builds the follow-on label, runs 16 quality checks and writes the dataset. One row = one Regulation Crowdfunding offering.

## Run it (about 15 to 30 minutes the first time)

```bash
pip install -r requirements.txt            # pandas, numpy, requests
export SEC_USER_AGENT="Your Name your.email@u.nus.edu"   # Windows PowerShell: $env:SEC_USER_AGENT="Your Name your.email@u.nus.edu"
python build_dataset.py
```

The SEC requires automated requests to identify a person and an email address. The script will not start without `SEC_USER_AGENT`.

## What you get in `output/`

| File | What it is |
| --- | --- |
| `venturelens_dataset.csv` | The dataset: one row per offering, 87 columns |
| `data_dictionary.csv` / `.md` | What every column means, its unit and its source |
| `data_quality_report.md` | Check results, row counts at each step, label rate by year, missing values, and 20 positive labels to spot-check on EDGAR |
| `run_manifest.json` | Every source URL, the file's SHA-256 hash and the data cutoff, so the run can be reproduced |

If any quality check fails, the script still writes the report but **not** the CSV, and exits with code 1. Read the report before deciding to override with `--allow-check-failures`.

## Downloads, rate limits and re-runs

- About 95 quarterly zip files (Reg CF from 2016 Q2, Form D from 2014 Q1) plus 4 FRED series.
- Requests are spaced at most 4 per second to the SEC (limit: 10), with automatic retries and exponential backoff on 429/5xx errors. `Retry-After` headers are honoured.
- An SEC throttling page returned in place of a file is detected and re-downloaded. Every zip is integrity-checked.
- Files are cached in `data_cache/`. A re-run only fetches what is missing. `python build_dataset.py --offline` rebuilds from the cache with no network.
- On a 403 from the SEC, the script waits 60 and then 120 seconds before giving up with a clear message. Check your `SEC_USER_AGENT`, wait 10 minutes, and run again; finished downloads are kept.
- Optional: set `FRED_API_KEY` to use the official FRED API instead of the public CSV download. The results are the same.

## How sources are tallied into one row

| Data | Source | Joined on |
| --- | --- | --- |
| Company profile, maturity, financials, funding ask, deal terms | SEC Reg CF data sets: `FORM_C_SUBMISSION`, `FORM_C_ISSUER_INFORMATION`, `FORM_C_DISCLOSURE` | Accession number (same filing) |
| Amendments and withdrawals | Same data sets (Form C/A, C-W) | Same CIK and SEC file number, else the latest earlier Form C by the same CIK |
| Crowdfunding vehicles (SPVs) | `FORM_C_COISSUER_INFORMATION` | Co-issuer CIK linked to the issuer (vehicles shared by several companies are ignored) |
| Follow-on raises (label) | SEC Form D data sets + later Form C filings | CIK; fallback: exact normalised legal name + same state, only when unambiguous |
| Market context | FRED: NASDAQCOM, VIXCLS, DGS10, FEDFUNDS | Latest observation on or before the filing date |

## Before modelling

- Train and evaluate only on rows where `followon_raise_24m` is not blank. Use the `split` column, which already keeps each company in one split.
- Log-transforming and winsorising money columns belongs in the model pipeline, fitted on the training split only, so it is not applied in the CSV.
- Industry and Damodaran multiples are a separate later step. They need the business description from each filing's PDF.
