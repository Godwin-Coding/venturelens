# VentureLens dataset - data dictionary

One row = one Regulation Crowdfunding offering (an original Form C filing). Withdrawn offerings and offerings without a usable deadline are excluded. Money is in US dollars, ratios are decimals (0.25 = 25%), dates are YYYY-MM-DD, and blank cells mean missing.

## Identifier

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `offering_id` | string |  | SEC Reg CF data sets: FORM_C_SUBMISSION | SEC accession number of the original Form C filing. Unique row key. |
| `cik` | string |  | SEC Reg CF data sets: FORM_C_SUBMISSION | SEC Central Index Key of the issuer (leading zeros removed). Used to join all SEC sources. |
| `company_group_id` | string |  | Derived in build_dataset.py | Company identifier after linking the issuer with its crowdfunding vehicle (co-issuer) CIKs. Use it for grouped splits and de-duplication. |
| `company_name` | string |  | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | Legal name of the issuer (NAMEOFISSUER). |
| `sec_file_number` | string |  | SEC Reg CF data sets: FORM_C_SUBMISSION | SEC file number of the filing (FILE_NUMBER). |
| `filing_url` | string |  | Derived in build_dataset.py | EDGAR folder holding the filing and its PDF exhibits (pitch deck, offering memorandum). |
| `source_file` | string |  | Derived in build_dataset.py | Quarterly SEC zip the row came from, for traceability. |

## Dates

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `filing_date` | date | YYYY-MM-DD | SEC Reg CF data sets: FORM_C_SUBMISSION | Date the original Form C was filed. This is the prediction date: no feature uses information dated after it. |
| `filing_year` | integer | year | Derived in build_dataset.py | Calendar year of filing_date. |
| `deadline_date` | date | YYYY-MM-DD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Date by which the target amount must be raised; taken from the last amendment filed on or before the original deadline if it changed the deadline. |
| `deadline_extended` | 0/1 |  | Derived in build_dataset.py | 1 if an amendment moved the deadline later. |
| `campaign_length_days` | integer | days | Derived in build_dataset.py | deadline_date minus filing_date. |
| `n_amendments` | integer | count | Derived in build_dataset.py | Number of Form C/A amendments attached to this offering. |

## Company

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `state_or_country` | string | 2-letter code | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | Issuer's state (US) or country code (STATEORCOUNTRY). |
| `is_us_issuer` | 0/1 |  | Derived in build_dataset.py | 1 if state_or_country is a US state or territory. |
| `city` | string |  | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | Issuer's city. |
| `jurisdiction_of_incorporation` | string | 2-letter code | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | Where the company is legally registered (often DE). |
| `legal_status` | string |  | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | Organisation type, e.g. Corporation or Limited Liability Company. |
| `website` | string |  | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | Issuer's website as filed. |
| `has_coissuer` | 0/1 |  | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | 1 if the offering used a co-issuer (crowdfunding vehicle / SPV). The field only exists on filings from 2021, when vehicles were first allowed; earlier filings are 0. |
| `intermediary_name` | string |  | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | Funding portal or broker running the raise (e.g. Wefunder, Republic, StartEngine). |
| `intermediary_cik` | string |  | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | CIK of the intermediary. |

## Maturity

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `incorporation_date` | date | YYYY-MM-DD | SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION | Date the company was formed (DATEINCORPORATION). Blank if missing or implausible (before 1900 or after filing). |
| `company_age_months` | float | months | Derived in build_dataset.py | Months from incorporation_date to filing_date. |
| `flag_incorporation_date_invalid` | 0/1 |  | Derived in build_dataset.py | 1 if an incorporation date was filed but could not be parsed or was implausible. |
| `employees` | float | people | SEC Reg CF data sets: FORM_C_DISCLOSURE | Current number of employees (CURRENTEMPLOYEES). |
| `stage_bucket` | category |  | Derived in build_dataset.py | pre_revenue (revenue_recent_usd = 0), early_revenue (0 to < $1M), scaling_revenue (>= $1M), unknown (missing). Thresholds are a team choice. |
| `no_operating_history` | 0/1 |  | Derived in build_dataset.py | 1 if every most-recent-year financial field is 0 or missing (typical for newly formed issuers). Separates a true 0 from a real figure. |
| `financials_missing_count` | integer | count | Derived in build_dataset.py | How many of the 9 most-recent-year financial fields are missing. |

## Financials

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `total_assets_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Total assets, most recent fiscal year. |
| `total_assets_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Total assets, prior fiscal year. |
| `cash_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Cash and cash equivalents, most recent fiscal year. |
| `cash_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Cash and cash equivalents, prior fiscal year. |
| `receivables_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Accounts receivable, most recent fiscal year. |
| `receivables_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Accounts receivable, prior fiscal year. |
| `short_term_debt_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Short-term debt, most recent fiscal year. |
| `short_term_debt_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Short-term debt, prior fiscal year. |
| `long_term_debt_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Long-term debt, most recent fiscal year. |
| `long_term_debt_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Long-term debt, prior fiscal year. |
| `total_debt_recent_usd` | float | USD | Derived in build_dataset.py | Short-term plus long-term debt, most recent fiscal year. |
| `revenue_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Revenue, most recent fiscal year. |
| `revenue_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Revenue, prior fiscal year. |
| `revenue_growth` | float | ratio | Derived in build_dataset.py | (revenue_recent - revenue_prior) / revenue_prior; blank when prior revenue is 0 or missing. 0.5 = +50%. |
| `cogs_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Cost of goods sold, most recent fiscal year. |
| `cogs_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Cost of goods sold, prior fiscal year. |
| `gross_margin_recent` | float | ratio | Derived in build_dataset.py | (revenue - COGS) / revenue, most recent year; blank when revenue is 0. |
| `taxes_paid_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Taxes paid, most recent fiscal year. |
| `taxes_paid_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Taxes paid, prior fiscal year. |
| `net_income_recent_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Net income, most recent fiscal year (negative = loss). |
| `net_income_prior_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Net income, prior fiscal year. |
| `annual_net_burn_usd` | float | USD/year | Derived in build_dataset.py | Net loss of the most recent year as a positive number; 0 if profitable. |
| `runway_months_proxy` | float | months | Derived in build_dataset.py | (cash_recent + target_amount) / (annual_net_burn / 12). Blank if not burning cash. Proxy only: annual figures. |
| `debt_to_assets_recent` | float | ratio | Derived in build_dataset.py | total_debt_recent / total_assets_recent. |

## Funding Ask

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `target_amount_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Minimum (target) amount the company must raise (OFFERINGAMOUNT). |
| `max_amount_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Maximum amount the company will accept (MAXIMUMOFFERINGAMOUNT). |
| `max_to_target_ratio` | float | ratio | Derived in build_dataset.py | max_amount / target_amount. |
| `oversubscription_accepted` | 0/1 |  | SEC Reg CF data sets: FORM_C_DISCLOSURE | 1 if the company accepts investment above the target. |

## Deal Terms

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `security_type` | category |  | Derived in build_dataset.py | Cleaned security type: equity, safe, convertible_note, debt, revenue_share or other, from the filed type and its 'Other' description. |
| `security_type_raw` | string |  | SEC Reg CF data sets: FORM_C_DISCLOSURE | Security type as filed (Common Stock, Preferred Stock, Debt, Other). |
| `security_type_other_desc` | string |  | SEC Reg CF data sets: FORM_C_DISCLOSURE | Free-text description when the filed type is 'Other'. |
| `price_per_security_usd` | float | USD | SEC Reg CF data sets: FORM_C_DISCLOSURE | Price per security. For SAFEs/notes this is often a nominal $1 and does NOT reveal the valuation cap. |
| `num_securities_offered` | float | count | SEC Reg CF data sets: FORM_C_DISCLOSURE | Number of securities offered at the target amount. |
| `intermediary_fee_pct` | float | % of raise | Derived in build_dataset.py | Portal commission parsed from COMPENSATIONAMOUNT text when stated as a percentage (0 to 30); blank otherwise. |

## History

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `prior_regcf_offerings` | integer | count | Derived in build_dataset.py | Earlier non-withdrawn Form C offerings by the same company, filed before this filing_date. |
| `prior_formd_raises` | integer | count | Derived in build_dataset.py | Earlier Form D notices with money sold by the same company, filed before this filing_date. |

## Market

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `market_data_date` | date | YYYY-MM-DD | FRED (Federal Reserve Bank of St. Louis) | Date of the NASDAQ observation used (latest on or before filing_date). |
| `nasdaq_close` | float | index points | FRED (Federal Reserve Bank of St. Louis) series NASDAQCOM | NASDAQ Composite close on market_data_date. |
| `nasdaq_return_3m` | float | ratio | FRED (Federal Reserve Bank of St. Louis) series NASDAQCOM | NASDAQ Composite return over the 91 days before filing_date. |
| `nasdaq_return_12m` | float | ratio | FRED (Federal Reserve Bank of St. Louis) series NASDAQCOM | NASDAQ Composite return over the 365 days before filing_date. |
| `vix_close` | float | index points | FRED (Federal Reserve Bank of St. Louis) series VIXCLS | CBOE VIX volatility index, latest close on or before filing_date. |
| `treasury_10y_yield_pct` | float | percent | FRED (Federal Reserve Bank of St. Louis) series DGS10 | 10-year US Treasury yield, latest on or before filing_date. |
| `fed_funds_rate_pct` | float | percent | FRED (Federal Reserve Bank of St. Louis) series FEDFUNDS | Effective federal funds rate (monthly), latest month on or before filing_date. |

## Label

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `label_window_end` | date | YYYY-MM-DD | Derived in build_dataset.py | deadline_date + 24 months: end of the follow-on observation window. |
| `label_window_complete` | 0/1 |  | Derived in build_dataset.py | 1 if the whole 24-month window is covered by the data (label_window_end <= data cutoff). Labels are blank when 0. |
| `followon_raise_24m` | 0/1 or blank |  | Derived from SEC Reg CF + Form D data sets | PRIMARY LABEL. 1 if the company filed a new non-withdrawn Form C, or a new Form D reporting money sold, after deadline_date and within 24 months; 0 if not; blank if the window is incomplete. |
| `followon_formd_24m` | 0/1 or blank |  | Derived from SEC Reg CF + Form D data sets | Stricter variant: follow-on Form D with money sold only (a private raise that actually closed). |
| `followon_formc_24m` | 0/1 or blank |  | Derived from SEC Reg CF + Form D data sets | Variant: follow-on Reg CF offering only (a new raise attempt). |
| `followon_first_date` | date | YYYY-MM-DD | Derived from SEC Reg CF + Form D data sets | Filing date of the first follow-on event in the window. Filled even when the window is incomplete (useful for survival models). |
| `followon_first_form` | category |  | Derived from SEC Reg CF + Form D data sets | FORM_C or FORM_D: form type of the first follow-on event. |
| `followon_first_accession` | string |  | Derived from SEC Reg CF + Form D data sets | Accession number of the first follow-on filing, so each positive label can be checked on EDGAR. |
| `followon_first_cik` | string |  | Derived from SEC Reg CF + Form D data sets | CIK under which the first follow-on filing was made (the company itself or its linked crowdfunding vehicle). |
| `followon_match_method` | category |  | Derived in build_dataset.py | How the follow-on filing was linked: cik (same SEC identifier, incl. crowdfunding-vehicle link) or name_state (exact normalised legal name + same state). |
| `months_to_followon` | float | months | Derived in build_dataset.py | Months from deadline_date to followon_first_date. |

## Quality

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `flag_max_below_target` | 0/1 |  | Derived in build_dataset.py | 1 if the filed maximum is below the target (filing error). |
| `flag_deadline_before_filing` | 0/1 |  | Derived in build_dataset.py | 1 if deadline_date is earlier than filing_date (filing error). |
| `flag_target_implausible` | 0/1 |  | Derived in build_dataset.py | 1 if the target amount is under $1,000 (almost certainly a filing error, e.g. $0.01); max_to_target_ratio is unreliable for these rows. |
| `flag_negative_values` | 0/1 |  | Derived in build_dataset.py | 1 if a field that cannot be negative (employees, amounts, assets, cash, revenue) is negative. |

## Split

| Column | Type | Unit | Source | Meaning |
| --- | --- | --- | --- | --- |
| `split` | category |  | Derived in build_dataset.py | train (company's first deadline 2016-2021), validation (2022), test (2023-01-01 to data cutoff minus 24 months), unlabelled_recent (later). Grouped by company_group_id so no company spans two splits. Train/evaluate only on rows with a non-blank label. |
