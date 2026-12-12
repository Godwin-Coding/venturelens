"""VentureLens Streamlit MVP.

Run from the repository root with:
    streamlit run src/app/app.py

The ML model estimates the probability of an observed follow-on raise within
24 months. Revenue projections are editable scenarios, not ML predictions.
"""
from __future__ import annotations

import sys
import os
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
SRC_DIR = ROOT / "src"
MODEL_DIR = ROOT / "src" / "model"
MODEL_PATH = ROOT / "model_output" / "model_bundle.joblib"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(MODEL_DIR))

from extraction.extractor import extract_fields  # noqa: E402
from extraction.document_parser import compress_pdf, count_pdf_pages, parse_deck  # noqa: E402
from extraction.presentation_parser import count_pptx_slides, parse_presentation  # noqa: E402
from extraction.vision_extractor import available as vision_available  # noqa: E402
from extraction.vision_extractor import extract_with_vision  # noqa: E402
from data.market_data import latest_market_context  # noqa: E402
from audit.case_store import save_case  # noqa: E402
from evidence.retrieval import (  # noqa: E402
    HybridRetriever, chunk_pages, cited_evidence_memo, llm_cited_evidence_memo,
)
from finance.investment_engine import (  # noqa: E402
    build_scenarios,
    funding_allocation_checks,
    size_investment,
)
from finance.industry_data import load_damodaran_multiples, multiple_for_industry  # noqa: E402

st.set_page_config(page_title="VentureLens", page_icon="🔭", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stHeaderActionElements"],
    a.anchor-link,
    #MainMenu,
    footer {
        display: none !important;
    }
    .stApp {
        background: #f5f7fb;
        color: #172033;
    }
    .block-container {
        max-width: 1280px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e3e8f0;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 4px 16px rgba(28, 43, 70, 0.05);
    }
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stForm"],
    .stDataFrame {
        background: white;
        border-radius: 12px;
    }
    button[data-baseweb="tab"] {
        font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_LABELS = {
    "max_amount_usd": "maximum raise",
    "campaign_length_days": "campaign length",
    "prior_formd_raises": "previous private raises",
    "prior_regcf_offerings": "previous crowdfunding raises",
    "net_income_prior_usd": "prior net income",
    "net_income_recent_usd": "recent net income",
    "cash_recent_usd": "cash available",
    "revenue_prior_usd": "prior revenue",
    "revenue_recent_usd": "recent revenue",
    "total_assets_recent_usd": "total assets",
    "employees": "headcount",
    "nasdaq_return_3m": "3-month NASDAQ return",
    "nasdaq_return_12m": "12-month NASDAQ return",
    "vix_close": "market volatility (VIX)",
    "treasury_10y_yield_pct": "10-year Treasury yield",
    "fed_funds_rate_pct": "federal funds rate",
}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_industry_table() -> pd.DataFrame:
    path = ROOT / "data" / "reference" / "damodaran_psdata_2026.xls"
    return load_damodaran_multiples(path) if path.exists() else pd.DataFrame()


@st.cache_data(ttl=60 * 60 * 6)
def load_latest_market_context() -> dict:
    return latest_market_context()


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if pd.notna(numerator) and pd.notna(denominator) and denominator else np.nan


def numeric_or_nan(value) -> float:
    return np.nan if value is None else float(value)


def configured_vision_api_key() -> str | None:
    return os.environ.get("OPENAI_API_KEY")


def build_feature_row(values: dict) -> pd.DataFrame:
    revenue_recent = values["revenue_recent_usd"]
    revenue_prior = values["revenue_prior_usd"]
    net_income = values["net_income_recent_usd"]
    cash = values["cash_recent_usd"]
    target = values["target_amount_usd"]
    assets = values["total_assets_recent_usd"]
    debt = values["total_debt_recent_usd"]
    annual_burn = max(-net_income, 0) if pd.notna(net_income) else np.nan

    if pd.isna(revenue_recent):
        stage = "unknown"
    elif revenue_recent <= 0:
        stage = "pre_revenue"
    elif revenue_recent < 1_000_000:
        stage = "early_revenue"
    else:
        stage = "scaling_revenue"

    row = {
        **values,
        "revenue_growth": safe_div(revenue_recent - revenue_prior, revenue_prior),
        "runway_months_proxy": safe_div(cash + target, annual_burn / 12),
        "debt_to_assets_recent": safe_div(debt, assets),
        "max_to_target_ratio": safe_div(values["max_amount_usd"], target),
        "stage_bucket": stage,
        "no_operating_history": int(
            revenue_recent == 0 and revenue_prior == 0 and assets == 0 and cash == 0
        ),
    }
    return pd.DataFrame([row])


def scenario_table(current_revenue: float, rates: dict[str, float]) -> pd.DataFrame:
    records = []
    for scenario, rate in rates.items():
        record = {"Scenario": scenario, "Annual growth": rate}
        for year in (1, 3, 5):
            record[f"Year {year} revenue"] = current_revenue * (1 + rate) ** year
        records.append(record)
    return pd.DataFrame(records)


def explanation_label(name: str) -> str:
    base = name.replace("_missing", "").split("=")[0]
    return FEATURE_LABELS.get(base, base.replace("_", " "))


def reset_case() -> None:
    next_case = int(st.session_state.get("_case_id", 0)) + 1
    st.session_state.clear()
    st.session_state["_case_id"] = next_case


case_id = int(st.session_state.get("_case_id", 0))


def case_key(name: str) -> str:
    return f"case_{case_id}_{name}"


st.title("VentureLens")
st.caption("Startup investment screening dashboard")

default_workspace_tab = st.session_state.pop("_open_tab_after_submit", "Input")
st.caption("1. Input  →  2. Extracted details  →  3. Generated results")
input_tab, extracted_tab, results_tab = st.tabs(
    ["Input", "Extracted details", "Generated results"],
    default=default_workspace_tab,
    width="stretch",
)
intake_tab = input_tab
startup_tab = deal_tab = extracted_tab

with intake_tab:
    st.subheader("Deck and notes")
    st.caption("Start a case by adding the startup's pitch materials and any meeting notes.")
    with st.form(case_key("deck_notes_form"), clear_on_submit=False):
        company_name = st.text_input("Company name", placeholder="Example Labs", key=case_key("company_name"))
        decks = st.file_uploader(
            "Pitch decks", type=["pdf", "pptx"], accept_multiple_files=True,
            help="Upload one or more PDF/PowerPoint files, up to 40 pages/slides per file",
            key=case_key("deck"),
        )
        notes = st.text_area(
            "Analyst or meeting notes",
            placeholder="Paste observations, concerns, founder answers, or diligence notes…",
            height=150,
            key=case_key("notes"),
        )
        transcript = st.text_area(
            "Pitch transcript (optional)",
            placeholder="Paste a speech-to-text transcript here for presentation or evidence review…",
            height=180,
            help="Audio transcription is not included yet; pasted transcript text is supported.",
            key=case_key("transcript"),
        )
        vision_consent = st.toggle(
            "AI-enhanced scan (paid API)",
            value=False,
            help=(
                "OFF uses local text extraction and OCR only. ON also sends rendered deck "
                "pages to the configured OpenAI vision model and incurs API usage charges."
            ),
            key=case_key("vision_consent"),
        )
        st.caption(
            "OFF — local OCR only; no OpenAI charge.  |  "
            "ON — stronger chart/image understanding; deck pages are sent externally and API charges apply."
        )
        intake_submitted = st.form_submit_button(
            "Scan & extract details",
            type="primary",
            width="stretch",
        )

    if intake_submitted:
        deck_names = [deck.name for deck in decks]
        submitted = {
            "company_name": company_name.strip(),
            "deck_name": ", ".join(deck_names),
            "deck_names": deck_names,
            "decks": [],
            "deck_text": "",
            "deck_pages": 0,
            "notes": notes.strip(),
            "transcript": transcript.strip(),
            "error": "",
            "extracted": {},
            "conflicts": [],
            "evidence_documents": [],
            "ocr_pages": [],
            "warnings": [],
            "extraction_mode": "local text + OCR",
            "original_bytes": sum(deck.size for deck in decks),
            "processed_bytes": sum(deck.size for deck in decks),
            "compressed": False,
            "unit_label": "pages/slides",
            "source_label": "Deck page/slide",
        }
        combined_text = []
        vision_batches = []
        successfully_parsed = 0
        for deck in decks:
            try:
                deck_bytes = deck.getvalue()
                is_pptx = Path(deck.name).suffix.lower() == ".pptx"
                page_count = count_pptx_slides(deck_bytes) if is_pptx else count_pdf_pages(deck_bytes)
                unit_label = "slides" if is_pptx else "pages"
                source_label = f"{deck.name} · {'Slide' if is_pptx else 'Page'}"
                if page_count > 40:
                    raise ValueError(
                        f"{deck.name} has {page_count} {unit_label}. The upload limit is 40 {unit_label}; "
                        "reduce the deck before submitting."
                    )
                if page_count == 40:
                    st.info(
                        f"{deck.name}: 40-{unit_label[:-1]} upload limit reached. "
                        f"Starting scan of all 40 {unit_label}."
                    )
                original_size = len(deck_bytes)
                processed_size = original_size
                was_compressed = False
                if not is_pptx and len(deck_bytes) > 25 * 1024 * 1024:
                    st.info(
                        f"{deck.name} is {len(deck_bytes) / 1024 / 1024:.1f} MB. "
                        "Automatically compressing it before scanning…"
                    )
                    with st.spinner("Compressing large pitch deck…"):
                        compressed = compress_pdf(deck_bytes, target_bytes=25 * 1024 * 1024)
                    deck_bytes = compressed.data
                    processed_size = compressed.compressed_bytes
                    was_compressed = compressed.compressed
                    submitted["processed_bytes"] += processed_size - original_size
                    submitted["compressed"] = submitted["compressed"] or was_compressed
                    if len(deck_bytes) > 25 * 1024 * 1024:
                        raise ValueError(
                            f"Automatic compression reduced the deck to "
                            f"{len(deck_bytes) / 1024 / 1024:.1f} MB, which is still above "
                            "the 25 MB processing limit. Reduce image resolution and try again."
                        )
                    st.success(
                        f"Compressed from {compressed.original_bytes / 1024 / 1024:.1f} MB "
                        f"to {compressed.compressed_bytes / 1024 / 1024:.1f} MB."
                    )
                with st.spinner(f"Rendering {unit_label} and running local OCR…"):
                    parsed = (
                        parse_presentation(deck_bytes, max_slides=40)
                        if is_pptx else parse_deck(deck_bytes, max_pages=40)
                    )
                successfully_parsed += 1
                submitted["deck_pages"] += len(parsed.pages)
                submitted["ocr_pages"].extend(
                    f"{deck.name} · {number}" for number in parsed.ocr_pages
                )
                submitted["warnings"].extend(
                    f"{deck.name}: {warning}" for warning in parsed.warnings
                )
                combined_text.append(f"===== {deck.name} =====\n{parsed.full_text}")
                submitted["decks"].append({
                    "name": deck.name,
                    "pages": len(parsed.pages),
                    "unit_label": unit_label,
                    "ocr_count": len(parsed.ocr_pages),
                    "original_bytes": original_size,
                    "processed_bytes": processed_size,
                    "compressed": was_compressed,
                })
                submitted["evidence_documents"].append((deck.name, parsed.pages))
                local_fields = extract_fields(parsed.pages, source_label=source_label)
                for field, result in local_fields.items():
                    existing = submitted["extracted"].get(field)
                    if existing and existing["value"] != result["value"]:
                        submitted["conflicts"].append({
                            "field": field, "kept": existing, "alternative": result,
                        })
                    else:
                        submitted["extracted"].setdefault(field, result)
                vision_batches.append((deck.name, parsed.page_images, source_label))
            except Exception as exc:
                submitted["warnings"].append(f"{deck.name} could not be read: {exc}")
        submitted["deck_text"] = "\n\n".join(combined_text)
        if decks and successfully_parsed == 0:
            submitted["error"] = "None of the uploaded pitch decks could be read"
        if not submitted["error"]:
            if submitted["notes"]:
                submitted["evidence_documents"].append(
                    ("Analyst / meeting notes", [submitted["notes"]])
                )
            if submitted["transcript"]:
                submitted["evidence_documents"].append(
                    ("Pitch transcript", [submitted["transcript"]])
                )
            supporting_fields = extract_fields(
                [], submitted["notes"], submitted["transcript"]
            )
            for field, result in supporting_fields.items():
                existing = submitted["extracted"].get(field)
                if existing and existing["value"] != result["value"]:
                    submitted["conflicts"].append({
                        "field": field, "kept": existing, "alternative": result,
                    })
                else:
                    submitted["extracted"].setdefault(field, result)
            if vision_consent:
                vision_api_key = configured_vision_api_key()
                if not vision_available(vision_api_key):
                    submitted["warnings"].append(
                        "Vision AI was requested but OPENAI_API_KEY is not configured; local OCR was used"
                    )
                elif not vision_batches:
                    submitted["warnings"].append("Vision AI requires a readable uploaded deck")
                else:
                    for deck_name, page_images, source_label in vision_batches:
                        try:
                            with st.spinner(f"Analysing {deck_name} with schema-constrained vision AI…"):
                                vision_fields = extract_with_vision(
                                    page_images, api_key=vision_api_key,
                                    source_label=source_label,
                                )
                            submitted["extracted"].update(vision_fields)
                            submitted["extraction_mode"] = "local OCR + multimodal vision"
                        except Exception as exc:
                            message = str(exc)
                            if "credit_balance_exhausted" in message or "insufficient_quota" in message:
                                submitted["warnings"].append(
                                    "Vision extraction could not run because the OpenAI API project has "
                                    "no remaining credits. Add API billing credits, then submit the decks again."
                                )
                                break
                            submitted["warnings"].append(
                                f"Vision extraction failed for {deck_name}; local OCR was used: {message}"
                            )
            widget_map = {
                "founded": "founded",
                "employees": "employees",
                "revenue_recent_usd": "revenue_recent",
                "revenue_prior_usd": "revenue_prior",
                "net_income_recent_usd": "net_income_recent",
                "cash_recent_usd": "cash_recent",
                "total_assets_recent_usd": "assets_recent",
                "short_debt": "short_debt",
                "long_debt": "long_debt",
                "target_amount_usd": "target",
                "max_amount_usd": "maximum",
                "campaign_length_days": "campaign_days",
                "security_type": "security_type",
            }
            for field, result in submitted["extracted"].items():
                widget_name = widget_map.get(field)
                if not widget_name:
                    continue
                widget_key = case_key(widget_name)
                value = result["value"]
                if field == "founded":
                    value = date.fromisoformat(value)
                if st.session_state.get(widget_key) in (None, ""):
                    st.session_state[widget_key] = value
        st.session_state["submitted_materials"] = submitted
        if not submitted["error"]:
            st.session_state["_open_tab_after_submit"] = "Extracted details"
            st.rerun()

    submitted_materials = st.session_state.get("submitted_materials", {})
    deck_text = submitted_materials.get("deck_text", "")
    if submitted_materials:
        if submitted_materials.get("error"):
            st.error(f"The deck could not be read: {submitted_materials['error']}")
        else:
            evidence_count = sum(bool(submitted_materials.get(k)) for k in ("deck_name", "notes", "transcript"))
            extracted_count = len(submitted_materials.get("extracted", {}))
            st.success(
                f"Submitted successfully · {evidence_count} evidence item(s) received · "
                f"{extracted_count} field(s) extracted"
            )
            st.caption(f"Extraction mode: {submitted_materials.get('extraction_mode', 'local text + OCR')}")
            for warning in submitted_materials.get("warnings", []):
                st.warning(warning)
    if submitted_materials.get("deck_name") and not submitted_materials.get("error"):
        for deck_summary in submitted_materials.get("decks", []):
            st.caption(
                f"{deck_summary['name']} · {deck_summary['pages']} {deck_summary['unit_label']} · "
                f"OCR scanned {deck_summary['ocr_count']} {deck_summary['unit_label']}"
            )
        st.caption(
            f"{len(submitted_materials.get('decks', []))} deck(s) · "
            f"{submitted_materials['deck_pages']} total pages/slides · "
            f"{len(deck_text):,} readable deck characters"
        )
        if submitted_materials.get("compressed"):
            st.caption(
                f"Automatically compressed: "
                f"{submitted_materials['original_bytes'] / 1024 / 1024:.1f} MB → "
                f"{submitted_materials['processed_bytes'] / 1024 / 1024:.1f} MB"
            )
        if not deck_text.strip():
            st.warning("No readable text was found after local text extraction and OCR.")

with startup_tab:
    details_heading, details_help = st.columns([5, 1])
    with details_heading:
        st.subheader("Startup and deal details")
    with details_help:
        with st.popover("ⓘ", width="stretch"):
            st.markdown(
                "All 16 starred startup and deal fields are required before results are generated. "
                "The pitch deck can prefill supported fields, but every extracted value must be reviewed. "
                "If a value is genuinely unknown, obtain or verify it rather than inventing it."
            )
            st.markdown("**Helps predict:** follow-on fundraising probability within 24 months.")
            st.markdown("**Derived model measurements:**")
            st.latex(r"growth=(R_{recent}-R_{prior})/R_{prior}")
            st.latex(r"runway=(cash+target)/(annual\ burn/12)")
            st.latex(r"leverage=debt/assets,\quad raise\ ratio=max/target")
    st.caption(
        "* Required. Complete every starred field before generating results. Your uploaded pitch "
        "deck can auto-fill supported fields; review them and complete anything still marked NIL."
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        founded = st.date_input("Founding date *", value=None, max_value=date.today(), key=case_key("founded"))
        company_age_months = (np.nan if founded is None else
                              max(0, (date.today().year - founded.year) * 12 + date.today().month - founded.month))
        employees = st.number_input("Employees *", min_value=0, value=None, step=1, placeholder="NIL", key=case_key("employees"))
        prior_regcf = st.number_input("Previous crowdfunding offerings *", min_value=0, value=None, step=1, placeholder="NIL", key=case_key("prior_regcf"))
        prior_formd = st.number_input("Previous private raises (Form D) *", min_value=0, value=None, step=1, placeholder="NIL", key=case_key("prior_formd"))
    with c2:
        revenue_recent = st.number_input("Most recent annual revenue (USD) *", min_value=0.0, value=None, step=10_000.0, placeholder="NIL", key=case_key("revenue_recent"))
        revenue_prior = st.number_input("Prior annual revenue (USD) *", min_value=0.0, value=None, step=10_000.0, placeholder="NIL", key=case_key("revenue_prior"))
        net_income_recent = st.number_input("Most recent annual net income (USD) *", value=None, step=10_000.0, placeholder="NIL", key=case_key("net_income_recent"))
        net_income_prior = st.number_input("Prior annual net income (USD) *", value=None, step=10_000.0, placeholder="NIL", key=case_key("net_income_prior"))
    with c3:
        cash_recent = st.number_input("Cash (USD) *", min_value=0.0, value=None, step=10_000.0, placeholder="NIL", key=case_key("cash_recent"))
        assets_recent = st.number_input("Total assets (USD) *", min_value=0.0, value=None, step=10_000.0, placeholder="NIL", key=case_key("assets_recent"))
        short_debt = st.number_input("Short-term debt (USD) *", min_value=0.0, value=None, step=5_000.0, placeholder="NIL", key=case_key("short_debt"))
        long_debt = st.number_input("Long-term debt (USD) *", min_value=0.0, value=None, step=5_000.0, placeholder="NIL", key=case_key("long_debt"))
        st.caption("Both debt fields together count as one completed Total debt field.")
    with c4:
        target = st.number_input("Target raise (USD) *", min_value=1.0, value=None, step=10_000.0, placeholder="NIL", key=case_key("target"))
        maximum = st.number_input("Maximum raise (USD) *", min_value=1.0, value=None, step=10_000.0, placeholder="NIL", key=case_key("maximum"))
        campaign_days = st.number_input("Campaign length (days) *", min_value=1, value=None, step=1, placeholder="NIL", key=case_key("campaign_days"))
        security_type = st.selectbox(
            "Security type *",
            ["equity", "safe", "convertible_note", "debt", "revenue_share", "other"],
            index=None,
            placeholder="NIL",
            key=case_key("security_type"),
        )
        oversubscription = st.selectbox(
            "Oversubscription accepted *", ["Yes", "No"], index=None,
            placeholder="NIL", key=case_key("oversubscription"),
        )

with deal_tab:
    st.divider()
    assumptions_heading, assumptions_help = st.columns([5, 1])
    with assumptions_heading:
        st.subheader("External market data and analyst assumptions")
    with assumptions_help:
        with st.popover("ⓘ Predicts / formulas", width="stretch"):
            st.markdown("**External market data helps predict:** follow-on fundraising probability.")
            st.latex(r"p=Isotonic\left(\frac{1}{1+e^{-(\beta_0+\sum_i\beta_i x_i)}}\right)")
            st.markdown("**Growth assumptions calculate:** future scenario revenue and ROI inputs.")
            st.latex(r"R_t=R_0(1+g)^t")
            st.caption("Growth assumptions do not change the follow-on probability.")
    st.caption(
        "These values are not extracted startup facts. Market conditions come from FRED; "
        "growth, valuation, ROI and Kelly settings are editable analyst assumptions."
    )
    d2, d3 = st.columns(2)
    with d2:
        st.markdown("**External market data (FRED)**")
        st.caption("Public market conditions used only by the follow-on fundraising model.")
        if st.button("Auto-fill latest market conditions from FRED", key=case_key("load_fred"), width="stretch"):
            try:
                latest_market = load_latest_market_context()
                for field, widget in {
                    "nasdaq_return_3m": "nasdaq_3m",
                    "nasdaq_return_12m": "nasdaq_12m",
                    "vix_close": "vix",
                    "treasury_10y_yield_pct": "treasury",
                    "fed_funds_rate_pct": "fed_funds",
                }.items():
                    st.session_state[case_key(widget)] = latest_market[field]
                st.session_state[case_key("market_as_of")] = latest_market["as_of"]
                st.rerun()
            except Exception as exc:
                st.error(f"Latest FRED values could not be loaded: {exc}")
        nasdaq_3m = st.number_input("NASDAQ return, previous 3 months", value=None, step=0.01, format="%.3f", placeholder="NIL", key=case_key("nasdaq_3m"))
        nasdaq_12m = st.number_input("NASDAQ return, previous 12 months", value=None, step=0.01, format="%.3f", placeholder="NIL", key=case_key("nasdaq_12m"))
        vix = st.number_input("VIX", min_value=0.0, value=None, step=0.5, placeholder="NIL", key=case_key("vix"))
        treasury = st.number_input("10-year Treasury yield (%)", min_value=0.0, value=None, step=0.1, placeholder="NIL", key=case_key("treasury"))
        fed_funds = st.number_input("Federal funds rate (%)", min_value=0.0, value=None, step=0.1, placeholder="NIL", key=case_key("fed_funds"))
        market_as_of = st.session_state.get(case_key("market_as_of"))
        st.caption(
            f"Loaded from FRED as of {market_as_of}." if market_as_of
            else "Enter manually or load the latest public FRED observations."
        )
    with d3:
        growth_heading, growth_help = st.columns([4, 1])
        with growth_heading:
            st.markdown("**Analyst revenue-growth assumptions**")
        with growth_help:
            with st.popover("ⓘ", width="stretch"):
                st.markdown("**Calculates:** bear/base/bull future revenue used in ROI scenarios.")
                st.latex(r"R_t=R_0(1+g)^t")
                st.caption("These are editable assumptions, not predictions from the ML model.")
        st.caption("Editable scenarios used by revenue and ROI calculations—not extracted facts.")
        bear_growth = st.number_input("Bear annual revenue growth (%)", value=None, placeholder="NIL", key=case_key("bear_growth"))
        base_growth = st.number_input("Base annual revenue growth (%)", value=None, placeholder="NIL", key=case_key("base_growth"))
        bull_growth = st.number_input("Bull annual revenue growth (%)", value=None, placeholder="NIL", key=case_key("bull_growth"))
        st.caption("These are editable scenarios, not outputs from the follow-on model.")

    st.divider()
    investment_heading, investment_help = st.columns([5, 1])
    with investment_heading:
        st.markdown("### Investment return and recommended-amount assumptions")
    with investment_help:
        with st.popover("ⓘ What these inputs do", width="stretch"):
            st.markdown(
                """
                - **Investor budget:** converts the recommended percentage into dollars.
                - **Valuation or cap:** estimates how much ownership $1 buys.
                - **Amount already raised:** limits the recommendation to remaining round capacity.
                - **Horizon, growth and EV/Sales:** estimate future revenue and exit value.
                - **Dilution and future rounds:** reduce ownership before exit.
                - **Base/bull split and bear recovery:** set scenario probabilities and downside proceeds.
                - **Fractional Kelly and portfolio cap:** reduce and limit the final budget allocation.
                """
            )
            st.markdown("**Calculates:** ownership, exit value, return per $1, expected multiple and recommended amount.")
            st.latex(r"o_{exit}=(I/V)(1-d)^n")
            st.latex(r"V_{exit}=R_T\times EV/Sales,\quad M=proceeds/I")
            st.latex(r"E[M]=\sum_s\pi_sM_s")
            st.latex(r"f_{rec}=\min(k\,c\,f^*,\ portfolio\ cap)")
            st.caption("These calculations do not change the follow-on probability.")
    st.caption(
        "Use these inputs to estimate return per $1 and a capped recommended investment amount. "
        "They do not change the follow-on fundraising probability."
    )
    r1, r2, r3 = st.columns(3)
    with r1:
        investor_budget = st.number_input(
            "Investor budget (USD)", min_value=0.0, value=None, step=10_000.0,
            placeholder="Required for sizing", key=case_key("investor_budget"),
        )
        valuation_or_cap = st.number_input(
            "Post-money valuation or SAFE/note cap (USD)", min_value=1.0, value=None,
            step=100_000.0, placeholder="Required for ROI", key=case_key("valuation_or_cap"),
        )
        amount_already_raised = st.number_input(
            "Amount already raised in this round (USD)", min_value=0.0, value=0.0,
            step=10_000.0, key=case_key("amount_already_raised"),
        )
        investment_horizon = st.number_input(
            "Investment horizon (years)", min_value=1, max_value=15, value=5,
            step=1, key=case_key("investment_horizon"),
        )
    with r2:
        industry_table = load_industry_table()
        industry_options = industry_table["industry"].tolist() if not industry_table.empty else ["Custom"]
        default_industry = (
            industry_options.index("Healthcare Products")
            if "Healthcare Products" in industry_options else 0
        )
        industry = st.selectbox(
            "Damodaran industry", industry_options, index=default_industry,
            key=case_key("industry"),
            help="January 2026 US industry table, versioned in data/reference.",
        )
        reference_ev_sales = (
            multiple_for_industry(industry_table, industry)
            if not industry_table.empty else 4.0
        )
        st.caption(f"Damodaran reference EV/Sales: {reference_ev_sales:.2f}×")
        base_ev_sales = st.number_input(
            "Base EV/Sales multiple", min_value=0.0, value=float(reference_ev_sales), step=0.25,
            key=case_key("base_ev_sales"),
        )
        bull_ev_sales = st.number_input(
            "Bull EV/Sales multiple", min_value=0.0, value=float(reference_ev_sales * 1.5), step=0.25,
            key=case_key("bull_ev_sales"),
        )
        bear_recovery = st.number_input(
            "Bear recovery multiple", min_value=0.0, value=0.0, step=0.1,
            key=case_key("bear_recovery"),
        )
        st.caption("The versioned Damodaran multiple is the default; both scenario multiples remain editable.")
    with r3:
        dilution_pct = st.slider(
            "Dilution per future round (%)", 0, 90, 10, key=case_key("dilution_pct"),
        )
        future_rounds = st.number_input(
            "Expected future rounds", min_value=0, max_value=10, value=2,
            step=1, key=case_key("future_rounds"),
        )
        base_split_pct = st.slider(
            "Base share of successful outcomes (%)", 0, 100, 50,
            key=case_key("base_split_pct"),
        )
        fractional_kelly_pct = st.slider(
            "Fractional Kelly used (%)", 0, 100, 25,
            key=case_key("fractional_kelly_pct"),
        )
        portfolio_cap_pct = st.slider(
            "Maximum budget allocation per startup (%)", 0, 25, 5,
            key=case_key("portfolio_cap_pct"),
        )

    funding_heading, funding_help = st.columns([5, 1])
    with funding_heading:
        st.markdown("### Funding allocation")
    with funding_help:
        with st.popover("ⓘ Checks / rules", width="stretch"):
            st.markdown("**Produces:** use-of-funds warnings and diligence notes.")
            st.latex(r"\sum allocations=100\%")
            st.markdown(
                "Warnings are shown when debt repayment is at least **25%** or founder "
                "compensation is at least **10%** of the raise."
            )
            st.caption("Funding allocation does not change the ML probability, ROI or recommended amount.")
    st.caption("Enter the percentage of the raise assigned to each category; the total must equal 100%.")
    allocation_names = [
        "Product", "Hiring", "Marketing", "Operations", "Debt repayment",
        "Founder compensation", "Other",
    ]
    allocation_columns = st.columns(4)
    allocations = {}
    for index, allocation_name in enumerate(allocation_names):
        with allocation_columns[index % len(allocation_columns)]:
            allocations[allocation_name] = st.number_input(
                f"{allocation_name} (%)", min_value=0.0, max_value=100.0, value=0.0,
                step=1.0, key=case_key(f"allocation_{allocation_name.lower().replace(' ', '_')}"),
            )
    allocation_total = sum(allocations.values())
    st.metric("Allocation total", f"{allocation_total:.1f}%", f"{allocation_total - 100:+.1f}% vs required")

values = {
    "company_age_months": company_age_months,
    "employees": numeric_or_nan(employees),
    "revenue_recent_usd": numeric_or_nan(revenue_recent),
    "revenue_prior_usd": numeric_or_nan(revenue_prior),
    "net_income_recent_usd": numeric_or_nan(net_income_recent),
    "net_income_prior_usd": numeric_or_nan(net_income_prior),
    "cash_recent_usd": numeric_or_nan(cash_recent),
    "total_debt_recent_usd": (np.nan if short_debt is None or long_debt is None else short_debt + long_debt),
    "total_assets_recent_usd": numeric_or_nan(assets_recent),
    "target_amount_usd": numeric_or_nan(target),
    "max_amount_usd": numeric_or_nan(maximum),
    "campaign_length_days": numeric_or_nan(campaign_days),
    "prior_regcf_offerings": numeric_or_nan(prior_regcf),
    "prior_formd_raises": numeric_or_nan(prior_formd),
    "oversubscription_accepted": np.nan if oversubscription is None else int(oversubscription == "Yes"),
    "security_type": security_type or "",
    "nasdaq_return_3m": numeric_or_nan(nasdaq_3m),
    "nasdaq_return_12m": numeric_or_nan(nasdaq_12m),
    "vix_close": numeric_or_nan(vix),
    "treasury_10y_yield_pct": numeric_or_nan(treasury),
    "fed_funds_rate_pct": numeric_or_nan(fed_funds),
}

field_labels = {
    "company_age_months": "Company age (months)",
    "employees": "Employees",
    "revenue_recent_usd": "Recent revenue",
    "revenue_prior_usd": "Prior revenue",
    "net_income_recent_usd": "Recent net income",
    "net_income_prior_usd": "Prior net income",
    "cash_recent_usd": "Cash",
    "total_debt_recent_usd": "Total debt",
    "total_assets_recent_usd": "Total assets",
    "target_amount_usd": "Target raise",
    "max_amount_usd": "Maximum raise",
    "campaign_length_days": "Campaign length",
    "prior_regcf_offerings": "Previous crowdfunding offerings",
    "prior_formd_raises": "Previous private raises",
    "oversubscription_accepted": "Oversubscription",
    "security_type": "Security type",
}

with extracted_tab:
    st.divider()
    st.subheader("Extracted details and source evidence")
    if not submitted_materials:
        st.info("Submit a deck or notes from the Input tab to begin extraction review.")
    else:
        st.write(
            f"**Company:** {submitted_materials.get('company_name') or 'NIL'}  ·  "
            f"**Deck(s):** {submitted_materials.get('deck_name') or 'NIL'}"
        )
        st.caption(
            "Deck text, analyst notes and the pitch transcript are scanned together for supported "
            "startup/deal fields and are included in evidence retrieval. Only recognised, explicitly "
            "stated facts become structured values."
        )
        st.markdown("#### Extracted summary")
        for warning in submitted_materials.get("warnings", []):
            st.error(warning)
        for conflict in submitted_materials.get("conflicts", []):
            st.warning(
                f"Conflicting {conflict['field']} values: kept "
                f"{conflict['kept']['value']} from {conflict['kept']['source']}; also found "
                f"{conflict['alternative']['value']} in {conflict['alternative']['source']}."
            )
        if not submitted_materials.get("extracted"):
            st.error(
                "No structured fields were extracted. Review the OCR text, resolve any vision-API "
                "warning above, or enter known values manually."
            )

    extracted = submitted_materials.get("extracted", {})
    extraction_field = {
        "company_age_months": "founded",
        "employees": "employees",
        "revenue_recent_usd": "revenue_recent_usd",
        "revenue_prior_usd": "revenue_prior_usd",
        "net_income_recent_usd": "net_income_recent_usd",
        "cash_recent_usd": "cash_recent_usd",
        "total_debt_recent_usd": "short_debt" if "short_debt" in extracted else "long_debt",
        "total_assets_recent_usd": "total_assets_recent_usd",
        "target_amount_usd": "target_amount_usd",
        "max_amount_usd": "max_amount_usd",
        "campaign_length_days": "campaign_length_days",
        "security_type": "security_type",
    }
    review_rows = []
    for key, label in field_labels.items():
        value = values[key]
        missing = value == "" if isinstance(value, str) else pd.isna(value)
        extracted_result = extracted.get(extraction_field.get(key, ""))
        review_rows.append({
            "Detail": label,
            "Value": "NIL" if missing else str(value),
            "Source": extracted_result["source"] if extracted_result else ("NIL" if missing else "Questionnaire"),
            "Evidence": extracted_result["evidence"] if extracted_result else "",
            "Status": "Needs review" if extracted_result else ("Missing" if missing else "Provided"),
        })
    st.dataframe(
        pd.DataFrame(review_rows),
        hide_index=True,
        width="stretch",
        column_config={"Evidence": st.column_config.TextColumn("Evidence", width="large")},
    )
    st.caption("Edit values in Startup and deal details above; this summary preserves their source evidence.")
    if submitted_materials:
        with st.expander("View submitted source text"):
            preview_deck, preview_notes, preview_transcript = st.columns(3)
            with preview_deck:
                st.markdown("**Readable deck text**")
                st.text_area(
                    "Readable deck text preview",
                    value=(submitted_materials.get("deck_text") or "No readable deck text found")[:20_000],
                    height=240, disabled=True, label_visibility="collapsed",
                    key=case_key("evidence_deck_preview"),
                )
            with preview_notes:
                st.markdown("**Analyst / meeting notes**")
                st.text_area(
                    "Analyst notes preview",
                    value=submitted_materials.get("notes") or "Not submitted",
                    height=240, disabled=True, label_visibility="collapsed",
                    key=case_key("evidence_notes_preview"),
                )
            with preview_transcript:
                st.markdown("**Pitch transcript**")
                st.text_area(
                    "Pitch transcript preview",
                    value=submitted_materials.get("transcript") or "Not submitted",
                    height=240, disabled=True, label_visibility="collapsed",
                    key=case_key("evidence_transcript_preview"),
                )

missing_fields = [
    label for key, label in field_labels.items()
    if (values[key] == "" if isinstance(values[key], str) else pd.isna(values[key]))
]
filled_fields = len(field_labels) - len(missing_fields)
completion = filled_fields / len(field_labels)

with results_tab:
    st.divider()
    results_heading, results_help = st.columns([5, 1])
    with results_heading:
        st.subheader(f"Generated results{f' · {company_name}' if company_name else ''}")
    with results_help:
        with st.popover("ⓘ How results are derived", width="stretch"):
            st.markdown(
                """
                **1. Follow-on probability**  
                Inputs are transformed, passed through the trained logistic-regression model,
                then corrected with isotonic calibration.

                **2. Prediction range**  
                Twenty bootstrap models make separate estimates; the displayed bounds are the
                10th and 90th percentiles.

                **3. ROI scenarios**  
                Revenue is compounded, multiplied by the selected industry EV/Sales multiple,
                and combined with entry ownership and dilution.

                **4. Investment sizing**  
                Kelly maximises probability-weighted log wealth. The result is reduced by
                fractional Kelly and completeness, then limited by the portfolio and round caps.

                **5. Evidence memo**  
                BM25 or hybrid RAG retrieves deck passages. Memo claims retain page/slide citations.
                """
            )
            st.caption("These are decision-support calculations, not financial advice or automatic approval.")
    required_remaining = len(field_labels) - filled_fields
    minimum_status = "All required fields completed" if required_remaining == 0 else f"{required_remaining} required field(s) remaining"
    st.write(
        f"**Required-input status:** {filled_fields} of {len(field_labels)} model fields completed "
        f"· **{minimum_status}**"
    )
    with st.expander("What every result means", expanded=True):
        st.markdown(
            """
            | Result | Plain-language meaning |
            |---|---|
            | **Follow-on probability** | Estimated chance that the startup records another qualifying fundraising round within 24 months. It is not the chance of survival, profitability or investor return. |
            | **Prediction range** | The middle 80% range produced by 20 bootstrap models. A wider interval means the estimate changes more across retrained samples. |
            | **Screening signal** | Simple comparison between the probability and the model's 18.2% validation benchmark. It is not an invest/pass decision. |
            | **Prediction-range width** | Difference between the upper and lower prediction bounds. Smaller means the model estimate is more stable. |
            | **Input completeness** | Percentage of the 16 startup and deal fields that have a value. It measures quantity, not truth or quality. |
            | **Unverified / conflicting** | Unverified values were entered without supporting deck evidence; conflicting values disagree across submitted sources. |
            | **Evidence coverage** | Percentage of memo topics supported by a retrieved page or slide citation. It does not prove that the underlying claim is true. |
            | **Main model influences** | Five processed features with the largest effect on this model score. Direction shows whether each raised or lowered the raw estimate. |
            | **Revenue growth scenarios** | User-defined bear, base and bull revenue projections. They are assumptions, not ML forecasts. |
            | **Scenario probability** | Weight assigned to each bear/base/bull outcome using the calibrated follow-on probability and the chosen base/bull split. |
            | **Exit value** | Scenario revenue at the investment horizon multiplied by the selected industry EV/Sales multiple. |
            | **Return per $1** | Estimated investor proceeds for every $1 invested after assumed dilution. For example, 2.0× means $2 returned per $1. |
            | **Expected multiple** | Probability-weighted average of the three scenario return multiples. Above 1.0× means expected proceeds exceed invested capital under the assumptions. |
            | **Full Kelly** | Mathematically optimal budget percentage under the scenario probabilities and returns. It is intentionally reduced because full Kelly can be aggressive. |
            | **Recommended budget share** | Full Kelly reduced by fractional Kelly and input completeness, then limited by the portfolio cap. |
            | **Recommended amount** | Investor budget multiplied by the recommended share, additionally limited by remaining space in the funding round. |
            | **Decision** | **Review investment** means the assumptions produce an expected multiple above 1× and a positive capped amount; **Pass** produces $0. It is decision support, not approval. |
            | **Limiting factor** | Rule that most constrained the final amount: expected return, fractional Kelly/completeness, portfolio cap or remaining round capacity. |
            | **Funding-allocation checks** | Deterministic warnings about whether use-of-funds totals 100% or has unusually large debt/founder allocations. |
            | **Cited evidence memo** | Deck findings retrieved by RAG with their supporting page/slide. Missing support is reported as insufficient evidence. |
            | **Audit record** | Optional local snapshot of inputs, assumptions, versions, results and citations used for this case. |
            """
        )
    model = load_model()
    if model is None:
        st.error("Saved model not found at model_output/model_bundle.joblib.")
    elif (pd.notna(values["max_amount_usd"])
          and pd.notna(values["target_amount_usd"])
          and values["max_amount_usd"] < values["target_amount_usd"]):
        st.error("Maximum raise must be at least as large as the target raise.")
    elif filled_fields < len(field_labels):
        st.info(
            "Complete all starred startup and deal fields before generating results."
        )
        st.caption("Currently NIL: " + ", ".join(missing_fields))
    else:
        feature_row = build_feature_row(values)
        prediction = model.predict(feature_row).iloc[0]
        reasons = model.explain(feature_row, top_k=5)[0]
        probability = float(prediction["p"])
        low = float(prediction.get("p_low", probability))
        high = float(prediction.get("p_high", probability))
        benchmark = float(model.metadata.get("validation_base_rate", 0.182))

        if probability >= benchmark * 1.5:
            screen, screen_colour = "Stronger follow-on signal", "green"
        elif probability >= benchmark:
            screen, screen_colour = "Around or above benchmark", "orange"
        else:
            screen, screen_colour = "Below benchmark", "red"

        probability_heading, probability_help = st.columns([5, 1])
        with probability_heading:
            st.markdown("#### Fundraising prediction")
        with probability_help:
            with st.popover("ⓘ Method", width="stretch"):
                st.markdown("**Method:** calibrated logistic regression using startup, deal and market features.")
                st.latex(r"p_{raw}=\frac{1}{1+e^{-(\beta_0+\sum_i \beta_i x_i)}}")
                st.markdown(
                    "The raw probability is mapped through the validation-fitted **isotonic calibrator**. "
                    "The benchmark is the validation-set positive rate, not a pass threshold."
                )
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Follow-on probability", f"{probability:.1%}", f"benchmark {benchmark:.1%}",
            help=(
                "Estimated probability of another recorded Form C or qualifying Form D raise "
                "within 24 months. Derived by calibrated logistic regression."
            ),
        )
        m2.metric(
            "Prediction range", f"{low:.1%} – {high:.1%}",
            help="10th–90th percentile across 20 grouped bootstrap model retrains.",
        )
        m3.metric(
            "Screening signal", screen,
            help=(
                "Below benchmark when p < benchmark; around/above when benchmark ≤ p < 1.5× benchmark; "
                "stronger when p ≥ 1.5× benchmark. This is not an investment decision."
            ),
        )
        m3.markdown(f":{screen_colour}[Compared with the {benchmark:.1%} validation benchmark]")
        st.caption(
            "This measures the chance of another recorded Form C or qualifying Form D raise "
            "within 24 months. It does not measure investment return or company survival."
        )

        extracted_values = submitted_materials.get("extracted", {})
        verified_fields = sum(
            1 for key in field_labels
            if extraction_field.get(key) in extracted_values and not (
                values[key] == "" if isinstance(values[key], str) else pd.isna(values[key])
            )
        )
        unverified_fields = max(filled_fields - verified_fields, 0)
        conflicts = len(submitted_materials.get("conflicts", []))
        completeness_adjustment = 0.5 + 0.5 * completion

        evidence_documents = submitted_materials.get("evidence_documents", [])
        evidence_chunks = chunk_pages(evidence_documents) if evidence_documents else []
        retriever = HybridRetriever(evidence_chunks) if evidence_chunks else None
        local_memo_rows = cited_evidence_memo(retriever) if retriever else []
        memo_rows = st.session_state.get(case_key("ai_evidence_memo"), local_memo_rows)
        cited_claims = sum(row["Citation"] != "NIL" for row in memo_rows)
        evidence_coverage = cited_claims / len(memo_rows) if memo_rows else 0.0

        confidence_heading, confidence_help = st.columns([5, 1])
        with confidence_heading:
            st.markdown("#### Confidence profile")
        with confidence_help:
            with st.popover("ⓘ Definitions", width="stretch"):
                st.markdown(
                    """
                    - **Range width:** upper bootstrap bound minus lower bound.
                    - **Completeness:** completed model fields divided by 16.
                    - **Unverified:** completed values without deck/notes evidence.
                    - **Conflicting:** fields with different values across submitted sources.
                    - **Evidence coverage:** cited memo topics divided by all memo topics.
                    """
                )
        confidence_columns = st.columns(4)
        confidence_columns[0].metric(
            "Prediction-range width", f"{high - low:.1%}",
            help="Upper bootstrap probability minus lower bootstrap probability. Smaller is more stable.",
        )
        confidence_columns[1].metric(
            "Input completeness", f"{completion:.0%}",
            help=f"{filled_fields} completed model fields ÷ {len(field_labels)} total model fields.",
        )
        confidence_columns[2].metric(
            "Unverified / conflicting", f"{unverified_fields} / {conflicts}",
            help="First number: manually provided without extracted evidence. Second: contradictory source values.",
        )
        confidence_columns[3].metric(
            "Evidence coverage", f"{evidence_coverage:.0%}",
            help="Share of evidence-memo topics with a retrieved page/slide citation.",
        )
        if retriever:
            st.caption(f"Evidence retrieval mode: {retriever.mode}")

        if missing_fields:
            st.info(
                f"{len(missing_fields)} field(s) are NIL: " + ", ".join(missing_fields)
                + ". The model used its trained missing-value handling for these fields."
            )

        left, right = st.columns([1, 1])
        with left:
            influence_heading, influence_help = st.columns([4, 1])
            with influence_heading:
                st.markdown("#### Main model influences")
            with influence_help:
                with st.popover("ⓘ", width="stretch"):
                    st.markdown("For logistic regression, each displayed strength is:")
                    st.latex(r"\text{influence}_i=|\beta_i x_i|")
                    st.caption("Direction describes whether that contribution raises or lowers raw log-odds.")
            reason_rows = []
            for feature, contribution in reasons:
                reason_rows.append(
                    {
                        "Factor": explanation_label(feature),
                        "Direction": "Raises estimate" if contribution > 0 else "Lowers estimate",
                        "Strength": abs(contribution),
                    }
                )
            st.dataframe(pd.DataFrame(reason_rows), hide_index=True, width="stretch")
        with right:
            revenue_heading, revenue_help = st.columns([4, 1])
            with revenue_heading:
                st.markdown("#### Revenue growth scenarios")
            with revenue_help:
                with st.popover("ⓘ", width="stretch"):
                    st.latex(r"R_t=R_0(1+g)^t")
                    st.caption("Growth rates are user assumptions, not ML predictions.")
            growth_values = (bear_growth, base_growth, bull_growth)
            if revenue_recent is None or any(value is None for value in growth_values):
                st.info("Revenue scenarios require recent revenue and all three growth assumptions.")
            else:
                scenarios = scenario_table(
                    revenue_recent,
                    {"Bear": bear_growth / 100, "Base": base_growth / 100, "Bull": bull_growth / 100},
                )
                display = scenarios.copy()
                display["Annual growth"] = display["Annual growth"].map(lambda x: f"{x:.0%}")
                for column in ["Year 1 revenue", "Year 3 revenue", "Year 5 revenue"]:
                    display[column] = display[column].map(lambda x: f"${x:,.0f}")
                st.dataframe(display, hide_index=True, width="stretch")

        roi_heading, roi_help = st.columns([5, 1])
        with roi_heading:
            st.markdown("#### ROI scenarios and investment sizing")
        with roi_help:
            with st.popover("ⓘ Formulas", width="stretch"):
                st.markdown("**Entry and diluted ownership**")
                st.latex(r"o_{entry}=I/V,\qquad o_{exit}=o_{entry}(1-d)^n")
                st.markdown("**Exit value and return per dollar**")
                st.latex(r"V_{exit}=R_T\times EV/Sales,\qquad M=P/I")
                st.markdown("**Expected multiple**")
                st.latex(r"E[M]=\sum_s \pi_s M_s")
                st.markdown("**Kelly fraction and final recommendation**")
                st.latex(r"f^*=\arg\max_f\sum_s\pi_s\log(1+f(M_s-1))")
                st.latex(r"f_{rec}=\min(k\,c\,f^*,\ cap)")
                st.caption("The dollar amount is also limited by remaining round capacity.")
        scenarios = []
        sizing = None
        roi_missing = []
        if revenue_recent is None:
            roi_missing.append("recent revenue")
        if any(value is None for value in (bear_growth, base_growth, bull_growth)):
            roi_missing.append("bear/base/bull growth assumptions")
        if valuation_or_cap is None:
            roi_missing.append("valuation or cap")
        if investor_budget is None:
            roi_missing.append("investor budget")
        if maximum is None:
            roi_missing.append("maximum raise")

        if roi_missing:
            st.info("Complete these inputs to calculate ROI and Kelly sizing: " + ", ".join(roi_missing) + ".")
        else:
            try:
                scenarios = build_scenarios(
                    followon_probability=probability,
                    current_revenue=float(revenue_recent),
                    valuation_or_cap=float(valuation_or_cap),
                    growth={"base": base_growth / 100, "bull": bull_growth / 100},
                    ev_sales={"base": base_ev_sales, "bull": bull_ev_sales},
                    dilution_per_round=dilution_pct / 100,
                    future_rounds=int(future_rounds),
                    base_split=base_split_pct / 100,
                    bear_recovery_multiple=bear_recovery,
                    horizon_years=int(investment_horizon),
                )
                remaining_round = max(float(maximum) - float(amount_already_raised), 0.0)
                sizing = size_investment(
                    scenarios,
                    investor_budget=float(investor_budget),
                    round_remaining=remaining_round,
                    completeness=completeness_adjustment,
                    fractional_kelly=fractional_kelly_pct / 100,
                    portfolio_cap=portfolio_cap_pct / 100,
                )
                roi_rows = [{
                    "Scenario": item.name,
                    "Probability": f"{item.probability:.1%}",
                    f"Year {investment_horizon} revenue": f"${item.year5_revenue:,.0f}",
                    "Exit value": f"${item.exit_value:,.0f}",
                    "Return per $1": f"{item.proceeds_per_dollar:.2f}×",
                } for item in scenarios]
                st.dataframe(pd.DataFrame(roi_rows), hide_index=True, width="stretch")
                sizing_columns = st.columns(4)
                sizing_columns[0].metric(
                    "Expected multiple", f"{sizing.expected_multiple:.2f}×",
                    help="Probability-weighted sum of the bear, base and bull return multiples.",
                )
                sizing_columns[1].metric(
                    "Full Kelly", f"{sizing.full_kelly_fraction:.1%}",
                    help="Budget fraction that maximises expected log wealth across the three scenarios.",
                )
                sizing_columns[2].metric(
                    "Recommended budget share", f"{sizing.adjusted_fraction:.1%}",
                    help="Full Kelly × fractional-Kelly setting × completeness, limited by portfolio cap.",
                )
                sizing_columns[3].metric(
                    "Recommended amount", f"${sizing.recommended_amount:,.0f}",
                    help="Investor budget × recommended share, limited by remaining round capacity; $0 for Pass.",
                )
                st.write(f"**Decision:** {sizing.decision}  ·  **Limiting factor:** {sizing.limiting_factor}")
                st.caption(
                    f"Sizing applies {fractional_kelly_pct:.0f}% of full Kelly, a "
                    f"{completeness_adjustment:.0%} completeness adjustment, a "
                    f"{portfolio_cap_pct:.0f}% portfolio cap, and ${remaining_round:,.0f} remaining round capacity."
                )
            except ValueError as exc:
                st.error(f"ROI assumptions are inconsistent: {exc}")

        st.markdown("#### Funding-allocation checks")
        if allocation_total == 0:
            st.info("Enter funding-allocation percentages to run the use-of-funds checks.")
        else:
            allocation_warnings = funding_allocation_checks(allocations)
            if allocation_warnings:
                for warning in allocation_warnings:
                    st.warning(warning)
            else:
                st.success("Allocations total 100% and no threshold warning was triggered.")

        st.markdown("#### Cited evidence memo")
        if memo_rows:
            if configured_vision_api_key() and retriever:
                if st.button(
                    "Generate AI memo from retrieved evidence",
                    key=case_key("generate_ai_memo"),
                    help="Sends retrieved deck passages to the configured OpenAI model and may incur API charges.",
                ):
                    try:
                        with st.spinner("Writing a schema-constrained cited memo…"):
                            ai_memo = llm_cited_evidence_memo(
                                retriever,
                                api_key=configured_vision_api_key(),
                                model=os.environ.get("VENTURELENS_MEMO_MODEL", "gpt-6.2-astra"),
                            )
                        st.session_state[case_key("ai_evidence_memo")] = ai_memo
                        st.rerun()
                    except Exception as exc:
                        st.error(f"AI memo generation failed; the local evidence memo remains available: {exc}")
            st.dataframe(pd.DataFrame(memo_rows), hide_index=True, width="stretch")
            st.caption(
                "This local extractive memo only uses retrieved deck passages. "
                "Missing evidence is reported as insufficient rather than inferred."
            )
        else:
            st.info("Upload a readable deck to generate the evidence memo.")

        st.markdown("#### Audit record")
        st.caption(
            "Saving is explicit. The local audit record contains inputs, assumptions, outputs, "
            "versions and citations—not uploaded deck bytes or full extracted text."
        )
        if st.button("Save audited case locally", key=case_key("save_audit_case")):
            audit_record = {
                "company_name": company_name,
                "deck_names": submitted_materials.get("deck_names", []),
                "questionnaire_values": values,
                "followon_probability": probability,
                "prediction_range": [low, high],
                "input_completeness": completion,
                "unverified_fields": unverified_fields,
                "conflicts": submitted_materials.get("conflicts", []),
                "industry": industry,
                "roi_assumptions": {
                    "valuation_or_cap": valuation_or_cap,
                    "investment_horizon": investment_horizon,
                    "base_ev_sales": base_ev_sales,
                    "bull_ev_sales": bull_ev_sales,
                    "dilution_pct": dilution_pct,
                    "future_rounds": future_rounds,
                    "base_split_pct": base_split_pct,
                    "bear_recovery": bear_recovery,
                    "fractional_kelly_pct": fractional_kelly_pct,
                    "portfolio_cap_pct": portfolio_cap_pct,
                },
                "scenario_results": [item.__dict__ for item in scenarios],
                "sizing_result": sizing.__dict__ if sizing else None,
                "funding_allocations": allocations,
                "evidence_memo": memo_rows,
                "retrieval_mode": retriever.mode if retriever else "none",
            }
            saved_case_id = save_case(
                ROOT / "data" / "venturelens_cases.sqlite",
                audit_record,
                model_version=str(model.metadata.get("model_version", "model_bundle.joblib")),
                data_version="run_manifest_v1.json",
            )
            st.success(f"Audit case saved locally with ID {saved_case_id}")

        with st.expander("Evidence supplied for this case"):
            st.write(f"Deck: {submitted_materials.get('deck_name') or 'Not submitted'}")
            st.write(f"Analyst notes: {'Submitted' if submitted_materials.get('notes') else 'Not submitted'}")
            st.write(f"Pitch transcript: {'Submitted' if submitted_materials.get('transcript') else 'Not submitted'}")
            if deck_text:
                st.download_button(
                    "Download extracted deck text",
                    deck_text,
                    file_name="deck_text.txt",
                    mime="text/plain",
                )

        st.warning(
            "Suitability cannot be decided from follow-on probability alone. Valuation, dilution, "
            "exit outcomes, portfolio limits and evidence quality must be evaluated before any "
            "investment recommendation is produced."
        )

