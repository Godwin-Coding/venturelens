#!/usr/bin/env python3
"""
VentureLens - training dataset builder
======================================

Builds one row per Regulation Crowdfunding (Reg CF) offering, joining:

  1. SEC Crowdfunding Offerings Data Sets (Form C)       -> company maturity, funding ask, deal terms
  2. SEC Form D Data Sets                                 -> follow-on private raises (label)
  3. SEC Crowdfunding data again (later Form C filings)   -> follow-on crowdfunding raises (label)
  4. FRED (St. Louis Fed)                                 -> market context at each filing date

All joins use the SEC Central Index Key (CIK), the permanent identifier the SEC
assigns to every filer, so values from different sources always land on the
same company row. Market data is joined "as of" the filing date (the most
recent observation on or before that date), so no future information leaks
into a row.

Outputs (in --out-dir, default ./output):
  venturelens_dataset.csv     final dataset, one row per offering
  data_dictionary.csv / .md   meaning, unit and source of every column
  data_quality_report.md      row counts, missingness, label rates, check results
  run_manifest.json           source URLs, file hashes and row counts for reproducibility

Usage
-----
  pip install pandas numpy requests
  export SEC_USER_AGENT="Your Name your.email@example.com"   # required by SEC fair-access rules
  python build_dataset.py

Re-running is cheap: downloaded files are cached in --cache-dir and only
missing or corrupt files are fetched again.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import random
import re
import sys
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import numpy as np
import pandas as pd
import requests

LOG = logging.getLogger("venturelens")

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
CF_INDEX_URL = "https://www.sec.gov/dera/data/crowdfunding-offerings-data-sets"
FORMD_INDEX_URL = "https://www.sec.gov/dera/data/form-d"
# Fallback URL patterns, used only if an index page cannot be parsed.
CF_ZIP_PATTERN = "https://www.sec.gov/files/dera/data/crowdfunding-offerings-data-sets/{y}q{q}_cf.zip"
FORMD_ZIP_PATTERNS = [
    "https://www.sec.gov/files/datastandardsinnovation/data/form-d-data-sets/{y}q{q}_d.zip",
    "https://www.sec.gov/files/structureddata/data/form-d-data-sets/{y}q{q}_d.zip",
    "https://www.sec.gov/files/structureddata/data/form-d-data-sets/{y}q{q}_d_0.zip",
]
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
FRED_API_URL = ("https://api.stlouisfed.org/fred/series/observations"
                "?series_id={series}&api_key={key}&file_type=json")

FIRST_QUARTER = (2016, 2)          # Reg CF started 16 May 2016
FORMD_FIRST_QUARTER = (2014, 1)    # earlier Form D filings feed the prior_formd_raises history feature
LABEL_HORIZON_MONTHS = 24
TRAIN_LAST_YEAR = 2021
VALID_YEAR = 2022
TEST_FIRST_DATE = pd.Timestamp("2023-01-01")

# FRED series: (series id, output column, max allowed staleness in days)
FRED_SERIES = [
    ("NASDAQCOM", "nasdaq_close", 10),
    ("VIXCLS", "vix_close", 10),
    ("DGS10", "treasury_10y_yield_pct", 10),
    ("FEDFUNDS", "fed_funds_rate_pct", 45),   # monthly series
]

# Per-host minimum seconds between requests. SEC allows at most 10 requests/second;
# we stay well below it.
HOST_MIN_INTERVAL = {"www.sec.gov": 0.25, "sec.gov": 0.25, "data.sec.gov": 0.25,
                     "fred.stlouisfed.org": 0.5, "api.stlouisfed.org": 0.5}
DEFAULT_MIN_INTERVAL = 0.5

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


# --------------------------------------------------------------------------------------
# HTTP client: polite, rate limited, retrying, verifying downloads
# --------------------------------------------------------------------------------------
class DownloadError(RuntimeError):
    pass


class PoliteClient:
    """requests wrapper that rate-limits per host, retries transient failures with
    exponential backoff (honouring Retry-After), and verifies downloaded files."""

    def __init__(self, user_agent: str, max_attempts: int = 7, timeout: int = 120):
        self.session = requests.Session()
        self.session.headers.update({"Accept-Encoding": "gzip, deflate"})
        self.user_agent = user_agent
        self.max_attempts = max_attempts
        self.timeout = timeout
        self._last_request: dict[str, float] = {}

    def headers_for(self, url: str) -> dict[str, str]:
        """The SEC requires a User-Agent with a name and email. Other sites get requests'
        default User-Agent: FRED drops connections that send a custom or browser-like one."""
        host = urlparse(url).hostname or ""
        return {"User-Agent": self.user_agent} if host == "sec.gov" or host.endswith(".sec.gov") else {}

    def _wait_turn(self, url: str) -> None:
        host = urlparse(url).hostname or ""
        interval = HOST_MIN_INTERVAL.get(host, DEFAULT_MIN_INTERVAL)
        elapsed = time.monotonic() - self._last_request.get(host, 0.0)
        if elapsed < interval:
            time.sleep(interval - elapsed)
        self._last_request[host] = time.monotonic()

    @staticmethod
    def _retry_after_seconds(resp: requests.Response | None, attempt: int) -> float:
        if resp is not None:
            ra = resp.headers.get("Retry-After")
            if ra:
                try:
                    return min(float(ra), 600.0)
                except ValueError:
                    pass
        # exponential backoff with jitter: 2, 4, 8, 16, 32, 64 (+ up to 1s)
        return min(2 ** attempt, 120) + random.random()

    def get(self, url: str, stream: bool = False) -> requests.Response:
        last_err = None
        for attempt in range(1, self.max_attempts + 1):
            self._wait_turn(url)
            resp = None
            try:
                resp = self.session.get(url, timeout=self.timeout, stream=stream, headers=self.headers_for(url))
                if resp.status_code == 200:
                    return resp
                if resp.status_code == 404:
                    raise DownloadError(f"404 Not Found: {url}")
                if resp.status_code == 403 and "sec.gov" in (urlparse(url).hostname or ""):
                    # SEC answers 403 for an undeclared User-Agent or when the request
                    # rate was exceeded (temporary block, ~10 min). Back off hard.
                    last_err = f"403 Forbidden from SEC (attempt {attempt})"
                    if attempt >= 3:
                        raise DownloadError(
                            f"SEC refused {url} with 403 three times. Check that "
                            "SEC_USER_AGENT holds your name and a real email address, then "
                            "wait 10 minutes before re-running (downloads are cached).")
                    wait = 60 * attempt
                elif resp.status_code in RETRYABLE_STATUS:
                    last_err = f"HTTP {resp.status_code}"
                    wait = self._retry_after_seconds(resp, attempt)
                else:
                    raise DownloadError(f"HTTP {resp.status_code} for {url}")
            except (requests.ConnectionError, requests.Timeout,
                    requests.exceptions.ChunkedEncodingError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                wait = self._retry_after_seconds(None, attempt)
            if resp is not None:
                resp.close()
            if attempt < self.max_attempts:
                LOG.warning("  %s -> %s; retrying in %.0fs", url, last_err, wait)
                time.sleep(wait)
        raise DownloadError(f"Giving up on {url} after {self.max_attempts} attempts ({last_err})")

    def get_text(self, url: str) -> str:
        return self.get(url).text

    def download(self, url: str, dest: Path, kind: str = "zip") -> Path:
        """Download to dest unless a valid copy is cached. Writes atomically and
        verifies the file (zip integrity or non-HTML CSV), re-downloading on failure."""
        if dest.exists() and _is_valid(dest, kind):
            LOG.info("  cached  %s", dest.name)
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(1, 4):
            resp = self.get(url, stream=True)
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
            resp.close()
            if _is_valid(tmp, kind):
                tmp.replace(dest)
                LOG.info("  fetched %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
                return dest
            LOG.warning("  %s failed validation (attempt %d) - likely a throttling page; retrying",
                        dest.name, attempt)
            tmp.unlink(missing_ok=True)
            time.sleep(30 * attempt)
        raise DownloadError(f"{url} did not return a valid {kind} file after 3 tries")


def _is_valid(path: Path, kind: str) -> bool:
    try:
        if path.stat().st_size == 0:
            return False
        if kind == "zip":
            if not zipfile.is_zipfile(path):
                return False
            with zipfile.ZipFile(path) as zf:
                return zf.testzip() is None
        head = path.read_bytes()[:512].lower()
        return b"<html" not in head and b"<!doctype" not in head
    except (OSError, zipfile.BadZipFile):
        return False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Discovering quarterly files
# --------------------------------------------------------------------------------------
QUARTER_RE = re.compile(r"(\d{4})q([1-4])", re.I)


def _quarter_range(first: tuple[int, int], last: tuple[int, int]) -> list[tuple[int, int]]:
    out, (y, q) = [], first
    while (y, q) <= last:
        out.append((y, q))
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)
    return out


def discover_zip_links(client: PoliteClient, index_url: str, suffix_re: str) -> dict[tuple[int, int], str]:
    """Parse an SEC data-set landing page for quarterly zip links -> {(year, q): url}."""
    html = client.get_text(index_url)
    links = re.findall(r'href=["\']([^"\']+?\.zip)["\']', html, flags=re.I)
    found: dict[tuple[int, int], str] = {}
    for href in links:
        name = href.rsplit("/", 1)[-1]
        if not re.fullmatch(r"\d{4}q[1-4]" + suffix_re + r"\.zip", name, flags=re.I):
            continue
        m = QUARTER_RE.match(name)
        key = (int(m.group(1)), int(m.group(2)))
        found.setdefault(key, urljoin(index_url, href))
    return found


def collect_quarter_files(client: PoliteClient, label: str, index_url: str, suffix_re: str,
                          patterns: list[str], cache_dir: Path, first: tuple[int, int],
                          offline: bool) -> list[tuple[tuple[int, int], Path, str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    if offline:
        files = []
        for p in sorted(cache_dir.glob("*.zip")):
            m = QUARTER_RE.match(p.name)
            if m and (int(m.group(1)), int(m.group(2))) >= first and _is_valid(p, "zip"):
                files.append(((int(m.group(1)), int(m.group(2))), p, "cache"))
        if not files:
            raise DownloadError(f"--offline given but no cached {label} zips in {cache_dir}")
        return files

    LOG.info("Discovering %s files from %s", label, index_url)
    try:
        links = discover_zip_links(client, index_url, suffix_re)
    except DownloadError as exc:
        LOG.warning("  could not read index page (%s); falling back to URL patterns", exc)
        links = {}
    links = {k: v for k, v in links.items() if k >= first}
    if links:
        LOG.info("  index lists %d quarters (%dq%d to %dq%d)", len(links),
                 *min(links), *max(links))
        quarters = sorted(links)
        # also try any quarter missing between first and the latest listed one
        for yq in _quarter_range(first, max(links)):
            if yq not in links:
                LOG.warning("  quarter %dq%d not on index page; will try URL patterns", *yq)
                quarters.append(yq)
        quarters = sorted(set(quarters))
    else:
        today = datetime.now(timezone.utc)
        quarters = _quarter_range(first, (today.year, (today.month - 1) // 3 + 1))

    files = []
    for yq in quarters:
        candidates = [links[yq]] if yq in links else [p.format(y=yq[0], q=yq[1]) for p in patterns]
        dest = cache_dir / f"{yq[0]}q{yq[1]}_{label}.zip"
        for url in candidates:
            try:
                client.download(url, dest, "zip")
                files.append((yq, dest, url))
                break
            except DownloadError as exc:
                LOG.debug("  %s", exc)
        else:
            if yq in links:
                raise DownloadError(f"Listed file for {yq} could not be downloaded")
            LOG.info("  %dq%d not published yet (or not found) - skipped", *yq)
    return files


# --------------------------------------------------------------------------------------
# Reading SEC tab-delimited tables
# --------------------------------------------------------------------------------------
@dataclass
class ReadStats:
    rows: int = 0
    skipped_lines: int = 0
    files: int = 0
    absent: int = 0


def _find_member(zf: zipfile.ZipFile, table: str) -> str | None:
    names = [n for n in zf.namelist() if not n.endswith("/") and n.lower().endswith((".tsv", ".txt"))]
    table = table.upper()
    short = table.replace("FORM_C_", "")
    for n in names:
        stem = Path(n).stem.upper()
        if stem in (table, short) or stem.endswith("_" + table):
            return n
    return None


def read_sec_table(zip_paths: Iterable[Path], table: str, required: list[str],
                   stats: dict[str, ReadStats], optional: list[str] | None = None,
                   missing_ok: bool = False) -> pd.DataFrame:
    """Read one table from every quarterly zip, keeping only needed columns as strings.
    missing_ok: the table only exists in some quarters (e.g. the co-issuer table, which the
    SEC added after the 2021 crowdfunding-vehicle rule change); skip zips that lack it."""
    wanted = set(required) | set(optional or [])
    frames = []
    st = stats.setdefault(table, ReadStats())
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            member = _find_member(zf, table)
            if member is None:
                if missing_ok:
                    st.absent += 1
                    continue
                raise ValueError(f"{zp.name}: table {table} not found (members: {zf.namelist()})")
            raw = zf.read(member)
        raw_lines = raw.count(b"\n") - raw.count(b"\n\n")
        df = pd.read_csv(io.BytesIO(raw), sep="\t", dtype=str, quoting=csv.QUOTE_NONE,
                         keep_default_na=False, na_values=[""], encoding="utf-8",
                         encoding_errors="replace", on_bad_lines="skip",
                         usecols=lambda c: c.strip().lstrip("﻿").upper() in wanted)
        df.columns = [c.strip().lstrip("﻿").upper() for c in df.columns]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{zp.name}:{member} lacks required columns {missing}")
        for c in df.columns:  # strip stray surrounding quotes left by QUOTE_NONE
            df[c] = df[c].str.strip().str.strip('"').replace("", np.nan)
        st.files += 1
        st.rows += len(df)
        st.skipped_lines += max(raw_lines - 1 - len(df), 0)
        df["_SOURCE_FILE"] = zp.name
        frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(wanted))
    for c in wanted:
        if c not in out.columns:
            out[c] = np.nan
    return out


# --------------------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------------------
_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def parse_date(value) -> pd.Timestamp:
    """Accepts the date layouts seen in SEC data: YYYYMMDD, YYYY-MM-DD, YYYY-MMDD,
    YYYYMM-DD, DD-MON-YY, DD-MON-YYYY, MM/DD/YYYY, with or without a time part."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    s = str(value).strip().upper()
    if not s:
        return pd.NaT
    m = re.match(r"^(\d{1,2})-([A-Z]{3})-(\d{4}|\d{2})(?!\d)", s)
    if m and m.group(2) in _MONTHS:
        y = int(m.group(3))
        y = y + 2000 if y < 70 else (y + 1900 if y < 100 else y)
        return _safe_ts(y, _MONTHS[m.group(2)], int(m.group(1)))
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        return _safe_ts(int(m.group(3)), int(m.group(1)), int(m.group(2)))
    digits = re.sub(r"\D", "", s.split(" ")[0].split("T")[0])
    if len(digits) >= 8:
        return _safe_ts(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
    return pd.NaT


def _safe_ts(y: int, mo: int, d: int) -> pd.Timestamp:
    try:
        return pd.Timestamp(year=y, month=mo, day=d)
    except (ValueError, OverflowError):
        return pd.NaT


def parse_dates(series: pd.Series) -> pd.Series:
    uniq = series.dropna().unique()
    mapping = {v: parse_date(v) for v in uniq}
    return series.map(mapping).astype("datetime64[ns]")


def accession_year_agreement(accession: pd.Series, dates: pd.Series) -> float:
    """EDGAR accession numbers embed the filing year (0001234567-YY-000123). The share of
    rows whose parsed date has that year is an independent check on date parsing."""
    yy = pd.to_numeric(accession.astype(str).str.split("-").str[1], errors="coerce")
    ok = dates.notna() & yy.notna()
    if not ok.any():
        return float("nan")
    return float(((dates[ok].dt.year % 100) == yy[ok]).mean())


def parse_money(series: pd.Series) -> pd.Series:
    cleaned = (series.astype(str).str.replace(r"[\$,\s]", "", regex=True)
               .str.replace(r"^\((.*)\)$", r"-\1", regex=True))   # (123) -> -123
    return pd.to_numeric(cleaned.where(series.notna()), errors="coerce")


def norm_cik(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.extract(r"(\d+)", expand=False)
    return s.str.lstrip("0").where(s.notna() & (s.str.lstrip("0") != ""))


_LEGAL_SUFFIXES = {"inc", "incorporated", "llc", "l l c", "corp", "corporation", "co", "company",
                   "ltd", "limited", "pbc", "lp", "llp", "plc", "lc", "pllc"}


def norm_name(series: pd.Series) -> pd.Series:
    def _one(x):
        if not isinstance(x, str):
            return np.nan
        s = x.lower().replace("&", " and ")
        s = re.sub(r"\bd/?b/?a\b.*$", "", s)           # drop "dba ..." trading names
        s = re.sub(r"[^a-z0-9 ]", " ", s)
        s = re.sub(r"\bl\s+l\s+c\b", "llc", s)            # "L.L.C." -> llc
        s = re.sub(r"\bl\s+l\s+p\b", "llp", s)
        s = re.sub(r"\bl\s+p\b", "lp", s)
        s = re.sub(r"\bp\s+b\s+c\b", "pbc", s)
        tokens = s.split()
        if tokens and tokens[0] == "the":
            tokens = tokens[1:]
        while tokens and tokens[-1] in _LEGAL_SUFFIXES:
            tokens = tokens[:-1]
        out = " ".join(tokens)
        return out if len(out) >= 4 else np.nan
    return series.map(_one)


def clean_security_type(kind: pd.Series, other_desc: pd.Series) -> pd.Series:
    k = kind.fillna("").str.lower()
    d = other_desc.fillna("").str.lower()
    out = pd.Series("other", index=kind.index, dtype=object)
    out[k.str.contains("common|preferred|equity")] = "equity"
    out[k.str.contains("debt")] = "debt"
    is_other = ~k.str.contains("common|preferred|equity|debt")
    rules = [  # order matters: later rules override earlier ones
        (r"unit|membership|llc interest|limited liability company interest|\bclass [a-z]\b|share|stock|"
         r"equity|common|preferred", "equity"),
        (r"note|debt|loan|bond", "debt"),
        (r"revenue shar|revenue participation|profit shar|royalt", "revenue_share"),
        (r"convertible", "convertible_note"),
        (r"\bsafe\b|simple agreement for future equity|crowd ?safe", "safe"),
    ]
    for pattern, label in rules:
        out[is_other & d.str.contains(pattern)] = label
    out[kind.isna() & other_desc.isna()] = np.nan
    return out


# --------------------------------------------------------------------------------------
# Union-find for linking issuers and crowdfunding vehicles (co-issuers)
# --------------------------------------------------------------------------------------
class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


# --------------------------------------------------------------------------------------
# Core build
# --------------------------------------------------------------------------------------
@dataclass
class BuildLog:
    steps: list[tuple[str, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def step(self, name: str, n: int) -> None:
        LOG.info("  %-62s %8d", name, n)
        self.steps.append((name, n))


CF_SUB_COLS = ["ACCESSION_NUMBER", "SUBMISSION_TYPE", "FILING_DATE", "CIK", "FILE_NUMBER"]
CF_ISS_COLS = ["ACCESSION_NUMBER", "NAMEOFISSUER", "LEGALSTATUSFORM", "JURISDICTIONORGANIZATION",
               "DATEINCORPORATION", "STATEORCOUNTRY", "CITY", "ISSUERWEBSITE", "ISCOISSUER",
               "COMPANYNAME", "COMMISSIONCIK"]
CF_CO_COLS = ["ACCESSION_NUMBER", "COISSUERCIK", "NAMEOFCOISSUER"]
CF_DIS_NUM = {
    "NOOFSECURITYOFFERED": "num_securities_offered",
    "PRICE": "price_per_security_usd",
    "OFFERINGAMOUNT": "target_amount_usd",
    "MAXIMUMOFFERINGAMOUNT": "max_amount_usd",
    "CURRENTEMPLOYEES": "employees",
    "TOTALASSETMOSTRECENTFISCALYEAR": "total_assets_recent_usd",
    "TOTALASSETPRIORFISCALYEAR": "total_assets_prior_usd",
    "CASHEQUIMOSTRECENTFISCALYEAR": "cash_recent_usd",
    "CASHEQUIPRIORFISCALYEAR": "cash_prior_usd",
    "ACTRECEIVEDRECENTFISCALYEAR": "receivables_recent_usd",
    "ACTRECEIVEDPRIORFISCALYEAR": "receivables_prior_usd",
    "SHORTTERMDEBTMRECENTFISCALYEAR": "short_term_debt_recent_usd",
    "SHORTTERMDEBTPRIORFISCALYEAR": "short_term_debt_prior_usd",
    "LONGTERMDEBTRECENTFISCALYEAR": "long_term_debt_recent_usd",
    "LONGTERMDEBTPRIORFISCALYEAR": "long_term_debt_prior_usd",
    "REVENUEMOSTRECENTFISCALYEAR": "revenue_recent_usd",
    "REVENUEPRIORFISCALYEAR": "revenue_prior_usd",
    "COSTGOODSSOLDRECENTFISCALYEAR": "cogs_recent_usd",
    "COSTGOODSSOLDPRIORFISCALYEAR": "cogs_prior_usd",
    "TAXPAIDMOSTRECENTFISCALYEAR": "taxes_paid_recent_usd",
    "TAXPAIDPRIORFISCALYEAR": "taxes_paid_prior_usd",
    "NETINCOMEMOSTRECENTFISCALYEAR": "net_income_recent_usd",
    "NETINCOMEPRIORFISCALYEAR": "net_income_prior_usd",
}
CF_DIS_COLS = ["ACCESSION_NUMBER", "SECURITYOFFEREDTYPE", "SECURITYOFFEREDOTHERDESC",
               "OVERSUBSCRIPTIONACCEPTED", "DEADLINEDATE", "COMPENSATIONAMOUNT"] + list(CF_DIS_NUM)
FINANCIAL_RECENT = ["total_assets_recent_usd", "cash_recent_usd", "receivables_recent_usd",
                    "short_term_debt_recent_usd", "long_term_debt_recent_usd", "revenue_recent_usd",
                    "cogs_recent_usd", "taxes_paid_recent_usd", "net_income_recent_usd"]
NON_NEGATIVE = ["employees", "target_amount_usd", "max_amount_usd", "price_per_security_usd",
                "total_assets_recent_usd", "total_assets_prior_usd", "cash_recent_usd",
                "cash_prior_usd", "revenue_recent_usd", "revenue_prior_usd"]


def load_crowdfunding(zips: list[Path], blog: BuildLog, stats: dict) -> dict[str, pd.DataFrame]:
    LOG.info("Reading Reg CF tables")
    sub = read_sec_table(zips, "FORM_C_SUBMISSION", CF_SUB_COLS, stats)
    iss = read_sec_table(zips, "FORM_C_ISSUER_INFORMATION", ["ACCESSION_NUMBER", "NAMEOFISSUER"],
                         stats, optional=CF_ISS_COLS)
    dis = read_sec_table(zips, "FORM_C_DISCLOSURE", ["ACCESSION_NUMBER"], stats, optional=CF_DIS_COLS)
    co = read_sec_table(zips, "FORM_C_COISSUER_INFORMATION", ["ACCESSION_NUMBER"], stats,
                        optional=CF_CO_COLS, missing_ok=True)
    absent = stats["FORM_C_COISSUER_INFORMATION"].absent
    if absent:
        blog.notes.append(f"Co-issuer table absent from {absent} early quarterly files "
                          "(published only after crowdfunding vehicles were allowed); treated as no co-issuers")
    for name, df in (("submission", sub), ("issuer", iss), ("disclosure", dis)):
        before = len(df)
        df.drop_duplicates("ACCESSION_NUMBER", keep="last", inplace=True)
        if before != len(df):
            blog.notes.append(f"Reg CF {name}: dropped {before - len(df)} duplicate accession rows "
                              "(same filing repeated across quarterly files)")
    co.drop_duplicates(["ACCESSION_NUMBER", "COISSUERCIK"], inplace=True)
    return {"sub": sub, "iss": iss, "dis": dis, "co": co}


def load_formd(zips: list[Path], blog: BuildLog, stats: dict) -> pd.DataFrame:
    """Return one row per (Form D filing, issuer CIK) with filing date, type and amount sold."""
    LOG.info("Reading Form D tables")
    sub = read_sec_table(zips, "FORMDSUBMISSION", ["ACCESSIONNUMBER", "FILING_DATE", "SUBMISSIONTYPE"], stats)
    iss = read_sec_table(zips, "ISSUERS", ["ACCESSIONNUMBER", "CIK"], stats,
                         optional=["ENTITYNAME", "STATEORCOUNTRY", "IS_PRIMARYISSUER_FLAG"])
    off = read_sec_table(zips, "OFFERING", ["ACCESSIONNUMBER", "TOTALAMOUNTSOLD"], stats,
                         optional=["INDUSTRYGROUPTYPE", "TOTALOFFERINGAMOUNT", "REVENUERANGE"])
    sub = sub.drop_duplicates("ACCESSIONNUMBER", keep="last")
    off = off.drop_duplicates("ACCESSIONNUMBER", keep="last")
    iss = iss.drop_duplicates(["ACCESSIONNUMBER", "CIK"])
    d = iss.merge(sub, on="ACCESSIONNUMBER", how="inner").merge(
        off, on="ACCESSIONNUMBER", how="left", suffixes=("", "_OFF"))
    d["cik"] = norm_cik(d["CIK"])
    d["filing_date"] = parse_dates(d["FILING_DATE"])
    d["amount_sold"] = parse_money(d["TOTALAMOUNTSOLD"])
    d["submission_type"] = d["SUBMISSIONTYPE"].str.upper().str.strip()
    blog.step("Form D (filing x issuer) rows read", len(d))
    agree = accession_year_agreement(d["ACCESSIONNUMBER"], d["filing_date"])
    blog.notes.append(f"Form D filing dates agreeing with the year in their accession number: {agree:.2%}")
    if agree < 0.99:
        raise ValueError(f"Only {agree:.1%} of Form D filing dates match their accession-number year: "
                         "the FILING_DATE format has probably changed. Inspect the raw values before continuing.")
    return d


def build_dataset(cf: dict[str, pd.DataFrame], fd: pd.DataFrame, fred: dict[str, tuple],
                  blog: BuildLog, data_cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.Timestamp]:
    sub, iss, dis, co = cf["sub"], cf["iss"], cf["dis"], cf["co"]
    sub = sub.copy()
    sub["cik"] = norm_cik(sub["CIK"])
    sub["filing_date"] = parse_dates(sub["FILING_DATE"])
    sub["submission_type"] = sub["SUBMISSION_TYPE"].str.upper().str.strip()
    blog.step("Reg CF submissions (all form types)", len(sub))

    forms = sub.merge(iss, on="ACCESSION_NUMBER", how="left", suffixes=("", "_ISS")) \
               .merge(dis, on="ACCESSION_NUMBER", how="left", suffixes=("", "_DIS"))
    forms["deadline_date_raw"] = parse_dates(forms["DEADLINEDATE"])

    LOG.info("Data cutoff (end of the latest quarter published by BOTH sources): %s", data_cutoff.date())
    late = int((sub["filing_date"] > data_cutoff).sum())
    if late:
        blog.notes.append(f"{late} Reg CF filings dated after the cutoff (later quarter in one source only)")

    orig = forms[forms["submission_type"] == "C"].copy()
    blog.step("Original offerings (Form C)", len(orig))
    bad = orig["cik"].isna() | orig["filing_date"].isna()
    if bad.any():
        blog.notes.append(f"{int(bad.sum())} Form C rows dropped: missing CIK or filing date")
    orig = orig[~bad].sort_values(["cik", "filing_date", "ACCESSION_NUMBER"]).reset_index(drop=True)
    blog.step("  with valid CIK and filing date", len(orig))

    # ---- attach amendments (C/A) and withdrawals (C-W) to their original Form C --------
    def attach(events: pd.DataFrame) -> pd.Series:
        """Map each event accession -> original accession. Uses FILE_NUMBER when it
        identifies exactly one original for the same CIK, otherwise the latest original
        by the same CIK filed on or before the event."""
        result = pd.Series(index=events["ACCESSION_NUMBER"], dtype=object)
        fn_counts = orig.groupby(["cik", "FILE_NUMBER"])["ACCESSION_NUMBER"].agg(list)
        unique_fn = {k: v[0] for k, v in fn_counts.items() if len(v) == 1}
        for acc, cik, fnum in events[["ACCESSION_NUMBER", "cik", "FILE_NUMBER"]].itertuples(index=False):
            result[acc] = unique_fn.get((cik, fnum))
        left = events[result.reindex(events["ACCESSION_NUMBER"]).isna().values]
        left = left.dropna(subset=["filing_date", "cik"]).sort_values("filing_date")
        if len(left):
            o = orig[["cik", "filing_date", "ACCESSION_NUMBER"]].rename(
                columns={"ACCESSION_NUMBER": "orig_acc"}).sort_values("filing_date")
            m = pd.merge_asof(left[["ACCESSION_NUMBER", "cik", "filing_date"]], o,
                              on="filing_date", by="cik", direction="backward")
            for acc, oacc in m[["ACCESSION_NUMBER", "orig_acc"]].itertuples(index=False):
                result[acc] = oacc
        return result

    amend = forms[forms["submission_type"] == "C/A"].copy()
    amend["orig_acc"] = attach(amend).reindex(amend["ACCESSION_NUMBER"]).values
    withdraw = forms[forms["submission_type"] == "C-W"].copy()
    withdraw["orig_acc"] = attach(withdraw).reindex(withdraw["ACCESSION_NUMBER"]).values

    orig = orig.set_index("ACCESSION_NUMBER", drop=False)
    orig["n_amendments"] = amend.groupby("orig_acc").size().reindex(orig.index).fillna(0).astype(int)
    # deadline: an amendment filed on/before the original deadline may extend it
    am = amend.dropna(subset=["orig_acc", "deadline_date_raw"]).merge(
        orig[["deadline_date_raw"]].rename(columns={"deadline_date_raw": "orig_deadline"}),
        left_on="orig_acc", right_index=True)
    am = am[am["orig_deadline"].isna() | (am["filing_date"] <= am["orig_deadline"])]
    last_am_deadline = am.sort_values("filing_date").groupby("orig_acc")["deadline_date_raw"].last()
    orig["deadline_date"] = orig["deadline_date_raw"]
    ext = last_am_deadline.reindex(orig.index)
    orig["deadline_extended"] = (ext.notna() & orig["deadline_date_raw"].notna()
                                 & (ext > orig["deadline_date_raw"])).astype(int)
    orig["deadline_date"] = ext.where(ext.notna(), orig["deadline_date_raw"])

    withdrawn = set(withdraw["orig_acc"].dropna())
    orig["withdrawn"] = orig.index.isin(withdrawn)
    blog.step("  withdrawn (Form C-W) - excluded", int(orig["withdrawn"].sum()))
    no_deadline = orig["deadline_date"].isna() & ~orig["withdrawn"]
    blog.step("  missing/unparseable deadline - excluded", int(no_deadline.sum()))

    # ---- company grouping: issuer CIK + crowdfunding-vehicle co-issuer CIKs -------------
    co = co.copy()
    co["co_cik"] = norm_cik(co["COISSUERCIK"])
    co = co.dropna(subset=["co_cik"]).merge(sub[["ACCESSION_NUMBER", "cik"]], on="ACCESSION_NUMBER")
    co = co[co["co_cik"] != co["cik"]]
    issuers_per_co = co.groupby("co_cik")["cik"].nunique()
    shared = set(issuers_per_co[issuers_per_co > 1].index)
    if shared:
        blog.notes.append(f"{len(shared)} co-issuer CIKs appear with more than one issuer "
                          "(shared vehicles); they are NOT used to link companies or labels")
    uf = UnionFind()
    for c in sub["cik"].dropna().unique():
        uf.find(c)
    for a, b in co.loc[~co["co_cik"].isin(shared), ["cik", "co_cik"]].itertuples(index=False):
        uf.union(a, b)
    group_of = {c: uf.find(c) for c in uf.parent}
    orig["company_group_id"] = orig["cik"].map(group_of)

    # ---- follow-on events --------------------------------------------------------------
    # (a) later Reg CF offerings by the same company that were not withdrawn
    ev_cf = orig.loc[~orig["withdrawn"], ["cik", "filing_date", "ACCESSION_NUMBER"]].rename(
        columns={"ACCESSION_NUMBER": "event_accession"})
    ev_cf["event_cik"] = ev_cf["cik"]
    ev_cf["event_form"] = "FORM_C"
    ev_cf["match_method"] = "cik"
    # (b) Form D new notices with money sold
    fdn = fd[(fd["submission_type"] == "D") & (fd["amount_sold"] > 0)].dropna(subset=["filing_date"])
    ev_fd = fdn.loc[fdn["cik"].isin(group_of.keys()), ["cik", "filing_date", "ACCESSIONNUMBER"]] \
               .rename(columns={"ACCESSIONNUMBER": "event_accession"})
    ev_fd["event_cik"] = ev_fd["cik"]
    ev_fd["event_form"] = "FORM_D"
    ev_fd["match_method"] = "cik"
    # (c) fallback: Form D issuers whose CIK is unknown to Reg CF but whose normalised
    #     legal name + state match exactly one Reg CF company and one Form D CIK
    orig_names = orig.assign(nkey=norm_name(orig["NAMEOFISSUER"]) + "|" + orig["STATEORCOUNTRY"].fillna(""))
    key_groups = orig_names.dropna(subset=["nkey"]).groupby("nkey")["company_group_id"].nunique()
    key_to_group = orig_names.dropna(subset=["nkey"]).groupby("nkey")["company_group_id"].first()
    key_to_group = key_to_group[key_groups == 1]
    fd_unk = fdn[~fdn["cik"].isin(group_of.keys())].copy()
    fd_unk["nkey"] = norm_name(fd_unk["ENTITYNAME"]) + "|" + fd_unk["STATEORCOUNTRY"].fillna("")
    fd_unk = fd_unk.dropna(subset=["nkey"])
    ciks_per_key = fd_unk.groupby("nkey")["cik"].nunique()
    fd_unk = fd_unk[fd_unk["nkey"].map(ciks_per_key) == 1]
    fd_unk = fd_unk[fd_unk["nkey"].isin(key_to_group.index)]
    ev_nm = fd_unk[["nkey", "filing_date", "ACCESSIONNUMBER", "cik"]].rename(
        columns={"ACCESSIONNUMBER": "event_accession", "cik": "event_cik"})
    ev_nm["company_group_id"] = ev_nm["nkey"].map(key_to_group)
    ev_nm = ev_nm.drop(columns="nkey")
    ev_nm["event_form"] = "FORM_D"
    ev_nm["match_method"] = "name_state"
    blog.notes.append(f"Form D filings linked by exact normalised name + state (no shared CIK): "
                      f"{len(ev_nm)}")

    for e in (ev_cf, ev_fd):
        e["company_group_id"] = e["cik"].map(group_of)
    events = pd.concat([ev_cf.drop(columns="cik"), ev_fd.drop(columns="cik"), ev_nm],
                       ignore_index=True).drop_duplicates(["company_group_id", "event_accession"])

    # ---- keep modelling rows -----------------------------------------------------------
    df = orig[~orig["withdrawn"] & orig["deadline_date"].notna()].copy()
    blog.step("Offerings kept for the dataset", len(df))

    df["label_window_end"] = df["deadline_date"] + pd.DateOffset(months=LABEL_HORIZON_MONTHS)
    df["label_window_complete"] = (df["label_window_end"] <= data_cutoff).astype(int)

    # first follow-on event strictly after the deadline and within the horizon
    pairs = df[["ACCESSION_NUMBER", "company_group_id", "deadline_date", "label_window_end"]] \
        .merge(events, on="company_group_id", how="inner")
    pairs = pairs[(pairs["event_accession"] != pairs["ACCESSION_NUMBER"])
                  & (pairs["filing_date"] > pairs["deadline_date"])
                  & (pairs["filing_date"] <= pairs["label_window_end"])]
    pairs = pairs.sort_values(["ACCESSION_NUMBER", "filing_date", "event_form"])
    first = pairs.groupby("ACCESSION_NUMBER").first()
    has_d = pairs[pairs["event_form"] == "FORM_D"].groupby("ACCESSION_NUMBER").size()
    has_c = pairs[pairs["event_form"] == "FORM_C"].groupby("ACCESSION_NUMBER").size()

    df["followon_first_date"] = first["filing_date"].reindex(df.index)
    df["followon_first_form"] = first["event_form"].reindex(df.index)
    df["followon_first_accession"] = first["event_accession"].reindex(df.index)
    df["followon_first_cik"] = first["event_cik"].reindex(df.index)
    df["followon_match_method"] = first["match_method"].reindex(df.index)
    df["months_to_followon"] = ((df["followon_first_date"] - df["deadline_date"]).dt.days / 30.4375).round(1)

    complete = df["label_window_complete"] == 1
    df["followon_raise_24m"] = np.where(complete, df.index.isin(first.index).astype(float), np.nan)
    df["followon_formd_24m"] = np.where(complete, df.index.isin(has_d.index).astype(float), np.nan)
    df["followon_formc_24m"] = np.where(complete, df.index.isin(has_c.index).astype(float), np.nan)

    # ---- leakage-safe history features (only filings BEFORE this offering's filing date)
    hist = df[["ACCESSION_NUMBER", "company_group_id", "filing_date"]].merge(
        events, on="company_group_id", suffixes=("", "_ev"))
    hist = hist[hist["filing_date_ev"] < hist["filing_date"]]
    df["prior_regcf_offerings"] = hist[hist["event_form"] == "FORM_C"].groupby(
        "ACCESSION_NUMBER").size().reindex(df.index).fillna(0).astype(int)
    df["prior_formd_raises"] = hist[hist["event_form"] == "FORM_D"].groupby(
        "ACCESSION_NUMBER").size().reindex(df.index).fillna(0).astype(int)

    # ---- maturity and deal features ----------------------------------------------------
    for raw, new in CF_DIS_NUM.items():
        df[new] = parse_money(df[raw])
    df["incorporation_date"] = parse_dates(df["DATEINCORPORATION"])
    inc_bad = (df["incorporation_date"] < pd.Timestamp("1900-01-01")) | (df["incorporation_date"] > df["filing_date"])
    df["flag_incorporation_date_invalid"] = (inc_bad | (df["DATEINCORPORATION"].notna() & df["incorporation_date"].isna())).astype(int)
    df.loc[inc_bad, "incorporation_date"] = pd.NaT
    df["company_age_months"] = ((df["filing_date"] - df["incorporation_date"]).dt.days / 30.4375).round(1)

    df["campaign_length_days"] = (df["deadline_date"] - df["filing_date"]).dt.days
    df["flag_deadline_before_filing"] = (df["campaign_length_days"] < 0).astype(int)
    df["max_to_target_ratio"] = (df["max_amount_usd"] / df["target_amount_usd"]).where(df["target_amount_usd"] > 0)
    df["flag_max_below_target"] = ((df["max_amount_usd"] < df["target_amount_usd"]) & df["max_amount_usd"].notna()).astype(int)
    df["oversubscription_accepted"] = df["OVERSUBSCRIPTIONACCEPTED"].str.upper().map({"Y": 1, "N": 0})
    df["security_type_raw"] = df["SECURITYOFFEREDTYPE"]
    df["security_type_other_desc"] = df["SECURITYOFFEREDOTHERDESC"]
    df["security_type"] = clean_security_type(df["SECURITYOFFEREDTYPE"], df["SECURITYOFFEREDOTHERDESC"])
    pct = df["COMPENSATIONAMOUNT"].str.extract(r"(\d+(?:\.\d+)?)\s*%", expand=False)
    df["intermediary_fee_pct"] = pd.to_numeric(pct, errors="coerce").where(lambda s: (s >= 0) & (s <= 30))

    df["revenue_growth"] = ((df["revenue_recent_usd"] - df["revenue_prior_usd"]) / df["revenue_prior_usd"]) \
        .where(df["revenue_prior_usd"] > 0)
    df["gross_margin_recent"] = ((df["revenue_recent_usd"] - df["cogs_recent_usd"]) / df["revenue_recent_usd"]) \
        .where(df["revenue_recent_usd"] > 0)
    df["total_debt_recent_usd"] = df[["short_term_debt_recent_usd", "long_term_debt_recent_usd"]].sum(axis=1, min_count=1)
    df["debt_to_assets_recent"] = (df["total_debt_recent_usd"] / df["total_assets_recent_usd"]).where(df["total_assets_recent_usd"] > 0)
    df["annual_net_burn_usd"] = (-df["net_income_recent_usd"]).clip(lower=0)
    df["runway_months_proxy"] = ((df["cash_recent_usd"].fillna(0) + df["target_amount_usd"])
                                 / (df["annual_net_burn_usd"] / 12)).where(df["annual_net_burn_usd"] > 0).round(1)
    fin = df[FINANCIAL_RECENT]
    df["no_operating_history"] = (fin.fillna(0).eq(0).all(axis=1)).astype(int)
    df["financials_missing_count"] = fin.isna().sum(axis=1)
    rev = df["revenue_recent_usd"]
    df["stage_bucket"] = np.select(
        [rev.isna(), rev <= 0, rev < 1_000_000],
        ["unknown", "pre_revenue", "early_revenue"], default="scaling_revenue")
    df["flag_negative_values"] = (df[NON_NEGATIVE] < 0).any(axis=1).astype(int)
    df["flag_target_implausible"] = (df["target_amount_usd"] < 1000).astype(int)
    df["is_us_issuer"] = df["STATEORCOUNTRY"].isin(US_STATE_CODES).astype(int)

    # ---- market context (FRED), joined as of the filing date ---------------------------
    df = df.sort_values("filing_date")
    for col, (s, series_id, max_stale) in fred.items():
        s = s.dropna().sort_values("date")
        m = pd.merge_asof(df[["filing_date"]].reset_index(), s.rename(columns={"date": "obs_date"}),
                          left_on="filing_date", right_on="obs_date", direction="backward").set_index("ACCESSION_NUMBER")
        stale = (m["filing_date"] - m["obs_date"]).dt.days > max_stale
        df[col] = m["value"].where(~stale).reindex(df.index)
        if col == "nasdaq_close":
            df["market_data_date"] = m["obs_date"].where(~stale).reindex(df.index)
            for days, name in ((91, "nasdaq_return_3m"), (365, "nasdaq_return_12m")):
                past = pd.merge_asof((df[["filing_date"]] - pd.Timedelta(days=days)).reset_index()
                                     .sort_values("filing_date"),
                                     s.rename(columns={"date": "obs_date"}), left_on="filing_date",
                                     right_on="obs_date", direction="backward").set_index("ACCESSION_NUMBER")
                past_ok = (past["filing_date"] - past["obs_date"]).dt.days <= max_stale
                df[name] = (df["nasdaq_close"] / past["value"].where(past_ok).reindex(df.index) - 1).round(4)

    # ---- time-based split (each company in exactly one split, by its first offering) ---
    first_deadline = df.groupby("company_group_id")["deadline_date"].transform("min")
    last_labelled_deadline = data_cutoff - pd.DateOffset(months=LABEL_HORIZON_MONTHS)
    df["split"] = np.select(
        [first_deadline.dt.year <= TRAIN_LAST_YEAR, first_deadline.dt.year == VALID_YEAR,
         (first_deadline >= TEST_FIRST_DATE) & (first_deadline <= last_labelled_deadline)],
        ["train", "validation", "test"], default="unlabelled_recent")

    # ---- final column selection --------------------------------------------------------
    df["offering_id"] = df["ACCESSION_NUMBER"]
    df["company_name"] = df["NAMEOFISSUER"]
    df["state_or_country"] = df["STATEORCOUNTRY"]
    df["city"] = df["CITY"]
    df["jurisdiction_of_incorporation"] = df["JURISDICTIONORGANIZATION"]
    df["legal_status"] = df["LEGALSTATUSFORM"]
    df["website"] = df["ISSUERWEBSITE"]
    # The co-issuer field was added to Form C when crowdfunding vehicles were allowed (2021);
    # earlier filings cannot have a co-issuer, so a blank means 0.
    df["has_coissuer"] = df["ISCOISSUER"].str.upper().map({"Y": 1, "N": 0}).fillna(0).astype(int)
    df["intermediary_name"] = df["COMPANYNAME"]
    df["intermediary_cik"] = norm_cik(df["COMMISSIONCIK"])
    df["sec_file_number"] = df["FILE_NUMBER"]
    df["filing_year"] = df["filing_date"].dt.year
    df["source_file"] = df["_SOURCE_FILE"]
    df["filing_url"] = ("https://www.sec.gov/Archives/edgar/data/" + df["cik"] + "/"
                        + df["ACCESSION_NUMBER"].str.replace("-", "", regex=False) + "/")

    out = df[[c["column"] for c in DATA_DICTIONARY]].sort_values(["filing_date", "offering_id"]).reset_index(drop=True)
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out, data_cutoff


US_STATE_CODES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS",
    "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY",
    "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV",
    "WI", "WY", "PR", "VI", "GU", "AS", "MP"}


# --------------------------------------------------------------------------------------
# FRED
# --------------------------------------------------------------------------------------
def load_fred(client: PoliteClient, cache_dir: Path, offline: bool, base_csv_url: str,
              api_key: str | None) -> tuple[dict[str, tuple], dict]:
    LOG.info("Fetching FRED market series")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, manifest = {}, {}
    for series, col, max_stale in FRED_SERIES:
        dest = cache_dir / f"{series}.csv"
        url = base_csv_url.format(series=series)
        if not offline:
            if api_key:
                url = FRED_API_URL.format(series=series, key=api_key)
                if not (dest.exists() and _is_valid(dest, "csv")):
                    obs = client.get(url).json()["observations"]
                    pd.DataFrame(obs)[["date", "value"]].to_csv(dest, index=False)
            else:
                client.download(url, dest, "csv")
        if not dest.exists():
            raise DownloadError(f"FRED series {series} not available (offline and not cached)")
        raw = pd.read_csv(dest, dtype=str)
        raw.columns = ["date", "value"] + list(raw.columns[2:])
        s = pd.DataFrame({"date": pd.to_datetime(raw["date"], errors="coerce").astype("datetime64[ns]"),
                          "value": pd.to_numeric(raw["value"], errors="coerce")}).dropna()
        out[col] = (s, series, max_stale)
        manifest[series] = {"url": url.replace(api_key or "\0", "***"), "rows": len(s),
                            "first": str(s["date"].min().date()), "last": str(s["date"].max().date()),
                            "sha256": sha256(dest)}
        LOG.info("  %-10s %6d obs  %s to %s", series, len(s), s["date"].min().date(), s["date"].max().date())
    return out, manifest


# --------------------------------------------------------------------------------------
# Data dictionary (single source of truth for column order, meaning and source)
# --------------------------------------------------------------------------------------
def _d(column, group, dtype, unit, source, description):
    return {"column": column, "group": group, "type": dtype, "unit": unit, "source": source,
            "description": description}


SRC_SUB = "SEC Reg CF data sets: FORM_C_SUBMISSION"
SRC_ISS = "SEC Reg CF data sets: FORM_C_ISSUER_INFORMATION"
SRC_DIS = "SEC Reg CF data sets: FORM_C_DISCLOSURE"
SRC_DER = "Derived in build_dataset.py"
SRC_LBL = "Derived from SEC Reg CF + Form D data sets"
SRC_FRED = "FRED (Federal Reserve Bank of St. Louis)"

DATA_DICTIONARY = [
    # identifiers & metadata
    _d("offering_id", "identifier", "string", "", SRC_SUB, "SEC accession number of the original Form C filing. Unique row key."),
    _d("cik", "identifier", "string", "", SRC_SUB, "SEC Central Index Key of the issuer (leading zeros removed). Used to join all SEC sources."),
    _d("company_group_id", "identifier", "string", "", SRC_DER, "Company identifier after linking the issuer with its crowdfunding vehicle (co-issuer) CIKs. Use it for grouped splits and de-duplication."),
    _d("company_name", "identifier", "string", "", SRC_ISS, "Legal name of the issuer (NAMEOFISSUER)."),
    _d("sec_file_number", "identifier", "string", "", SRC_SUB, "SEC file number of the filing (FILE_NUMBER)."),
    _d("filing_url", "identifier", "string", "", SRC_DER, "EDGAR folder holding the filing and its PDF exhibits (pitch deck, offering memorandum)."),
    _d("source_file", "identifier", "string", "", SRC_DER, "Quarterly SEC zip the row came from, for traceability."),
    _d("filing_date", "dates", "date", "YYYY-MM-DD", SRC_SUB, "Date the original Form C was filed. This is the prediction date: no feature uses information dated after it."),
    _d("filing_year", "dates", "integer", "year", SRC_DER, "Calendar year of filing_date."),
    _d("deadline_date", "dates", "date", "YYYY-MM-DD", SRC_DIS, "Date by which the target amount must be raised; taken from the last amendment filed on or before the original deadline if it changed the deadline."),
    _d("deadline_extended", "dates", "0/1", "", SRC_DER, "1 if an amendment moved the deadline later."),
    _d("campaign_length_days", "dates", "integer", "days", SRC_DER, "deadline_date minus filing_date."),
    _d("n_amendments", "dates", "integer", "count", SRC_DER, "Number of Form C/A amendments attached to this offering."),
    # company profile
    _d("state_or_country", "company", "string", "2-letter code", SRC_ISS, "Issuer's state (US) or country code (STATEORCOUNTRY)."),
    _d("is_us_issuer", "company", "0/1", "", SRC_DER, "1 if state_or_country is a US state or territory."),
    _d("city", "company", "string", "", SRC_ISS, "Issuer's city."),
    _d("jurisdiction_of_incorporation", "company", "string", "2-letter code", SRC_ISS, "Where the company is legally registered (often DE)."),
    _d("legal_status", "company", "string", "", SRC_ISS, "Organisation type, e.g. Corporation or Limited Liability Company."),
    _d("website", "company", "string", "", SRC_ISS, "Issuer's website as filed."),
    _d("has_coissuer", "company", "0/1", "", SRC_ISS, "1 if the offering used a co-issuer (crowdfunding vehicle / SPV). The field only exists on filings from 2021, when vehicles were first allowed; earlier filings are 0."),
    _d("intermediary_name", "company", "string", "", SRC_ISS, "Funding portal or broker running the raise (e.g. Wefunder, Republic, StartEngine)."),
    _d("intermediary_cik", "company", "string", "", SRC_ISS, "CIK of the intermediary."),
    # maturity
    _d("incorporation_date", "maturity", "date", "YYYY-MM-DD", SRC_ISS, "Date the company was formed (DATEINCORPORATION). Blank if missing or implausible (before 1900 or after filing)."),
    _d("company_age_months", "maturity", "float", "months", SRC_DER, "Months from incorporation_date to filing_date."),
    _d("flag_incorporation_date_invalid", "maturity", "0/1", "", SRC_DER, "1 if an incorporation date was filed but could not be parsed or was implausible."),
    _d("employees", "maturity", "float", "people", SRC_DIS, "Current number of employees (CURRENTEMPLOYEES)."),
    _d("stage_bucket", "maturity", "category", "", SRC_DER, "pre_revenue (revenue_recent_usd = 0), early_revenue (0 to < $1M), scaling_revenue (>= $1M), unknown (missing). Thresholds are a team choice."),
    _d("no_operating_history", "maturity", "0/1", "", SRC_DER, "1 if every most-recent-year financial field is 0 or missing (typical for newly formed issuers). Separates a true 0 from a real figure."),
    _d("financials_missing_count", "maturity", "integer", "count", SRC_DER, "How many of the 9 most-recent-year financial fields are missing."),
    _d("total_assets_recent_usd", "financials", "float", "USD", SRC_DIS, "Total assets, most recent fiscal year."),
    _d("total_assets_prior_usd", "financials", "float", "USD", SRC_DIS, "Total assets, prior fiscal year."),
    _d("cash_recent_usd", "financials", "float", "USD", SRC_DIS, "Cash and cash equivalents, most recent fiscal year."),
    _d("cash_prior_usd", "financials", "float", "USD", SRC_DIS, "Cash and cash equivalents, prior fiscal year."),
    _d("receivables_recent_usd", "financials", "float", "USD", SRC_DIS, "Accounts receivable, most recent fiscal year."),
    _d("receivables_prior_usd", "financials", "float", "USD", SRC_DIS, "Accounts receivable, prior fiscal year."),
    _d("short_term_debt_recent_usd", "financials", "float", "USD", SRC_DIS, "Short-term debt, most recent fiscal year."),
    _d("short_term_debt_prior_usd", "financials", "float", "USD", SRC_DIS, "Short-term debt, prior fiscal year."),
    _d("long_term_debt_recent_usd", "financials", "float", "USD", SRC_DIS, "Long-term debt, most recent fiscal year."),
    _d("long_term_debt_prior_usd", "financials", "float", "USD", SRC_DIS, "Long-term debt, prior fiscal year."),
    _d("total_debt_recent_usd", "financials", "float", "USD", SRC_DER, "Short-term plus long-term debt, most recent fiscal year."),
    _d("revenue_recent_usd", "financials", "float", "USD", SRC_DIS, "Revenue, most recent fiscal year."),
    _d("revenue_prior_usd", "financials", "float", "USD", SRC_DIS, "Revenue, prior fiscal year."),
    _d("revenue_growth", "financials", "float", "ratio", SRC_DER, "(revenue_recent - revenue_prior) / revenue_prior; blank when prior revenue is 0 or missing. 0.5 = +50%."),
    _d("cogs_recent_usd", "financials", "float", "USD", SRC_DIS, "Cost of goods sold, most recent fiscal year."),
    _d("cogs_prior_usd", "financials", "float", "USD", SRC_DIS, "Cost of goods sold, prior fiscal year."),
    _d("gross_margin_recent", "financials", "float", "ratio", SRC_DER, "(revenue - COGS) / revenue, most recent year; blank when revenue is 0."),
    _d("taxes_paid_recent_usd", "financials", "float", "USD", SRC_DIS, "Taxes paid, most recent fiscal year."),
    _d("taxes_paid_prior_usd", "financials", "float", "USD", SRC_DIS, "Taxes paid, prior fiscal year."),
    _d("net_income_recent_usd", "financials", "float", "USD", SRC_DIS, "Net income, most recent fiscal year (negative = loss)."),
    _d("net_income_prior_usd", "financials", "float", "USD", SRC_DIS, "Net income, prior fiscal year."),
    _d("annual_net_burn_usd", "financials", "float", "USD/year", SRC_DER, "Net loss of the most recent year as a positive number; 0 if profitable."),
    _d("runway_months_proxy", "financials", "float", "months", SRC_DER, "(cash_recent + target_amount) / (annual_net_burn / 12). Blank if not burning cash. Proxy only: annual figures."),
    _d("debt_to_assets_recent", "financials", "float", "ratio", SRC_DER, "total_debt_recent / total_assets_recent."),
    # funding ask & deal terms
    _d("target_amount_usd", "funding_ask", "float", "USD", SRC_DIS, "Minimum (target) amount the company must raise (OFFERINGAMOUNT)."),
    _d("max_amount_usd", "funding_ask", "float", "USD", SRC_DIS, "Maximum amount the company will accept (MAXIMUMOFFERINGAMOUNT)."),
    _d("max_to_target_ratio", "funding_ask", "float", "ratio", SRC_DER, "max_amount / target_amount."),
    _d("oversubscription_accepted", "funding_ask", "0/1", "", SRC_DIS, "1 if the company accepts investment above the target."),
    _d("security_type", "deal_terms", "category", "", SRC_DER, "Cleaned security type: equity, safe, convertible_note, debt, revenue_share or other, from the filed type and its 'Other' description."),
    _d("security_type_raw", "deal_terms", "string", "", SRC_DIS, "Security type as filed (Common Stock, Preferred Stock, Debt, Other)."),
    _d("security_type_other_desc", "deal_terms", "string", "", SRC_DIS, "Free-text description when the filed type is 'Other'."),
    _d("price_per_security_usd", "deal_terms", "float", "USD", SRC_DIS, "Price per security. For SAFEs/notes this is often a nominal $1 and does NOT reveal the valuation cap."),
    _d("num_securities_offered", "deal_terms", "float", "count", SRC_DIS, "Number of securities offered at the target amount."),
    _d("intermediary_fee_pct", "deal_terms", "float", "% of raise", SRC_DER, "Portal commission parsed from COMPENSATIONAMOUNT text when stated as a percentage (0 to 30); blank otherwise."),
    # history
    _d("prior_regcf_offerings", "history", "integer", "count", SRC_DER, "Earlier non-withdrawn Form C offerings by the same company, filed before this filing_date."),
    _d("prior_formd_raises", "history", "integer", "count", SRC_DER, "Earlier Form D notices with money sold by the same company, filed before this filing_date."),
    # market
    _d("market_data_date", "market", "date", "YYYY-MM-DD", SRC_FRED, "Date of the NASDAQ observation used (latest on or before filing_date)."),
    _d("nasdaq_close", "market", "float", "index points", SRC_FRED + " series NASDAQCOM", "NASDAQ Composite close on market_data_date."),
    _d("nasdaq_return_3m", "market", "float", "ratio", SRC_FRED + " series NASDAQCOM", "NASDAQ Composite return over the 91 days before filing_date."),
    _d("nasdaq_return_12m", "market", "float", "ratio", SRC_FRED + " series NASDAQCOM", "NASDAQ Composite return over the 365 days before filing_date."),
    _d("vix_close", "market", "float", "index points", SRC_FRED + " series VIXCLS", "CBOE VIX volatility index, latest close on or before filing_date."),
    _d("treasury_10y_yield_pct", "market", "float", "percent", SRC_FRED + " series DGS10", "10-year US Treasury yield, latest on or before filing_date."),
    _d("fed_funds_rate_pct", "market", "float", "percent", SRC_FRED + " series FEDFUNDS", "Effective federal funds rate (monthly), latest month on or before filing_date."),
    # label
    _d("label_window_end", "label", "date", "YYYY-MM-DD", SRC_DER, "deadline_date + 24 months: end of the follow-on observation window."),
    _d("label_window_complete", "label", "0/1", "", SRC_DER, "1 if the whole 24-month window is covered by the data (label_window_end <= data cutoff). Labels are blank when 0."),
    _d("followon_raise_24m", "label", "0/1 or blank", "", SRC_LBL, "PRIMARY LABEL. 1 if the company filed a new non-withdrawn Form C, or a new Form D reporting money sold, after deadline_date and within 24 months; 0 if not; blank if the window is incomplete."),
    _d("followon_formd_24m", "label", "0/1 or blank", "", SRC_LBL, "Stricter variant: follow-on Form D with money sold only (a private raise that actually closed)."),
    _d("followon_formc_24m", "label", "0/1 or blank", "", SRC_LBL, "Variant: follow-on Reg CF offering only (a new raise attempt)."),
    _d("followon_first_date", "label", "date", "YYYY-MM-DD", SRC_LBL, "Filing date of the first follow-on event in the window. Filled even when the window is incomplete (useful for survival models)."),
    _d("followon_first_form", "label", "category", "", SRC_LBL, "FORM_C or FORM_D: form type of the first follow-on event."),
    _d("followon_first_accession", "label", "string", "", SRC_LBL, "Accession number of the first follow-on filing, so each positive label can be checked on EDGAR."),
    _d("followon_first_cik", "label", "string", "", SRC_LBL, "CIK under which the first follow-on filing was made (the company itself or its linked crowdfunding vehicle)."),
    _d("followon_match_method", "label", "category", "", SRC_DER, "How the follow-on filing was linked: cik (same SEC identifier, incl. crowdfunding-vehicle link) or name_state (exact normalised legal name + same state)."),
    _d("months_to_followon", "label", "float", "months", SRC_DER, "Months from deadline_date to followon_first_date."),
    # quality & split
    _d("flag_max_below_target", "quality", "0/1", "", SRC_DER, "1 if the filed maximum is below the target (filing error)."),
    _d("flag_deadline_before_filing", "quality", "0/1", "", SRC_DER, "1 if deadline_date is earlier than filing_date (filing error)."),
    _d("flag_target_implausible", "quality", "0/1", "", SRC_DER, "1 if the target amount is under $1,000 (almost certainly a filing error, e.g. $0.01); max_to_target_ratio is unreliable for these rows."),
    _d("flag_negative_values", "quality", "0/1", "", SRC_DER, "1 if a field that cannot be negative (employees, amounts, assets, cash, revenue) is negative."),
    _d("split", "split", "category", "", SRC_DER, "train (company's first deadline 2016-2021), validation (2022), test (2023-01-01 to data cutoff minus 24 months), unlabelled_recent (later). Grouped by company_group_id so no company spans two splits. Train/evaluate only on rows with a non-blank label."),
]


def write_dictionary(out_dir: Path) -> None:
    dd = pd.DataFrame(DATA_DICTIONARY)
    dd.to_csv(out_dir / "data_dictionary.csv", index=False)
    lines = ["# VentureLens dataset - data dictionary", "",
             "One row = one Regulation Crowdfunding offering (an original Form C filing). "
             "Withdrawn offerings and offerings without a usable deadline are excluded. "
             "Money is in US dollars, ratios are decimals (0.25 = 25%), dates are YYYY-MM-DD, "
             "and blank cells mean missing.", ""]
    for grp, sub in dd.groupby("group", sort=False):
        lines += [f"## {grp.replace('_', ' ').title()}", "",
                  "| Column | Type | Unit | Source | Meaning |", "| --- | --- | --- | --- | --- |"]
        for r in sub.itertuples():
            lines.append(f"| `{r.column}` | {r.type} | {r.unit} | {r.source} | {r.description} |")
        lines.append("")
    (out_dir / "data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Quality checks and report
# --------------------------------------------------------------------------------------
def run_checks(df: pd.DataFrame, cutoff: pd.Timestamp, min_labelled: int = 1000) -> list[tuple[str, bool, str]]:
    d = lambda c: pd.to_datetime(df[c], errors="coerce")
    res = []

    def add(name, ok, detail=""):
        res.append((name, bool(ok), detail))

    add("offering_id is unique", df["offering_id"].is_unique, f"{df['offering_id'].duplicated().sum()} duplicates")
    add("every row has cik, filing_date, deadline_date",
        df[["cik", "filing_date", "deadline_date"]].notna().all().all())
    lab = df["followon_raise_24m"]
    add("label blank exactly when window incomplete",
        ((lab.isna()) == (df["label_window_complete"] == 0)).all())
    add("label values are only 0/1", lab.dropna().isin([0, 1]).all())
    add("variant labels imply primary label",
        ((df["followon_formd_24m"].fillna(0) + df["followon_formc_24m"].fillna(0) > 0)
         <= (lab.fillna(0) == 1) | lab.isna()).all())
    fdate = d("followon_first_date")
    inwin = fdate.isna() | ((fdate > d("deadline_date")) & (fdate <= d("label_window_end")))
    add("follow-on dates fall inside (deadline, deadline + 24m]", inwin.all(), f"{(~inwin).sum()} violations")
    add("positive label rows have a follow-on accession",
        df.loc[lab == 1, "followon_first_accession"].notna().all())
    add("no follow-on accession equals the offering itself",
        (df["followon_first_accession"] != df["offering_id"]).all())
    mdate = d("market_data_date")
    add("market data never dated after filing_date", (mdate.isna() | (mdate <= d("filing_date"))).all())
    add("window marked complete only when it ends by the data cutoff",
        (d("label_window_end")[df["label_window_complete"] == 1] <= cutoff).all())
    add("each company sits in exactly one split", (df.groupby("company_group_id")["split"].nunique() <= 1).all())
    add("company age is non-negative", (df["company_age_months"].dropna() >= 0).all())
    for col, acc in (("filing_date", "offering_id"), ("followon_first_date", "followon_first_accession")):
        agree = accession_year_agreement(df[acc], d(col))
        add(f"{col} year matches its accession-number year (>= 99%)", agree >= 0.99, f"{agree:.2%}")
    fd_rows = df["followon_first_form"] == "FORM_D"
    years_d = d("followon_first_date")[fd_rows].dt.year
    add("Form D follow-ons are not all stuck in one year", years_d.nunique() > 1 or fd_rows.sum() < 20,
        f"{years_d.nunique()} distinct years")
    add("incorporation date not after filing date",
        (d("incorporation_date").isna() | (d("incorporation_date") <= d("filing_date"))).all())
    add("history counts are non-negative",
        (df[["prior_regcf_offerings", "prior_formd_raises"]] >= 0).all().all())
    labelled = lab.notna().sum()
    add(f"at least {min_labelled:,} labelled rows", labelled >= min_labelled, f"{labelled:,} labelled rows")
    rate = lab.mean() if labelled else float("nan")
    add("positive rate between 2% and 80% (sanity range)", labelled > 0 and 0.02 <= rate <= 0.80,
        f"{rate:.1%}" if labelled else "no labels")
    return res


def write_report(df: pd.DataFrame, cutoff: pd.Timestamp, blog: BuildLog, checks, stats,
                 out_dir: Path) -> None:
    L = ["# VentureLens dataset - data quality report", "",
         f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. Data cutoff (end of the latest quarter "
         f"published by both SEC sources): **{cutoff.date()}**. Rows: **{len(df):,}**. Columns: **{df.shape[1]}**.", ""]
    L += ["## Checks", "", "| Check | Result | Detail |", "| --- | --- | --- |"]
    for name, ok, detail in checks:
        L.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    L += ["", "## Build steps", "", "| Step | Rows |", "| --- | --- |"]
    L += [f"| {n} | {v:,} |" for n, v in blog.steps]
    L += ["", "## Source files read", "", "| Table | Files read | Files without this table | Rows | Malformed lines skipped |",
          "| --- | --- | --- | --- | --- |"]
    L += [f"| {t} | {s.files} | {s.absent} | {s.rows:,} | {s.skipped_lines:,} |" for t, s in stats.items()]
    if blog.notes:
        L += ["", "## Notes", ""] + [f"- {n}" for n in blog.notes]
    lab = df[df["followon_raise_24m"].notna()]
    L += ["", "## Label by deadline year (labelled rows only)", "",
          "| Deadline year | Offerings | Follow-on rate | Form D rate | Form C rate |", "| --- | --- | --- | --- | --- |"]
    yr = pd.to_datetime(lab["deadline_date"]).dt.year
    for y, g in lab.groupby(yr):
        L.append(f"| {y} | {len(g):,} | {g['followon_raise_24m'].mean():.1%} | "
                 f"{g['followon_formd_24m'].mean():.1%} | {g['followon_formc_24m'].mean():.1%} |")
    L += ["", "## Split sizes", "", "| Split | Rows | Labelled | Positive rate |", "| --- | --- | --- | --- |"]
    for s, g in df.groupby("split"):
        gl = g["followon_raise_24m"].dropna()
        L.append(f"| {s} | {len(g):,} | {len(gl):,} | {gl.mean():.1%} |" if len(gl) else f"| {s} | {len(g):,} | 0 | - |")
    mm = df["followon_match_method"].value_counts()
    L += ["", "## How follow-on filings were matched", "", "| Method | Rows |", "| --- | --- |"]
    L += [f"| {k} | {v:,} |" for k, v in mm.items()]
    L += ["", "## Missing values by column (share of rows)", "", "| Column | Missing |", "| --- | --- |"]
    miss = df.isna().mean().sort_values(ascending=False)
    L += [f"| {c} | {v:.1%} |" for c, v in miss.items() if v > 0]
    num = df.select_dtypes("number")
    desc = num.describe(percentiles=[0.01, 0.5, 0.99]).T
    L += ["", "## Numeric summary", "", "| Column | Count | 1st pct | Median | 99th pct | Max |",
          "| --- | --- | --- | --- | --- | --- |"]
    for c, r in desc.iterrows():
        L.append(f"| {c} | {int(r['count']):,} | {r['1%']:,.2f} | {r['50%']:,.2f} | {r['99%']:,.2f} | {r['max']:,.2f} |")
    L += ["", "## Flags", "", "| Flag | Rows |", "| --- | --- |"]
    for c in [c for c in df.columns if c.startswith("flag_")] + ["no_operating_history"]:
        L.append(f"| {c} | {int(df[c].sum()):,} |")
    L += ["", "## Manual spot-check sample", "",
          "Open each link on EDGAR and confirm the follow-on filing exists, belongs to the same company "
          "and is dated inside the window.", "", "| offering_id | company | deadline | follow-on form | follow-on date | follow-on filing |",
          "| --- | --- | --- | --- | --- | --- |"]
    pos = df[df["followon_raise_24m"] == 1]
    for r in pos.sample(min(20, len(pos)), random_state=7).itertuples():
        acc = str(r.followon_first_accession)
        url = f"https://www.sec.gov/Archives/edgar/data/{r.followon_first_cik}/{acc.replace('-', '')}/"
        L.append(f"| {r.offering_id} | {r.company_name} | {r.deadline_date} | {r.followon_first_form} | "
                 f"{r.followon_first_date} | [{acc}]({url}) |")
    (out_dir / "data_quality_report.md").write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="output", type=Path)
    ap.add_argument("--cache-dir", default="data_cache", type=Path)
    ap.add_argument("--offline", action="store_true", help="use cached downloads only")
    ap.add_argument("--allow-check-failures", action="store_true",
                    help="write outputs even if a quality check fails")
    ap.add_argument("--cf-index-url", default=CF_INDEX_URL)
    ap.add_argument("--formd-index-url", default=FORMD_INDEX_URL)
    ap.add_argument("--fred-csv-url", default=FRED_CSV_URL)
    ap.add_argument("--min-labelled-rows", type=int, default=1000)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not args.offline and (not ua or "@" not in ua):
        LOG.error('Set SEC_USER_AGENT to your name and email, e.g. export SEC_USER_AGENT="Jane Tan jane@u.nus.edu". '
                  "The SEC blocks automated requests without a contact address.")
        return 2
    client = PoliteClient(ua or "offline")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    blog, stats = BuildLog(), {}

    cf_files = collect_quarter_files(client, "cf", args.cf_index_url, r"_cf", [CF_ZIP_PATTERN],
                                     args.cache_dir / "regcf", FIRST_QUARTER, args.offline)
    fd_files = collect_quarter_files(client, "d", args.formd_index_url, r"_d(?:_\d+)?",
                                     FORMD_ZIP_PATTERNS, args.cache_dir / "formd", FORMD_FIRST_QUARTER, args.offline)
    cf_q, fd_q = {q for q, _, _ in cf_files}, {q for q, _, _ in fd_files}
    if max(cf_q) != max(fd_q):
        blog.notes.append(f"Latest quarter differs between sources (Reg CF {max(cf_q)}, Form D {max(fd_q)}); "
                          "the label cutoff uses the earlier of the two.")
    fred, fred_manifest = load_fred(client, args.cache_dir / "fred", args.offline, args.fred_csv_url,
                                    os.environ.get("FRED_API_KEY"))

    cf = load_crowdfunding([p for _, p, _ in cf_files], blog, stats)
    fd = load_formd([p for _, p, _ in fd_files], blog, stats)
    LOG.info("Building dataset")
    quarter_end = lambda yq: pd.Timestamp(year=yq[0], month=3 * yq[1], day=1) + pd.offsets.MonthEnd(0)
    cutoff = min(quarter_end(max(cf_q)), quarter_end(max(fd_q)))
    df, cutoff = build_dataset(cf, fd, fred, blog, cutoff)

    checks = run_checks(df, cutoff, args.min_labelled_rows)
    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        LOG.info("  [%s] %s %s", "PASS" if ok else "FAIL", name, f"({detail})" if detail else "")

    write_dictionary(args.out_dir)
    write_report(df, cutoff, blog, checks, stats, args.out_dir)
    manifest = {
        "built_at_utc": started.isoformat(), "script": Path(__file__).name,
        "data_cutoff": str(cutoff.date()), "rows": len(df), "columns": df.shape[1],
        "regcf_files": [{"quarter": f"{q[0]}q{q[1]}", "url": u, "sha256": sha256(p)} for q, p, u in cf_files],
        "formd_files": [{"quarter": f"{q[0]}q{q[1]}", "url": u, "sha256": sha256(p)} for q, p, u in fd_files],
        "fred": fred_manifest, "checks_failed": [c[0] for c in failed],
    }
    (args.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if failed and not args.allow_check_failures:
        LOG.error("%d quality check(s) failed - see %s. Dataset NOT written. Re-run with "
                  "--allow-check-failures to write it anyway.", len(failed), args.out_dir / "data_quality_report.md")
        return 1
    out_csv = args.out_dir / "venturelens_dataset.csv"
    df.to_csv(out_csv, index=False)
    LOG.info("Wrote %s (%d rows x %d columns). Labelled rows: %d, positive rate %.1f%%.",
             out_csv, len(df), df.shape[1], df["followon_raise_24m"].notna().sum(),
             100 * df["followon_raise_24m"].mean())
    return 0


if __name__ == "__main__":
    sys.exit(main())
