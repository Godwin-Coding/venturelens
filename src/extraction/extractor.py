"""Conservative local extraction of common pitch-deck fields.

This is an auditable first-pass extractor, not a general language model. It only
accepts values next to explicit labels and always returns source evidence.
Unmatched fields remain NIL for questionnaire review.
"""
from __future__ import annotations

import re
from datetime import date


MONEY = r"\$?\s*(-?[0-9]+(?:\.[0-9]+)?)\s*([kmb])?"


def _money(match: re.Match) -> float:
    value = float(match.group(1))
    scale = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get(
        (match.group(2) or "").lower(), 1
    )
    return value * scale


def _evidence(text: str, match: re.Match, width: int = 100) -> str:
    start = max(0, match.start() - width)
    end = min(len(text), match.end() + width)
    return " ".join(text[start:end].split())


def extract_fields(pages: list[str], notes: str = "", transcript: str = "",
                   source_label: str = "Deck page") -> dict:
    sources = [(f"{source_label} {i}", text) for i, text in enumerate(pages, 1) if text]
    if notes.strip():
        sources.append(("Analyst notes", notes))
    if transcript.strip():
        sources.append(("Pitch transcript", transcript))

    results: dict[str, dict] = {}

    patterns = {
        "employees": [
            (r"(?:team|headcount|employees?|staff)\s*(?:of|:|is|=)?\s*(\d{1,4})\b", lambda m: int(m.group(1))),
            (r"\b(\d{1,4})\s+(?:full[- ]time\s+)?employees?\b", lambda m: int(m.group(1))),
        ],
        "revenue_recent_usd": [
            (rf"(?:latest|current|annual|fy\s*20\d{{2}})?\s*revenue\s*(?:of|:|=|was|is)?\s*{MONEY}", _money),
        ],
        "revenue_prior_usd": [
            (rf"(?:prior|previous|fy\s*20\d{{2}})\s+(?:year\s+)?revenue\s*(?:of|:|=|was|is)?\s*{MONEY}", _money),
        ],
        "net_income_recent_usd": [
            (rf"(?:latest|current|annual)?\s*net income\s*(?:of|:|=|was|is)?\s*{MONEY}", _money),
        ],
        "cash_recent_usd": [
            (rf"(?:cash(?: on hand| balance)?|cash equivalents?)\s*(?:of|:|=|was|is)?\s*{MONEY}", _money),
        ],
        "total_assets_recent_usd": [
            (rf"total assets?\s*(?:of|:|=|was|is)?\s*{MONEY}", _money),
        ],
        "short_debt": [
            (rf"short[- ]term debt\s*(?:of|:|=|was|is)?\s*{MONEY}", _money),
        ],
        "long_debt": [
            (rf"long[- ]term debt\s*(?:of|:|=|was|is)?\s*{MONEY}", _money),
        ],
        "target_amount_usd": [
            (rf"(?:target raise|minimum raise|raising|seeking)\s*(?:of|:|=)?\s*{MONEY}", _money),
        ],
        "max_amount_usd": [
            (rf"(?:maximum raise|max(?:imum)? offering|raising up to|seeking up to)\s*(?:of|:|=)?\s*{MONEY}", _money),
        ],
        "campaign_length_days": [
            (r"(?:campaign|offering)\s+(?:length|period)\s*(?:of|:|=)?\s*(\d{1,4})\s*days?", lambda m: int(m.group(1))),
        ],
    }

    for source, text in sources:
        lowered = text.lower()
        for field, candidates in patterns.items():
            if field in results:
                continue
            for pattern, converter in candidates:
                match = re.search(pattern, lowered, flags=re.I)
                if match:
                    results[field] = {
                        "value": converter(match),
                        "source": source,
                        "evidence": _evidence(text, match),
                    }
                    break

        if "founded" not in results:
            match = re.search(r"\b(?:founded|incorporated|established)\s+(?:in\s+)?((?:19|20)\d{2})\b", lowered)
            if match:
                year = int(match.group(1))
                if 1900 <= year <= date.today().year:
                    results["founded"] = {
                        "value": f"{year}-01-01",
                        "source": source,
                        "evidence": _evidence(text, match),
                    }

        if "security_type" not in results:
            security_patterns = [
                (r"\b(?:crowd\s*)?safe\b|simple agreement for future equity", "safe"),
                (r"\bconvertible note\b", "convertible_note"),
                (r"\brevenue share\b", "revenue_share"),
                (r"\bdebt offering\b|\bpromissory note\b", "debt"),
                (r"\bequity offering\b|\bcommon stock\b|\bpreferred stock\b", "equity"),
            ]
            for pattern, category in security_patterns:
                match = re.search(pattern, lowered, flags=re.I)
                if match:
                    results["security_type"] = {
                        "value": category,
                        "source": source,
                        "evidence": _evidence(text, match),
                    }
                    break

    return results
