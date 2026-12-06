#!/usr/bin/env python3
"""
Diagnose why FRED downloads fail on this machine.

    python tools/check_fred.py

Tries the same CSV download the project uses, with different request settings, and prints
what actually comes back: HTTP status, content type, size, time taken and the start of the body.
"""
import os
import time

import requests

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
USER_AGENTS = {
    "python-requests default": None,
    "project (VentureLens)": "VentureLens/1.0 (student research project)",
    "browser-like": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0 Safari/537.36",
}


def try_once(series: str, ua_label: str, ua: str | None, timeout: int) -> None:
    headers = {"User-Agent": ua} if ua else {}
    t0 = time.time()
    try:
        r = requests.get(URL.format(series), headers=headers, timeout=timeout)
        dt = time.time() - t0
        body = r.text[:120].replace("\n", " | ")
        kind = "HTML page (not data!)" if "<html" in r.text[:500].lower() else "CSV data"
        print(f"  [{ua_label:<24}] HTTP {r.status_code} in {dt:5.1f}s, {len(r.content):>8,} bytes, "
              f"{r.headers.get('Content-Type', '?')} -> {kind}")
        print(f"      starts with: {body}")
    except Exception as exc:  # noqa: BLE001
        dt = time.time() - t0
        print(f"  [{ua_label:<24}] FAILED after {dt:5.1f}s: {type(exc).__name__}: {exc}")


def main() -> None:
    print("Proxy settings in this terminal:",
          {k: v for k, v in os.environ.items() if k.lower() in ("http_proxy", "https_proxy", "no_proxy")} or "none")
    print("\n1) Can we reach FRED at all? (home page)")
    try:
        r = requests.get("https://fred.stlouisfed.org/", timeout=20)
        print(f"  HTTP {r.status_code}, {len(r.content):,} bytes")
    except Exception as exc:  # noqa: BLE001
        print(f"  FAILED: {type(exc).__name__}: {exc}")

    for series in ("VIXCLS", "NASDAQCOM"):
        print(f"\n2) Download {series} with different User-Agents (60 s timeout)")
        for label, ua in USER_AGENTS.items():
            try_once(series, label, ua, timeout=60)

    print("\n3) Same download with the demo's old 15-second timeout")
    try_once("NASDAQCOM", "project (VentureLens)", USER_AGENTS["project (VentureLens)"], timeout=15)

    print("\nHow to read this:")
    print("  - Timeout / ReadTimeout      -> FRED is slow for you; the fixed demo waits longer and retries.")
    print("  - SSLError / CERTIFICATE     -> antivirus or a network (e.g. campus Wi-Fi) is intercepting HTTPS.")
    print("  - ProxyError                 -> a proxy is set in this terminal (see the first line).")
    print("  - ConnectionError / getaddrinfo -> no internet or DNS problem.")
    print("  - HTTP 403 / 429             -> FRED is blocking or rate-limiting this request.")
    print("  - HTTP 200 but 'HTML page'   -> FRED sent a web page instead of data (maintenance or a block page).")


if __name__ == "__main__":
    main()
