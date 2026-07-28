"""
Step 4 — SEC EDGAR client + MD&A linguistic features.

Respects SEC fair-access rules: descriptive User-Agent with a contact email,
<=10 requests/second (we self-throttle to ~7/s). Everything is fetched live
from data.sec.gov / www.sec.gov — no third-party mirrors.

Identity resolution (the hard part): the dataset ships only Compustat `gvkey`,
but EDGAR is keyed by CIK. For fiscal years 2009-2014 every filer reports
structured XBRL, so we map gvkey -> CIK by matching the dataset's Assets /
Revenues / NetIncome (in $M) against the SEC XBRL `frames` API (actual $).
"""
from __future__ import annotations

import os
import re
import threading
import time

import requests

# SEC requires a descriptive User-Agent with a contact email. Set EDGAR_CONTACT
# to your own email before running Step 4; the fallback is a neutral placeholder.
UA = {"User-Agent": f"LedgerGuard Research {os.environ.get('EDGAR_CONTACT', 'contact@example.com')}"}
_last = [0.0]
_MIN_INTERVAL = 0.12  # global spacing -> <10 req/s even across threads
_lock = threading.Lock()
# SEC responses in this environment are latency-bound (tens of seconds), so we
# fetch concurrently; the lock only enforces the global <10/s spacing.


def _throttle():
    with _lock:
        dt = time.time() - _last[0]
        if dt < _MIN_INTERVAL:
            time.sleep(_MIN_INTERVAL - dt)
        _last[0] = time.time()


def get(url, timeout=90, **kw):
    _throttle()
    for attempt in range(3):
        try:
            return requests.get(url, headers=UA, timeout=timeout, **kw)
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1.0)


def frames(concept: str, cy: int, kind="Q4I") -> dict[int, float]:
    """{cik: value} for a us-gaap concept in calendar year `cy`.
    kind='Q4I' = instant at year end (balance-sheet items like Assets);
    kind='' = duration full year (flow items like Revenues/NetIncomeLoss)."""
    period = f"CY{cy}{kind}"
    url = f"https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/USD/{period}.json"
    r = get(url)
    if r.status_code != 200:
        return {}
    out = {}
    for d in r.json().get("data", []):
        out[int(d["cik"])] = float(d["val"])
    return out


def get_submissions(cik: int) -> dict:
    r = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    return r.json() if r.status_code == 200 else {}


def _scan_block(block: dict, fyear: int):
    forms = block.get("form", [])
    for i, f in enumerate(forms):
        if f not in ("10-K", "10-K405", "10-KSB"):
            continue
        rep = block["reportDate"][i]
        doc = block["primaryDocument"][i]
        if not rep or not doc:
            continue
        ry, rm = int(rep[:4]), int(rep[5:7])
        # Compustat fyear convention: fiscal years ending Jan-May are labelled
        # with the PRIOR calendar year; Jun-Dec keep the current year.
        fy_label = ry if rm >= 6 else ry - 1
        if fy_label == fyear:
            return (block["accessionNumber"][i], doc, block["filingDate"][i], rep)
    return None


def find_10k(cik: int, fyear: int):
    """Return (accession, primary_doc, filing_date, report_date) for the 10-K
    covering fiscal year `fyear`, or None. Scans the 'recent' block and any
    older submission shards (needed for 2009-2013 filings of prolific filers)."""
    sub = get_submissions(cik)
    if not sub:
        return None
    hit = _scan_block(sub.get("filings", {}).get("recent", {}), fyear)
    if hit:
        return hit
    for shard in sub.get("filings", {}).get("files", []):
        r = get(f"https://data.sec.gov/submissions/{shard['name']}")
        if r.status_code == 200:
            hit = _scan_block(r.json(), fyear)
            if hit:
                return hit
    return None


def fetch_filing_text(cik: int, accession: str, primary_doc: str) -> str:
    acc = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{primary_doc}"
    r = get(url)
    if r.status_code != 200:
        return ""
    return r.text


def html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "table"]):
        tag.decompose()
    txt = soup.get_text(" ")
    txt = re.sub(r"\xa0", " ", txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n\s*\n+", "\n", txt)
    return txt


_MDA_START = re.compile(r"management.{0,3}s\s+discussion\s+and\s+analysis", re.I)
_MDA_END = re.compile(
    r"item\s*7a[\.\s:)]|item\s*8[\.\s:)]|quantitative\s+and\s+qualitative\s+"
    r"disclosures|report\s+of\s+independent\s+regist", re.I)


def extract_mda(text: str) -> str:
    """Slice out the MD&A section. There are usually several 'Management's
    Discussion and Analysis' mentions (table of contents, page headers, the
    real body). We build a candidate slice from each start to the next end
    marker and keep the LONGEST one — that's the actual body."""
    starts = [m.start() for m in _MDA_START.finditer(text)]
    if not starts:
        return ""
    best = ""
    for s in starts:
        tail = text[s:]
        e = _MDA_END.search(tail, pos=400)
        cand = tail[: e.start()] if e else tail[:80000]
        if len(cand) > len(best):
            best = cand
    return best.strip()
