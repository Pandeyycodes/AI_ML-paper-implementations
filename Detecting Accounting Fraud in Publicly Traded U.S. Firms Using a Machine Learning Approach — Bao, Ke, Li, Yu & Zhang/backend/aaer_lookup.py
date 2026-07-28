"""Cross-reference case-study AAER numbers with real SEC company names.

Scrapes the SEC AAER year-index pages (friactionsYYYY.shtml), which list each
release as 'AAER-#### ... <company / respondent>'. Enriches case_studies.json.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledgerguard.edgar import get

ART = Path(__file__).resolve().parent.parent / "artifacts"

# Modern AAER listing: "<respondent title> Release No. LR-#####, AAER-####".
# The company/respondent name precedes "Release No."; capture that window.
YEARS = list(range(2003, 2013))
ENTRY = re.compile(
    r"([A-Z][A-Za-z0-9 .,&'/\-]{3,110}?)\s+Release No\.[^,]*,\s*AAER[- ](\d{3,4})",
    re.I)


def build_index():
    idx = {}
    for y in YEARS:
        url = (f"https://www.sec.gov/enforcement-litigation/"
               f"accounting-auditing-enforcement-releases?aId=&year={y}&month=All")
        try:
            r = get(url, timeout=60)
        except Exception:
            continue
        if r.status_code != 200:
            continue
        from bs4 import BeautifulSoup
        text = BeautifulSoup(r.text, "lxml").get_text(" ")
        text = re.sub(r"\s+", " ", text)
        for m in ENTRY.finditer(text):
            title = m.group(1).strip(" .,-–")
            num = int(m.group(2))
            # trim leading boilerplate; keep the last clause (usually the name)
            title = re.sub(r"^.*\b(In the Matter of|SEC v\.?|United States v\.?)\s+",
                           "", title, flags=re.I).strip()
            idx.setdefault(num, title[:90])
        print(f"  {y}: index now {len(idx)} AAERs", flush=True)
    return idx


def main():
    cases = json.loads((ART / "case_studies.json").read_text())
    idx = build_index()
    (ART / "aaer_index.json").write_text(json.dumps(idx))
    for c in cases:
        n = c.get("p_aaer")
        c["company_name"] = idx.get(n) or idx.get(n - 1) or idx.get(n + 1)
        c["aaer_url"] = ("https://www.sec.gov/cgi-bin/srqsb?text=aaer" if False else
                         f"https://www.sec.gov/divisions/enforce/friactions.shtml")
        print(f"  AAER {n} -> {c['company_name']}", flush=True)
    (ART / "case_studies.json").write_text(json.dumps(cases, indent=2))
    print(f"Enriched {len(cases)} cases", flush=True)


if __name__ == "__main__":
    main()
