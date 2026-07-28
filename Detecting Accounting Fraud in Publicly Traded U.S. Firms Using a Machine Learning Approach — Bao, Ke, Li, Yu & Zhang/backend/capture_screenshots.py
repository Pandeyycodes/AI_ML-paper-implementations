"""Capture crisp screenshots of the running frontend for the README/docs.

Requires the frontend (:3000) and backend to be running. Uses the OS-installed
Edge (Chromium) so no browser download is needed:
    python backend/capture_screenshots.py
"""
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:3000"

SHOTS = [
    ("overview",    "/",                  True),
    ("leaderboard", "/leaderboard",       True),
    ("firm-detail", "/firm/10903/2005",   True),   # McGuire / UnitedHealth options-backdating
    ("cases",       "/cases",             True),
]


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1440, "height": 900},
                                device_scale_factor=2)
        for name, route, full in SHOTS:
            page.goto(BASE + route, wait_until="networkidle", timeout=45000)
            page.wait_for_timeout(2600)  # let data load + entrance animation settle
            page.mouse.move(6, 6)
            fp = OUT / f"{name}.png"
            page.screenshot(path=str(fp), full_page=full)
            print(f"  saved {fp.name}  ({fp.stat().st_size // 1024} KB)", flush=True)
        browser.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
