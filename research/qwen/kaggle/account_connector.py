"""K01K: local, read-only browser account audit.

Run on a trusted desktop (not GitHub-hosted CI):
  python -m pip install playwright
  python -m playwright install chromium
  python research/qwen/kaggle/account_connector.py

Sign in directly on Kaggle in the opened browser if requested.
A dedicated local browser profile retains the login for subsequent runs.
Only an allowlisted status report is written; never export browser state,
cookies, tokens, phone numbers, page text or screenshots to GitHub.
No settings are changed and no compute sessions are started.
"""
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

SETTINGS = "https://www.kaggle.com/settings"
PROFILE = Path.home() / ".kaggle-account-audit-browser"
REPORT = Path.home() / "kaggle-account-audit-status.json"

def classify(text):
    lines = [" ".join(x.lower().split()) for x in text.splitlines() if x.strip()]
    value = " ".join(lines)
    if not re.search(r"\bphone verification\b", value):
        return "unknown"
    # Accept only explicit phone statements or isolated status labels.
    # An unrelated "email verified" must never be treated as phone verified.
    stripped = re.sub(r"^phone verification\s*[:\-]?\s*", "", value)
    negative = bool(
        re.search(r"\b(?:your )?phone(?: number)? (?:is )?(?:not verified|unverified)\b", value)
        or re.search(r"\bverify (?:your )?phone(?: number)?\b", value)
        or stripped in {"not verified", "unverified", "verification required"}
        or any(x in {"not verified", "unverified", "verification required"} for x in lines)
    )
    positive = bool(
        re.search(r"\b(?:your )?phone(?: number)? (?:is |has been )?(?:successfully )?verified\b", value)
        or stripped in {"verified", "successfully verified"}
        or any(x in {"verified", "successfully verified"} for x in lines)
        or bool(re.match(r"^verified\s*[;,.]", stripped))
    )
    if negative == positive:
        return "unknown"
    return "verified" if positive else "not_verified"

def scan(page):
    u = urlsplit(page.url)
    if u.scheme != "https" or u.hostname != "www.kaggle.com" or u.path.rstrip("/") != "/settings":
        return "unknown", False
    # Limit classification to the nearest visible phone verification region.
    labels = page.get_by_text(re.compile(r"^\s*Phone Verification\s*$", re.I))
    flags = set()
    for i in range(min(labels.count(), 8)):
        label = labels.nth(i)
        if not label.is_visible():
            continue
        for depth in (1, 2, 3):
            block = label.locator("xpath=" + "/".join([".."] * depth))
            try:
                txt = block.inner_text(timeout=1200)
            except Exception:
                continue
            if len(txt) > 550 or len(re.findall(r"phone verification", txt, re.I)) != 1:
                break
            value = classify(txt)
            if value != "unknown":
                flags.add(value)
                break
    return (next(iter(flags)) if len(flags) == 1 else "unknown"), True

def main():
    from playwright.sync_api import sync_playwright
    PROFILE.mkdir(mode=0o700, exist_ok=True)
    if os.name == "posix":
        PROFILE.chmod(0o700)
    report = {"experiment": "K01K", "mode": "local_browser_read_only",
              "phone_verification": "unknown", "settings_page_seen": False,
              "compute_started": False, "settings_changed": False}
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(PROFILE), headless=False)
        try:
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.goto(SETTINGS, wait_until="domcontentloaded", timeout=60000)
            print("If Kaggle requests sign-in, complete it in the browser. Do not enter credentials in the terminal.", flush=True)
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if page.is_closed():
                    break
                status, seen = scan(page)
                report["settings_page_seen"] |= seen
                report["phone_verification"] = status
                if status != "unknown":
                    break
                page.wait_for_timeout(1500)
        finally:
            ctx.close()
    # Do not publish this report automatically or store the browser profile
    # within the repository. User may choose to share this small JSON report.
    fd = os.open(REPORT, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    if os.name == "posix":
        REPORT.chmod(0o600)
    print(json.dumps(report, indent=2))
    print("Report saved locally:", REPORT)
    return 0 if report["phone_verification"] != "unknown" else 2

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        assert classify("Phone Verification Not verified") == "not_verified"
        assert classify("Phone Verification Verified") == "verified"
        assert classify("Phone Verification") == "unknown"
        assert classify("Phone Verification\nYour email is verified") == "unknown"
        assert classify("Phone Verification\nYour phone number is verified") == "verified"
        assert classify("Phone Verification\nYour phone number is not verified") == "not_verified"
        assert classify("Email verified") == "unknown"
        assert classify("Phone Verification Verified; verify your phone number") == "unknown"
        print("STATUS_CLASSIFIER_SELF_TEST_OK")
    else:
        sys.exit(main())
