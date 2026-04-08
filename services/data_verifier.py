"""
Data Verifier — Validates all data used by MF-SIGNAL.

Checks:
1. Market data range validation (Nifty, PE, VIX, USD/INR, Crude)
2. Staleness detection (weekend/holiday awareness)
3. Fallback detection (warn when default values used)
4. PE approximation sanity check
5. Fund scheme code vs MFAPI name cross-validation
6. Duplicate scheme code detection
7. NAV data freshness per fund
"""

import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Expected data ranges (based on historical Indian market data)
# ---------------------------------------------------------------------------
VALID_RANGES = {
    "nifty_price":    (3000, 40000,  "Nifty 50 Price"),
    "nifty_pe":       (8, 50,       "Nifty PE Ratio"),
    "india_vix":      (5, 90,       "India VIX"),
    "usdinr":         (60, 110,     "USD/INR Rate"),
    "crude_oil":      (15, 200,     "Crude Oil (WTI)"),
    "nifty_200dma":   (3000, 35000, "Nifty 200 DMA"),
    "pct_above_200dma": (-40, 40,   "% Above 200 DMA"),
    "drawdown_from_52w_high": (-60, 0.5, "Drawdown from 52W High"),
}

# Default fallback values used in market_data.py
FALLBACK_VALUES = {
    "india_vix": 15.0,
    "usdinr": 85.0,
    "crude_oil": 75.0,
}


@dataclass
class VerifyCheck:
    """A single verification check result."""
    name: str
    status: str  # PASS, WARN, FAIL
    message: str
    value: Optional[str] = None


@dataclass
class VerifyReport:
    """Complete data verification report."""
    timestamp: str = ""
    checks: list = field(default_factory=list)

    @property
    def pass_count(self):
        return sum(1 for c in self.checks if c.status == "PASS")

    @property
    def warn_count(self):
        return sum(1 for c in self.checks if c.status == "WARN")

    @property
    def fail_count(self):
        return sum(1 for c in self.checks if c.status == "FAIL")

    @property
    def total(self):
        return len(self.checks)


def verify_market_data_ranges(snapshot: dict) -> list[VerifyCheck]:
    """Check all market data values are within expected ranges."""
    checks = []

    for field_name, (lo, hi, label) in VALID_RANGES.items():
        val = snapshot.get(field_name)

        if val is None:
            checks.append(VerifyCheck(
                name=f"Range: {label}",
                status="FAIL",
                message=f"{label} is missing from snapshot",
            ))
            continue

        if lo <= val <= hi:
            checks.append(VerifyCheck(
                name=f"Range: {label}",
                status="PASS",
                message=f"{label} = {val} (valid range: {lo}-{hi})",
                value=str(val),
            ))
        else:
            checks.append(VerifyCheck(
                name=f"Range: {label}",
                status="FAIL",
                message=f"{label} = {val} is OUT OF RANGE (expected {lo}-{hi})",
                value=str(val),
            ))

    return checks


def verify_data_staleness(snapshot: dict) -> list[VerifyCheck]:
    """Check if market data is stale (e.g., from a past trading day)."""
    checks = []

    data_date_str = snapshot.get("date", "")
    if not data_date_str:
        checks.append(VerifyCheck(
            name="Staleness: Data Date",
            status="FAIL",
            message="No data date in snapshot",
        ))
        return checks

    try:
        data_date = datetime.strptime(data_date_str, "%Y-%m-%d")
        now = datetime.now()
        days_old = (now - data_date).days

        if days_old == 0:
            checks.append(VerifyCheck(
                name="Staleness: Market Data",
                status="PASS",
                message=f"Data is from today ({data_date_str})",
                value=data_date_str,
            ))
        elif days_old <= 1:
            checks.append(VerifyCheck(
                name="Staleness: Market Data",
                status="PASS",
                message=f"Data is from yesterday ({data_date_str}) — market may be closed today",
                value=data_date_str,
            ))
        elif days_old <= 3:
            # Likely weekend
            weekday = data_date.weekday()  # 0=Mon, 4=Fri
            if weekday == 4 and now.weekday() in (5, 6, 0):  # Friday data on Sat/Sun/Mon
                checks.append(VerifyCheck(
                    name="Staleness: Market Data",
                    status="PASS",
                    message=f"Data from Friday ({data_date_str}) — weekend gap is normal",
                    value=data_date_str,
                ))
            else:
                checks.append(VerifyCheck(
                    name="Staleness: Market Data",
                    status="WARN",
                    message=f"Data is {days_old} days old ({data_date_str}) — possible holiday or fetch issue",
                    value=data_date_str,
                ))
        else:
            checks.append(VerifyCheck(
                name="Staleness: Market Data",
                status="FAIL",
                message=f"Data is {days_old} days old ({data_date_str}) — STALE! Check internet/API",
                value=data_date_str,
            ))
    except ValueError:
        checks.append(VerifyCheck(
            name="Staleness: Market Data",
            status="FAIL",
            message=f"Cannot parse data date: {data_date_str}",
        ))

    return checks


def verify_fallback_detection(snapshot: dict) -> list[VerifyCheck]:
    """Detect if any market data is using hardcoded fallback values."""
    checks = []

    for field_name, fallback_val in FALLBACK_VALUES.items():
        actual_val = snapshot.get(field_name)
        label = VALID_RANGES.get(field_name, (0, 0, field_name))[2]

        if actual_val is None:
            checks.append(VerifyCheck(
                name=f"Fallback: {label}",
                status="FAIL",
                message=f"{label} is missing — API fetch likely failed",
            ))
        elif actual_val == fallback_val:
            checks.append(VerifyCheck(
                name=f"Fallback: {label}",
                status="WARN",
                message=f"{label} = {actual_val} (EXACT fallback value {fallback_val}) — may be using default, not live data",
                value=str(actual_val),
            ))
        else:
            checks.append(VerifyCheck(
                name=f"Fallback: {label}",
                status="PASS",
                message=f"{label} = {actual_val} (not a fallback value)",
                value=str(actual_val),
            ))

    return checks


def verify_pe_approximation(snapshot: dict) -> list[VerifyCheck]:
    """Sanity-check the approximate PE calculation."""
    checks = []

    pe = snapshot.get("nifty_pe")
    price = snapshot.get("nifty_price")

    if pe is None or price is None:
        checks.append(VerifyCheck(
            name="PE Approximation",
            status="FAIL",
            message="PE or Nifty price is missing",
        ))
        return checks

    # PE should be in a reasonable range
    if 10 <= pe <= 40:
        checks.append(VerifyCheck(
            name="PE: Reasonable Range",
            status="PASS",
            message=f"Approximate PE = {pe:.1f} (within 10-40 range)",
            value=f"{pe:.1f}",
        ))
    else:
        checks.append(VerifyCheck(
            name="PE: Reasonable Range",
            status="FAIL",
            message=f"Approximate PE = {pe:.1f} is UNREASONABLE (expected 10-40). "
                    f"Check PE anchor values in market_data.py",
            value=f"{pe:.1f}",
        ))

    # Cross-check: implied earnings yield should be 2.5-12%
    earnings_yield = 100 / pe if pe > 0 else 0
    if 2.5 <= earnings_yield <= 12:
        checks.append(VerifyCheck(
            name="PE: Earnings Yield",
            status="PASS",
            message=f"Implied earnings yield = {earnings_yield:.1f}% (reasonable)",
            value=f"{earnings_yield:.1f}%",
        ))
    else:
        checks.append(VerifyCheck(
            name="PE: Earnings Yield",
            status="WARN",
            message=f"Implied earnings yield = {earnings_yield:.1f}% — unusual, verify PE anchor",
            value=f"{earnings_yield:.1f}%",
        ))

    # NOTE: PE is approximate (derived from price + anchor). Add a standing reminder.
    checks.append(VerifyCheck(
        name="PE: Source Note",
        status="WARN",
        message=f"PE is APPROXIMATED from price ratio (anchor: 21.5 on 2026-04-01). "
                f"For precise PE, compare with niftyindices.com manually.",
    ))

    return checks


def verify_scheme_codes(timeout: int = 10) -> list[VerifyCheck]:
    """
    Cross-validate scheme codes against MFAPI to ensure each code
    maps to the expected fund name.
    """
    checks = []

    # Check for duplicate scheme codes across categories
    code_map = {}
    for category, funds in config.FUND_UNIVERSE.items():
        for fund in funds:
            code = fund["code"]
            if code in code_map:
                prev_cat, prev_name = code_map[code]
                checks.append(VerifyCheck(
                    name=f"Duplicate: Code {code}",
                    status="FAIL",
                    message=f"Scheme {code} used for '{fund['name']}' ({category}) "
                            f"AND '{prev_name}' ({prev_cat})",
                ))
            else:
                code_map[code] = (category, fund["name"])

    if not any(c.status == "FAIL" for c in checks):
        checks.append(VerifyCheck(
            name="Duplicate: Scheme Codes",
            status="PASS",
            message=f"All {len(code_map)} scheme codes are unique across categories",
        ))

    # Validate a sample of scheme codes against MFAPI
    import random
    all_funds = []
    for category, funds in config.FUND_UNIVERSE.items():
        for fund in funds:
            all_funds.append((category, fund))

    # Check up to 5 random funds for name match
    sample = random.sample(all_funds, min(5, len(all_funds)))

    session = requests.Session()
    session.headers.update({"User-Agent": "MF-Signal/1.0"})

    for category, fund in sample:
        code = fund["code"]
        expected_name = fund["name"]
        try:
            resp = session.get(
                f"{config.MFAPI_BASE}/{code}",
                timeout=timeout,
                verify=False,
            )
            data = resp.json()
            actual_name = data.get("meta", {}).get("scheme_name", "UNKNOWN")

            # Fuzzy match: check if key words overlap
            expected_words = set(expected_name.lower().replace("-", " ").split())
            actual_words = set(actual_name.lower().replace("-", " ").split())
            # Remove common filler words
            fillers = {"fund", "direct", "plan", "growth", "option", "the", "of", "&", "and"}
            expected_key = expected_words - fillers
            actual_key = actual_words - fillers

            overlap = len(expected_key & actual_key)
            total = max(len(expected_key), 1)

            if overlap / total >= 0.5:
                checks.append(VerifyCheck(
                    name=f"MFAPI: {code}",
                    status="PASS",
                    message=f"Code {code} -> '{actual_name[:50]}' (matches expected)",
                    value=actual_name[:50],
                ))
            else:
                checks.append(VerifyCheck(
                    name=f"MFAPI: {code}",
                    status="FAIL",
                    message=f"Code {code} MISMATCH!\n"
                            f"      Expected: {expected_name[:50]}\n"
                            f"      Actual:   {actual_name[:50]}",
                    value=actual_name[:50],
                ))
        except Exception as e:
            checks.append(VerifyCheck(
                name=f"MFAPI: {code}",
                status="WARN",
                message=f"Could not verify code {code}: {str(e)[:60]}",
            ))

    return checks


def verify_nav_freshness() -> list[VerifyCheck]:
    """Check NAV cache freshness for all funds."""
    checks = []

    if not config.DB_PATH.exists():
        checks.append(VerifyCheck(
            name="NAV Cache",
            status="WARN",
            message="No NAV cache exists yet (first run will fetch fresh data)",
        ))
        return checks

    try:
        conn = sqlite3.connect(str(config.DB_PATH))

        # Check each scheme's latest NAV date
        stale_funds = []
        fresh_funds = 0
        missing_funds = []
        now = datetime.now()

        all_codes = config.ALL_SCHEME_CODES
        for code in all_codes:
            result = conn.execute(
                "SELECT MAX(date) FROM nav_cache WHERE scheme_code = ?",
                (code,)
            ).fetchone()

            if result[0] is None:
                missing_funds.append(code)
                continue

            last_date = datetime.strptime(result[0], "%Y-%m-%d")
            days_old = (now - last_date).days

            if days_old <= 3:
                fresh_funds += 1
            else:
                stale_funds.append((code, days_old))

        conn.close()

        if fresh_funds > 0:
            checks.append(VerifyCheck(
                name="NAV Cache: Fresh",
                status="PASS",
                message=f"{fresh_funds}/{len(all_codes)} funds have fresh NAV data (<= 3 days old)",
            ))

        if missing_funds:
            checks.append(VerifyCheck(
                name="NAV Cache: Missing",
                status="WARN",
                message=f"{len(missing_funds)} funds have no cached NAV data (will be fetched on run)",
            ))

        if stale_funds:
            worst = max(stale_funds, key=lambda x: x[1])
            checks.append(VerifyCheck(
                name="NAV Cache: Stale",
                status="WARN",
                message=f"{len(stale_funds)} funds have stale NAV cache "
                        f"(oldest: code {worst[0]}, {worst[1]} days old)",
            ))

    except Exception as e:
        checks.append(VerifyCheck(
            name="NAV Cache",
            status="WARN",
            message=f"Error checking NAV cache: {e}",
        ))

    return checks


def verify_fund_metrics(all_metrics: pd.DataFrame) -> list[VerifyCheck]:
    """Validate fund metrics after computation."""
    checks = []

    if all_metrics is None or all_metrics.empty:
        checks.append(VerifyCheck(
            name="Fund Metrics",
            status="FAIL",
            message="No fund metrics available to verify",
        ))
        return checks

    total = len(all_metrics)

    # Check for error funds
    if "error" in all_metrics.columns:
        import numpy as np
        error_mask = all_metrics["error"].apply(
            lambda x: x is not None and not (isinstance(x, float) and np.isnan(x)) and x != ""
        )
        error_count = error_mask.sum()
        if error_count > 0:
            error_names = all_metrics.loc[error_mask, "name"].tolist()
            checks.append(VerifyCheck(
                name="Fund Data: Errors",
                status="WARN" if error_count <= 3 else "FAIL",
                message=f"{error_count}/{total} funds returned errors: {', '.join(str(n)[:30] for n in error_names[:5])}",
            ))
        else:
            checks.append(VerifyCheck(
                name="Fund Data: Errors",
                status="PASS",
                message=f"All {total} funds returned data successfully",
            ))

    # Check for suspicious CAGR values
    if "cagr_1yr" in all_metrics.columns:
        extreme_cagr = all_metrics[
            (all_metrics["cagr_1yr"].notna()) &
            ((all_metrics["cagr_1yr"] > 100) | (all_metrics["cagr_1yr"] < -60))
        ]
        if not extreme_cagr.empty:
            names = extreme_cagr["name"].tolist()
            checks.append(VerifyCheck(
                name="Fund Data: CAGR Range",
                status="WARN",
                message=f"{len(extreme_cagr)} funds have extreme 1Y CAGR (>100% or <-60%): "
                        f"{', '.join(str(n)[:25] for n in names[:3])}",
            ))
        else:
            checks.append(VerifyCheck(
                name="Fund Data: CAGR Range",
                status="PASS",
                message="All fund 1Y CAGR values within reasonable range",
            ))

    # Check NAV is positive
    if "current_nav" in all_metrics.columns:
        bad_nav = all_metrics[
            (all_metrics["current_nav"].notna()) &
            (all_metrics["current_nav"] <= 0)
        ]
        if not bad_nav.empty:
            checks.append(VerifyCheck(
                name="Fund Data: NAV",
                status="FAIL",
                message=f"{len(bad_nav)} funds have non-positive NAV!",
            ))
        else:
            valid_nav_count = all_metrics["current_nav"].notna().sum()
            checks.append(VerifyCheck(
                name="Fund Data: NAV",
                status="PASS",
                message=f"{valid_nav_count}/{total} funds have valid positive NAV",
            ))

    return checks


def run_full_verification(snapshot: dict = None,
                          all_metrics: pd.DataFrame = None,
                          check_mfapi: bool = True) -> VerifyReport:
    """
    Run all verification checks and return a complete report.

    Args:
        snapshot: Market data snapshot (if None, skips market checks)
        all_metrics: Fund metrics DataFrame (if None, skips fund checks)
        check_mfapi: Whether to validate scheme codes against MFAPI (slower)
    """
    report = VerifyReport(timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    if snapshot:
        report.checks.extend(verify_market_data_ranges(snapshot))
        report.checks.extend(verify_data_staleness(snapshot))
        report.checks.extend(verify_fallback_detection(snapshot))
        report.checks.extend(verify_pe_approximation(snapshot))

    if check_mfapi:
        report.checks.extend(verify_scheme_codes())

    report.checks.extend(verify_nav_freshness())

    if all_metrics is not None:
        report.checks.extend(verify_fund_metrics(all_metrics))

    return report


def format_verify_report(report: VerifyReport) -> str:
    """Format verification report for terminal display."""
    lines = []
    lines.append(f"\n{'='*70}")
    lines.append(f"  DATA VERIFICATION REPORT — {report.timestamp}")
    lines.append(f"{'='*70}")

    status_icons = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}

    # Group by status
    for status in ["FAIL", "WARN", "PASS"]:
        group = [c for c in report.checks if c.status == status]
        if not group:
            continue

        lines.append(f"\n  {'─'*66}")
        lines.append(f"  {status} ({len(group)} checks)")
        lines.append(f"  {'─'*66}")

        for check in group:
            icon = status_icons[check.status]
            lines.append(f"  {icon} {check.name}")
            # Indent multi-line messages
            for msg_line in check.message.split("\n"):
                lines.append(f"         {msg_line}")

    lines.append(f"\n  {'='*66}")
    lines.append(f"  SUMMARY: {report.pass_count} PASS / {report.warn_count} WARN / {report.fail_count} FAIL")

    if report.fail_count == 0 and report.warn_count == 0:
        lines.append(f"  All checks passed. Data appears reliable.")
    elif report.fail_count == 0:
        lines.append(f"  No critical failures. Review warnings above.")
    else:
        lines.append(f"  CRITICAL: {report.fail_count} check(s) failed! Review and fix before trusting results.")

    lines.append(f"{'='*70}")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    print("Running standalone data verification...")

    from services.market_data import get_current_market_snapshot

    print("[1/2] Fetching market data...")
    snapshot = get_current_market_snapshot()

    print("[2/2] Running verification checks...")
    report = run_full_verification(snapshot=snapshot, check_mfapi=True)
    print(format_verify_report(report))
