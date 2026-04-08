#!/usr/bin/env python3
"""
MF-SIGNAL: Mutual Fund Signal, Intelligence & Guidance for NAV Allocation Logic

Usage:
    python mf_signal.py                  # Full report with live data
    python mf_signal.py --regime-only    # Market regime only (fast)
    python mf_signal.py --backtest       # Run historical backtest
"""

import argparse
import logging
import sys
import time
from datetime import datetime

# Ensure project root is on path
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")

from services.market_data import get_current_market_snapshot
from services.nav_fetcher import fetch_all_funds_metrics
from services.regime_detector import detect_regime, format_regime_report
from services.fund_scorer import score_all_funds, format_fund_scores
from services.signal_generator import (
    generate_fund_signals, format_signals_report
)
from services.data_verifier import (
    run_full_verification, format_verify_report
)


BANNER = """
╔═══════════════════════════════════════════════════════════════════════╗
║                                                                       ║
║   ███╗   ███╗███████╗   ███████╗██╗ ██████╗ ███╗   ██╗ █████╗ ██╗    ║
║   ████╗ ████║██╔════╝   ██╔════╝██║██╔════╝ ████╗  ██║██╔══██╗██║    ║
║   ██╔████╔██║█████╗     ███████╗██║██║  ███╗██╔██╗ ██║███████║██║    ║
║   ██║╚██╔╝██║██╔══╝     ╚════██║██║██║   ██║██║╚██╗██║██╔══██║██║    ║
║   ██║ ╚═╝ ██║██║        ███████║██║╚██████╔╝██║ ╚████║██║  ██║███████╗║
║   ╚═╝     ╚═╝╚═╝        ╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═╝╚══════╝║
║                                                                       ║
║   Mutual Fund Signal, Intelligence & Guidance for NAV Allocation      ║
║   Inspired by: Jhunjhunwala | S Naren | Prashant Jain | Vijay Kedia   ║
║                                                                       ║
╚═══════════════════════════════════════════════════════════════════════╝
"""


def run_regime_only():
    """Quick mode: just show market regime assessment."""
    print("\n[1/2] Fetching market data...")
    snapshot = get_current_market_snapshot()

    print("[2/2] Computing market regime...")
    regime = detect_regime(snapshot)
    report = format_regime_report(regime, snapshot)
    print(report)

    return regime, snapshot


def run_full_report(verify: bool = False):
    """Full mode: regime + fund scores + signals + optional verification."""
    start = time.time()

    print("\n[1/4] Fetching market data...")
    snapshot = get_current_market_snapshot()

    print("[2/4] Computing market regime...")
    regime = detect_regime(snapshot)
    regime_report = format_regime_report(regime, snapshot)
    print(regime_report)

    print("[3/4] Fetching & scoring mutual funds (this may take 1-2 minutes)...")
    all_metrics = fetch_all_funds_metrics()

    if all_metrics.empty:
        print("\nERROR: Could not fetch any fund data. Check internet connection.")
        return

    scored = score_all_funds(all_metrics)
    scores_report = format_fund_scores(scored)
    print(scores_report)

    print("[4/4] Generating investment signals...")
    signals = generate_fund_signals(scored, regime)
    signals_report = format_signals_report(signals, regime)
    print(signals_report)

    # Run verification if requested
    if verify:
        print("\n[VERIFY] Running data verification checks...")
        report = run_full_verification(
            snapshot=snapshot, all_metrics=all_metrics, check_mfapi=True
        )
        print(format_verify_report(report))

    elapsed = time.time() - start
    print(f"\n  Report generated in {elapsed:.1f}s")
    print(f"  Data as of: {snapshot.get('date', 'N/A')}")
    print(f"  DISCLAIMER: This is not SEBI-registered investment advice.")
    print(f"  Consult a qualified financial advisor before investing.\n")


def run_backtest():
    """Run historical backtest to validate strategy."""
    from services.backtester import run_backtest as _run_backtest
    _run_backtest()


def run_verify_only():
    """Verify mode: run all data verification checks standalone."""
    print("\n[1/3] Fetching market data...")
    snapshot = get_current_market_snapshot()

    print("[2/3] Fetching fund metrics for validation...")
    all_metrics = fetch_all_funds_metrics()

    print("[3/3] Running verification checks...")
    report = run_full_verification(
        snapshot=snapshot,
        all_metrics=all_metrics if not all_metrics.empty else None,
        check_mfapi=True,
    )
    print(format_verify_report(report))


def main():
    parser = argparse.ArgumentParser(
        description="MF-SIGNAL: Indian Mutual Fund Investment Decision Engine"
    )
    parser.add_argument("--regime-only", action="store_true",
                        help="Show market regime only (fast, no fund data)")
    parser.add_argument("--backtest", action="store_true",
                        help="Run historical backtest")
    parser.add_argument("--verify", action="store_true",
                        help="Run data verification checks (add to full report or run standalone)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    log_level = logging.DEBUG if args.debug else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )

    print(BANNER)
    print(f"  Date: {datetime.now().strftime('%B %d, %Y %I:%M %p IST')}")

    if args.backtest:
        run_backtest()
    elif args.regime_only:
        run_regime_only()
    elif args.verify and not args.regime_only and not args.backtest:
        # If --verify is the only flag, run standalone verification
        # If combined with normal run, verification is added to full report
        run_verify_only()
    else:
        run_full_report(verify=args.verify)


if __name__ == "__main__":
    main()
