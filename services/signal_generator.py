"""
Signal Generator — Produces actionable ENTER/HOLD/EXIT signals per fund,
and portfolio-level SIP/Lump-sum recommendations.

Inspired by:
- Prashant Jain: Anti-panic hold rules during market-wide crashes
- Jhunjhunwala: Buy aggressively during fear
- S Naren: Contrarian deployment in drawdowns
"""

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from services.regime_detector import MarketRegime

logger = logging.getLogger(__name__)


@dataclass
class FundSignal:
    """Signal for a single fund."""
    scheme_code: int = 0
    name: str = ""
    category: str = ""
    signal: str = "HOLD"           # ENTER, HOLD, EXIT, SWITCH
    reason: str = ""
    score: float = 0.0
    rating: str = ""
    priority: int = 0              # 1 = highest priority
    # Per-fund SIP recommendation
    sip_action: str = "NORMAL"
    allocation_pct: float = 0.0    # Recommended % of equity allocation
    # Enriched fund info
    current_nav: float = 0.0
    cagr_1yr: Optional[float] = None
    cagr_3yr: Optional[float] = None
    cagr_5yr: Optional[float] = None
    sharpe_3yr: Optional[float] = None
    max_drawdown_3yr: Optional[float] = None
    volatility_1yr: Optional[float] = None
    rolling_return_consistency: Optional[float] = None


def generate_fund_signals(scored_df: pd.DataFrame,
                           regime: MarketRegime) -> list[FundSignal]:
    """
    Generate ENTER/HOLD/EXIT signals for each fund based on score + regime.

    Rules:
    - ENTER: Score >= 60, fund category matches allocation need, 3yr+ track record
    - HOLD: Score >= 40, not underperforming severely
    - EXIT: Score < 30, or underperforming for extended period
    - Anti-panic override: Don't EXIT during deep value if fund is relatively OK
    """
    signals = []

    for category in ["large_cap", "mid_cap", "small_cap", "flexi_cap", "hybrid_baf", "debt_short"]:
        cat_funds = scored_df[scored_df["category"] == category].copy()
        if cat_funds.empty:
            continue

        # Get target allocation for this category
        target_pct = _get_category_target_pct(category, regime)

        # Rank within category
        cat_funds = cat_funds.sort_values("total_score", ascending=False)

        for rank, (_, fund) in enumerate(cat_funds.iterrows(), 1):
            sig = FundSignal()
            sig.scheme_code = int(fund.get("scheme_code", 0))
            sig.name = str(fund.get("name", "Unknown"))
            sig.category = category
            sig.score = fund.get("total_score", 0)
            sig.rating = fund.get("rating", "N/A")
            sig.priority = rank

            # Populate enriched fund info
            sig.current_nav = fund.get("current_nav", 0) or 0
            sig.cagr_1yr = fund.get("cagr_1yr")
            sig.cagr_3yr = fund.get("cagr_3yr")
            sig.cagr_5yr = fund.get("cagr_5yr")
            sig.sharpe_3yr = fund.get("sharpe_3yr")
            sig.max_drawdown_3yr = fund.get("max_drawdown_3yr")
            sig.volatility_1yr = fund.get("volatility_1yr")
            sig.rolling_return_consistency = fund.get("rolling_return_consistency")

            score = sig.score
            cagr_3yr = fund.get("cagr_3yr")
            cagr_1yr = fund.get("cagr_1yr")
            data_points = fund.get("data_points", 0)

            # Check if fund has enough track record (at least ~2 years of data)
            has_track_record = data_points >= 500

            # ANTI-PANIC OVERRIDE (Prashant Jain principle)
            is_market_crash = regime.pe_zone in ("DEEP_VALUE", "UNDERVALUED")
            is_fund_relatively_ok = score >= 35 and rank <= 4

            if score >= 70 and has_track_record and rank <= 2:
                sig.signal = "STRONG ENTER"
                sig.reason = f"Elite fund (Score: {score:.0f}), top {rank} in category"
                sig.allocation_pct = target_pct * 0.4 if rank == 1 else target_pct * 0.3

            elif score >= 60 and has_track_record:
                sig.signal = "ENTER"
                sig.reason = f"Good fund (Score: {score:.0f}), rank #{rank} in category"
                sig.allocation_pct = target_pct * 0.25 if rank <= 3 else target_pct * 0.15

            elif score >= 40:
                sig.signal = "HOLD"
                sig.reason = f"Average performance (Score: {score:.0f}), monitoring"
                sig.allocation_pct = target_pct * 0.15

            elif score >= 30 and is_market_crash and is_fund_relatively_ok:
                # ANTI-PANIC: Don't exit during crashes if fund is OK
                sig.signal = "HOLD (Anti-Panic)"
                sig.reason = (f"Score {score:.0f} is low, but market is in {regime.pe_zone_label}. "
                             f"Drawdown likely market-wide, not fund-specific. HOLD + BOOST SIP.")
                sig.allocation_pct = target_pct * 0.10

            elif score < 30:
                sig.signal = "EXIT"
                sig.reason = f"Poor performance (Score: {score:.0f}). Switch to top-rated fund in category."
                sig.allocation_pct = 0

            else:
                sig.signal = "HOLD"
                sig.reason = f"Below average (Score: {score:.0f}). Consider switching if persists."
                sig.allocation_pct = target_pct * 0.10

            # SIP action: debt funds use INVERSE logic (park more in debt
            # when equity is expensive), equity funds follow regime multiplier
            if category in ("debt_short",):
                sig.sip_action = _debt_sip_action(sig.signal, regime)
            elif sig.signal in ("STRONG ENTER", "ENTER"):
                sig.sip_action = regime.sip_action
            elif sig.signal == "HOLD":
                sig.sip_action = "NORMAL SIP" if regime.sip_multiplier >= 1.0 else "REDUCE SIP"
            elif sig.signal == "HOLD (Anti-Panic)":
                sig.sip_action = "BOOST SIP"  # Contrarian: boost into crashes
            else:
                sig.sip_action = "STOP SIP (EXIT)"

            signals.append(sig)

    return signals


def _get_category_target_pct(category: str, regime: MarketRegime) -> float:
    """Get target allocation % for a fund category based on regime."""
    equity_pct = regime.equity_pct

    if category == "large_cap":
        return equity_pct * regime.large_cap_pct / 100
    elif category == "mid_cap":
        return equity_pct * regime.mid_cap_pct / 100
    elif category == "small_cap":
        return equity_pct * regime.small_cap_pct / 100
    elif category == "flexi_cap":
        return equity_pct * 0.20  # 20% of equity in flexi
    elif category == "hybrid_baf":
        return 15.0  # Fixed 15% in BAF for stability
    elif category == "debt_short":
        return regime.debt_pct * 0.50  # Half of debt in short-term
    return 10.0


def _debt_sip_action(fund_signal: str, regime: MarketRegime) -> str:
    """
    Determine SIP action for debt funds — INVERSE of equity logic.

    When equity markets are expensive (high PE), investors should park MORE
    in debt (increase debt SIP). When equity is cheap (low PE), deploy
    capital to equity instead (reduce debt SIP to redeploy).

    Debt fund quality (ENTER/HOLD/EXIT) still matters: a poor-quality debt
    fund gets EXIT regardless.
    """
    if fund_signal == "EXIT":
        return "STOP SIP (EXIT)"

    # Inverse mapping: low equity multiplier (expensive market) -> high debt SIP
    m = regime.sip_multiplier
    if m <= 0.50:
        debt_action = "BOOST SIP"       # Equity bubble → max park in debt
    elif m <= 0.75:
        debt_action = "INCREASE SIP"    # Equity expensive → increase debt parking
    elif m <= 1.25:
        debt_action = "NORMAL SIP"      # Fair value → normal debt allocation
    elif m <= 1.75:
        debt_action = "REDUCE SIP"      # Equity cheap → deploy to equity instead
    else:
        debt_action = "MINIMAL SIP"     # Deep value / crisis → all-in on equity

    # If fund quality is HOLD (not great), cap at NORMAL SIP
    if fund_signal == "HOLD" and debt_action in ("BOOST SIP", "INCREASE SIP"):
        debt_action = "NORMAL SIP"

    return debt_action


def get_top_picks(signals: list[FundSignal], n: int = 3) -> dict[str, list[FundSignal]]:
    """Get top N fund picks per category (ENTER or STRONG ENTER only)."""
    picks = {}
    for sig in signals:
        if sig.signal in ("STRONG ENTER", "ENTER"):
            cat = sig.category
            if cat not in picks:
                picks[cat] = []
            picks[cat].append(sig)

    # Sort by score and take top N
    for cat in picks:
        picks[cat] = sorted(picks[cat], key=lambda s: s.score, reverse=True)[:n]

    return picks


def get_exit_alerts(signals: list[FundSignal]) -> list[FundSignal]:
    """Get all EXIT signals."""
    return [s for s in signals if s.signal == "EXIT"]


def get_anti_panic_holds(signals: list[FundSignal]) -> list[FundSignal]:
    """Get all anti-panic hold signals."""
    return [s for s in signals if s.signal == "HOLD (Anti-Panic)"]


def format_signals_report(signals: list[FundSignal], regime: MarketRegime) -> str:
    """Format signals as terminal-friendly report."""
    lines = []
    lines.append(f"\n{'='*90}")
    lines.append(f"  INVESTMENT SIGNALS")
    lines.append(f"{'='*90}")

    # Top Picks
    top_picks = get_top_picks(signals)
    if top_picks:
        lines.append(f"\n  TOP PICKS (Recommended for new investment)")
        lines.append(f"  {'─'*85}")
        for cat, picks in top_picks.items():
            cat_label = cat.replace("_", " ").title()
            lines.append(f"\n  {cat_label}:")
            for i, p in enumerate(picks, 1):
                name = p.name[:55]
                lines.append(f"    {i}. {name:<55} Score: {p.score:>5.1f}  [{p.signal}]")
                nav_str = f"NAV: Rs {p.current_nav:,.2f}" if p.current_nav else "NAV: N/A"
                cagr1_str = f"{p.cagr_1yr:+.1f}%" if p.cagr_1yr is not None else "N/A"
                cagr3_str = f"{p.cagr_3yr:+.1f}%" if p.cagr_3yr is not None else "N/A"
                cagr5_str = f"{p.cagr_5yr:+.1f}%" if p.cagr_5yr is not None else "N/A"
                sharpe_str = f"{p.sharpe_3yr:.2f}" if p.sharpe_3yr is not None else "N/A"
                maxdd_str = f"{p.max_drawdown_3yr:.1f}%" if p.max_drawdown_3yr is not None else "N/A"
                lines.append(f"       {nav_str} | CAGR: 1Y={cagr1_str}, 3Y={cagr3_str}, 5Y={cagr5_str}")
                lines.append(f"       Sharpe(3Y): {sharpe_str} | Max Drawdown(3Y): {maxdd_str}")
                lines.append(f"       SIP: {p.sip_action} | Target Allocation: {p.allocation_pct:.1f}%")

    # Exit Alerts
    exits = get_exit_alerts(signals)
    if exits:
        lines.append(f"\n  EXIT ALERTS")
        lines.append(f"  {'─'*85}")
        for e in exits:
            nav_str = f"NAV: Rs {e.current_nav:,.2f}" if e.current_nav else ""
            lines.append(f"    [EXIT] {e.name[:55]}  {nav_str}")
            lines.append(f"           Reason: {e.reason}")

    # Anti-Panic Holds
    anti_panic = get_anti_panic_holds(signals)
    if anti_panic:
        lines.append(f"\n  ANTI-PANIC HOLDS (Prashant Jain principle)")
        lines.append(f"  {'─'*85}")
        for h in anti_panic:
            lines.append(f"    [HOLD] {h.name[:55]}")
            lines.append(f"           {h.reason}")

    # All signals summary
    lines.append(f"\n  ALL FUND SIGNALS SUMMARY")
    lines.append(f"  {'─'*85}")
    lines.append(f"  {'Signal':<20} {'Count':>6}")
    signal_counts = {}
    for s in signals:
        signal_counts[s.signal] = signal_counts.get(s.signal, 0) + 1
    for sig_name, count in sorted(signal_counts.items()):
        lines.append(f"  {sig_name:<20} {count:>6}")

    # Portfolio-level SIP recommendation
    lines.append(f"\n  PORTFOLIO SIP RECOMMENDATION")
    lines.append(f"  {'─'*85}")
    lines.append(f"  Action: {regime.sip_action}")
    lines.append(f"  Multiplier: {regime.sip_multiplier:.2f}x")
    lines.append(f"  If your base monthly SIP is Rs 10,000:")
    lines.append(f"    -> Invest Rs {10000 * regime.sip_multiplier:,.0f} this month")
    lines.append(f"")
    lines.append(f"  LUMP SUM: {regime.lumpsum_signal}")
    lines.append(f"{'='*90}")

    return "\n".join(lines)
