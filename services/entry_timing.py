"""
Entry Timing Analyzer — Per-fund entry/exit timing signals.

Computes fund-level indicators to help investors decide:
- Is NOW a good time to enter this fund?
- Should I wait for a better entry?
- Should I skip this fund and look at alternatives?

Indicators:
1. NAV vs 50-DMA & 200-DMA (trend position)
2. Distance from 52-week high (drawdown = opportunity)
3. Short-term momentum (1M, 3M returns)
4. Relative strength vs category peers
5. Composite Entry Score (0-100, higher = better entry)
6. Entry Signal: STRONG BUY / BUY / WAIT / AVOID
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


@dataclass
class EntryTimingResult:
    """Per-fund entry timing analysis result."""
    fund_name: str
    scheme_code: int
    category: str

    # Current state
    current_nav: float = 0.0
    nav_date: str = ""

    # Moving averages
    dma_50: float = 0.0
    dma_200: float = 0.0
    pct_vs_50dma: float = 0.0   # +ve = above, -ve = below
    pct_vs_200dma: float = 0.0

    # Drawdown from peak
    high_52w: float = 0.0
    low_52w: float = 0.0
    drawdown_from_52w_high: float = 0.0  # always <=0

    # Momentum
    return_1m: float = 0.0
    return_3m: float = 0.0
    return_6m: float = 0.0
    return_1y: float = 0.0

    # Relative strength
    relative_strength_vs_peers: float = 0.0  # percentile 0-100

    # Composite
    entry_score: float = 0.0   # 0-100, higher = better entry point
    entry_signal: str = "WAIT"  # STRONG BUY / BUY / WAIT / AVOID

    # Sub-scores
    valuation_score: float = 0.0   # DMA + drawdown based
    momentum_score: float = 0.0    # contrarian: negative momentum = higher score
    trend_score: float = 0.0       # trend alignment

    # Reasoning
    reasons: list = field(default_factory=list)


def analyze_entry_timing(nav_df: pd.DataFrame, fund_name: str = "",
                          scheme_code: int = 0, category: str = "",
                          peer_returns_1y: Optional[pd.Series] = None) -> EntryTimingResult:
    """
    Analyze entry timing for a single fund.

    Args:
        nav_df: NAV history DataFrame (DatetimeIndex, 'nav' column)
        fund_name: fund display name
        scheme_code: MFAPI scheme code
        category: fund category
        peer_returns_1y: Series of 1Y returns for all peers in category (for relative strength)

    Returns:
        EntryTimingResult with all indicators computed
    """
    result = EntryTimingResult(
        fund_name=fund_name, scheme_code=scheme_code, category=category
    )

    if nav_df.empty or len(nav_df) < 30:
        result.entry_signal = "NO DATA"
        result.reasons.append("Insufficient NAV history")
        return result

    current_nav = nav_df["nav"].iloc[-1]
    result.current_nav = round(current_nav, 2)
    result.nav_date = nav_df.index[-1].strftime("%Y-%m-%d")

    # ── Moving Averages ──
    if len(nav_df) >= 50:
        result.dma_50 = round(nav_df["nav"].rolling(50).mean().iloc[-1], 2)
        result.pct_vs_50dma = round((current_nav / result.dma_50 - 1) * 100, 2)

    if len(nav_df) >= 200:
        result.dma_200 = round(nav_df["nav"].rolling(200).mean().iloc[-1], 2)
        result.pct_vs_200dma = round((current_nav / result.dma_200 - 1) * 100, 2)

    # ── 52-week high/low & drawdown ──
    if len(nav_df) >= 252:
        recent_252 = nav_df["nav"].iloc[-252:]
        result.high_52w = round(recent_252.max(), 2)
        result.low_52w = round(recent_252.min(), 2)
        result.drawdown_from_52w_high = round(
            (current_nav / result.high_52w - 1) * 100, 2
        )

    # ── Momentum (returns) ──
    def _pct_return(days):
        if len(nav_df) > days:
            old = nav_df["nav"].iloc[-days]
            return round((current_nav / old - 1) * 100, 2) if old > 0 else 0.0
        return 0.0

    result.return_1m = _pct_return(21)
    result.return_3m = _pct_return(63)
    result.return_6m = _pct_return(126)
    result.return_1y = _pct_return(252)

    # ── Relative Strength vs Peers ──
    if peer_returns_1y is not None and not peer_returns_1y.empty and result.return_1y != 0:
        rank = (peer_returns_1y < result.return_1y).sum() / len(peer_returns_1y) * 100
        result.relative_strength_vs_peers = round(rank, 1)

    # ── Compute Sub-Scores ──

    # Valuation Score (0-100): based on how far below DMA and from peak
    # Below 200-DMA and deep drawdown = high valuation score (good entry)
    val_score = 50.0  # neutral
    if result.dma_200 > 0:
        if result.pct_vs_200dma < -10:
            val_score += 30
        elif result.pct_vs_200dma < -5:
            val_score += 20
        elif result.pct_vs_200dma < 0:
            val_score += 10
        elif result.pct_vs_200dma > 10:
            val_score -= 20
        elif result.pct_vs_200dma > 5:
            val_score -= 10

    if result.drawdown_from_52w_high < -20:
        val_score += 20
    elif result.drawdown_from_52w_high < -10:
        val_score += 10
    elif result.drawdown_from_52w_high < -5:
        val_score += 5
    elif result.drawdown_from_52w_high > -2:
        val_score -= 10  # near peak = expensive entry

    result.valuation_score = max(0, min(100, val_score))

    # Momentum Score (0-100): contrarian — negative short-term momentum = better entry
    # (for SIP investors, buying on dips is advantageous)
    mom_score = 50.0
    if result.return_1m < -5:
        mom_score += 25
    elif result.return_1m < -2:
        mom_score += 15
    elif result.return_1m < 0:
        mom_score += 5
    elif result.return_1m > 5:
        mom_score -= 15
    elif result.return_1m > 2:
        mom_score -= 5

    if result.return_3m < -10:
        mom_score += 15
    elif result.return_3m < -5:
        mom_score += 10
    elif result.return_3m > 10:
        mom_score -= 10

    result.momentum_score = max(0, min(100, mom_score))

    # Trend Score (0-100): long-term health — above 200-DMA with positive 1Y return
    trend_score = 50.0
    if result.return_1y > 15:
        trend_score += 20
    elif result.return_1y > 5:
        trend_score += 10
    elif result.return_1y < -10:
        trend_score -= 15
    elif result.return_1y < 0:
        trend_score -= 5

    if result.dma_50 > 0 and result.dma_200 > 0:
        if result.dma_50 > result.dma_200:  # golden cross
            trend_score += 10
        else:  # death cross
            trend_score -= 5

    if result.relative_strength_vs_peers > 70:
        trend_score += 10
    elif result.relative_strength_vs_peers < 30:
        trend_score -= 10

    result.trend_score = max(0, min(100, trend_score))

    # ── Composite Entry Score ──
    # Weights: Valuation 40%, Momentum 30%, Trend 30%
    result.entry_score = round(
        result.valuation_score * 0.40 +
        result.momentum_score * 0.30 +
        result.trend_score * 0.30,
        1
    )

    # ── Entry Signal ──
    if result.entry_score >= 70:
        result.entry_signal = "STRONG BUY"
    elif result.entry_score >= 55:
        result.entry_signal = "BUY"
    elif result.entry_score >= 40:
        result.entry_signal = "WAIT"
    else:
        result.entry_signal = "AVOID"

    # ── Reasons ──
    if result.pct_vs_200dma < -5:
        result.reasons.append(f"Trading {abs(result.pct_vs_200dma):.1f}% below 200-DMA — discounted entry")
    elif result.pct_vs_200dma > 5:
        result.reasons.append(f"Trading {result.pct_vs_200dma:.1f}% above 200-DMA — stretched")

    if result.drawdown_from_52w_high < -15:
        result.reasons.append(f"{abs(result.drawdown_from_52w_high):.1f}% off 52-week high — deep value entry")
    elif result.drawdown_from_52w_high < -5:
        result.reasons.append(f"{abs(result.drawdown_from_52w_high):.1f}% off 52-week high — moderate correction")
    elif result.drawdown_from_52w_high > -2:
        result.reasons.append("Near 52-week high — limited upside in near term")

    if result.return_1m < -5:
        result.reasons.append(f"1M return {result.return_1m:+.1f}% — sharp recent dip (contrarian opportunity)")
    elif result.return_1m > 5:
        result.reasons.append(f"1M return {result.return_1m:+.1f}% — strong short-term rally (may cool off)")

    if result.return_1y > 20:
        result.reasons.append(f"1Y return {result.return_1y:+.1f}% — strong long-term trend")
    elif result.return_1y < 0:
        result.reasons.append(f"1Y return {result.return_1y:+.1f}% — underperforming, review fundamentals")

    if result.relative_strength_vs_peers > 75:
        result.reasons.append("Top quartile in category — strong relative performance")
    elif result.relative_strength_vs_peers < 25:
        result.reasons.append("Bottom quartile in category — consider peer alternatives")

    if not result.reasons:
        result.reasons.append("Neutral conditions — SIP as normal")

    return result


def analyze_all_funds_entry(nav_data: dict) -> list:
    """
    Analyze entry timing for all funds across all categories.

    Args:
        nav_data: {category: {fund_name: nav_df, ...}, ...}

    Returns:
        List of EntryTimingResult, sorted by entry_score descending.
    """
    results = []

    for category, funds in nav_data.items():
        # Compute peer 1Y returns for relative strength
        peer_1y_returns = {}
        for fund_name, nav_df in funds.items():
            if len(nav_df) >= 252:
                r1y = (nav_df["nav"].iloc[-1] / nav_df["nav"].iloc[-252] - 1) * 100
                peer_1y_returns[fund_name] = r1y
        peer_series = pd.Series(peer_1y_returns) if peer_1y_returns else None

        # Find scheme code for each fund
        code_map = {}
        for f in config.FUND_UNIVERSE.get(category, []):
            code_map[f["name"]] = f["code"]

        for fund_name, nav_df in funds.items():
            code = code_map.get(fund_name, 0)
            result = analyze_entry_timing(
                nav_df, fund_name=fund_name, scheme_code=code,
                category=category, peer_returns_1y=peer_series
            )
            results.append(result)

    results.sort(key=lambda r: r.entry_score, reverse=True)
    return results


def get_entry_summary(results: list) -> dict:
    """Summarize entry timing results."""
    if not results:
        return {}

    strong_buy = [r for r in results if r.entry_signal == "STRONG BUY"]
    buy = [r for r in results if r.entry_signal == "BUY"]
    wait = [r for r in results if r.entry_signal == "WAIT"]
    avoid = [r for r in results if r.entry_signal == "AVOID"]

    return {
        "total": len(results),
        "strong_buy": len(strong_buy),
        "buy": len(buy),
        "wait": len(wait),
        "avoid": len(avoid),
        "top_entries": strong_buy[:5] + buy[:5],
        "avg_entry_score": round(np.mean([r.entry_score for r in results]), 1),
        "best_category": _best_category(results),
    }


def _best_category(results: list) -> str:
    """Find category with highest average entry score."""
    cat_scores = {}
    for r in results:
        cat_scores.setdefault(r.category, []).append(r.entry_score)
    if not cat_scores:
        return ""
    best = max(cat_scores.items(), key=lambda x: np.mean(x[1]))
    return best[0].replace("_", " ").title()
