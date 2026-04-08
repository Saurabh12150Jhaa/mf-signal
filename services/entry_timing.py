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

    # Debt funds need completely different analysis — equity TA is meaningless
    if category in ("debt_short",):
        return _analyze_debt_entry(result, nav_df, peer_returns_1y)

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


# ---------------------------------------------------------------------------
# Debt-specific entry timing analysis
# ---------------------------------------------------------------------------

def _analyze_debt_entry(result: EntryTimingResult, nav_df: pd.DataFrame,
                         peer_returns_1y=None) -> EntryTimingResult:
    """
    Entry timing for debt/short-duration funds.

    Debt funds have near-linear NAV growth, so equity-style TA (200-DMA,
    drawdown from peak, momentum reversals) is meaningless. Instead we
    evaluate:

    1. Yield consistency — how stable are rolling returns?
    2. Credit quality proxy — any significant NAV drops (credit events)?
    3. Current yield attractiveness — recent annualized yield vs history
    4. Peer comparison — is this fund better than its category peers?

    For well-managed short-term debt funds, entry timing barely matters —
    the real question is "which fund", not "when to enter". Signals:
      PARK HERE (score >= 60): Fund is delivering well, consistent, safe
      GOOD ENTRY (score >= 45): Decent, can park money
      REVIEW (score < 45): Potential credit/quality concerns
    """
    current_nav = result.current_nav

    # ── Basic returns ──
    def _pct_return(days):
        if len(nav_df) > days:
            old = nav_df["nav"].iloc[-days]
            return round((current_nav / old - 1) * 100, 2) if old > 0 else 0.0
        return 0.0

    result.return_1m = _pct_return(21)
    result.return_3m = _pct_return(63)
    result.return_6m = _pct_return(126)
    result.return_1y = _pct_return(252)

    # ── 52-week range (informational, not scored like equity) ──
    if len(nav_df) >= 252:
        recent_252 = nav_df["nav"].iloc[-252:]
        result.high_52w = round(recent_252.max(), 2)
        result.low_52w = round(recent_252.min(), 2)
        result.drawdown_from_52w_high = round(
            (current_nav / result.high_52w - 1) * 100, 2
        )

    # ── Moving averages (informational only) ──
    if len(nav_df) >= 50:
        result.dma_50 = round(nav_df["nav"].rolling(50).mean().iloc[-1], 2)
        result.pct_vs_50dma = round((current_nav / result.dma_50 - 1) * 100, 2)
    if len(nav_df) >= 200:
        result.dma_200 = round(nav_df["nav"].rolling(200).mean().iloc[-1], 2)
        result.pct_vs_200dma = round((current_nav / result.dma_200 - 1) * 100, 2)

    # ── Peer relative strength ──
    if peer_returns_1y is not None and not peer_returns_1y.empty and result.return_1y != 0:
        rank = (peer_returns_1y < result.return_1y).sum() / len(peer_returns_1y) * 100
        result.relative_strength_vs_peers = round(rank, 1)

    # ══════════════════════════════════════════════════════════════
    # DEBT-SPECIFIC SCORING
    # ══════════════════════════════════════════════════════════════

    # 1. Yield Consistency Score (0-100)
    #    Compare annualized yield across different windows.
    #    If 1M, 3M, 6M yields are all close to 1Y yield → very consistent.
    yield_score = 50.0
    ann_yields = {}
    if result.return_1m != 0:
        ann_yields["1m"] = result.return_1m * 12
    if result.return_3m != 0:
        ann_yields["3m"] = result.return_3m * 4
    if result.return_6m != 0:
        ann_yields["6m"] = result.return_6m * 2
    if result.return_1y != 0:
        ann_yields["1y"] = result.return_1y

    if len(ann_yields) >= 3:
        values = list(ann_yields.values())
        mean_yield = np.mean(values)
        spread = max(values) - min(values)
        # Tight spread = consistent. Debt funds should have < 2% spread.
        if spread < 1.0:
            yield_score = 85
        elif spread < 2.0:
            yield_score = 70
        elif spread < 3.0:
            yield_score = 55
        elif spread < 5.0:
            yield_score = 35
        else:
            yield_score = 20  # High spread = volatile/unreliable

        # Bonus for decent absolute yield
        if mean_yield > 7.5:
            yield_score = min(100, yield_score + 10)
        elif mean_yield > 6.0:
            yield_score = min(100, yield_score + 5)
        elif mean_yield < 4.0:
            yield_score = max(0, yield_score - 10)

    result.valuation_score = max(0, min(100, yield_score))

    # 2. Credit Quality Score (0-100)
    #    For debt funds, ANY significant NAV drop is a red flag (credit event).
    #    Max daily drawdown in last 1Y and max rolling 1-week loss.
    credit_score = 70.0  # Assume good quality by default

    if len(nav_df) >= 252:
        daily_returns = nav_df["nav"].pct_change().iloc[-252:]
        worst_day = daily_returns.min() * 100 if not daily_returns.empty else 0
        weekly_returns = nav_df["nav"].pct_change(5).iloc[-252:]
        worst_week = weekly_returns.min() * 100 if not weekly_returns.empty else 0

        # Any single-day loss > 0.5% in a short-term debt fund is a concern
        if worst_day < -1.0:
            credit_score = 15   # Major credit event
            result.reasons.append(f"WARNING: worst single-day loss of {worst_day:.2f}% in past year — possible credit event")
        elif worst_day < -0.5:
            credit_score = 35
            result.reasons.append(f"Caution: worst single-day loss of {worst_day:.2f}% — above normal for debt")
        elif worst_day < -0.2:
            credit_score = 55
        else:
            credit_score = 80  # Very stable
            result.reasons.append("Excellent credit stability — no significant daily losses")

        # Additional penalty for bad weeks
        if worst_week < -1.0:
            credit_score = max(10, credit_score - 20)

    result.momentum_score = max(0, min(100, credit_score))

    # 3. Trend Score (0-100)
    #    For debt: is yield improving, stable, or declining?
    #    Also consider peer ranking.
    trend_score = 50.0

    # Compare recent yield vs longer-term yield
    if result.return_3m != 0 and result.return_1y != 0:
        recent_ann = result.return_3m * 4
        long_ann = result.return_1y
        if recent_ann > long_ann + 0.5:
            trend_score += 15  # Yield improving
            result.reasons.append(f"Yield improving: recent {recent_ann:.1f}% ann. vs 1Y {long_ann:.1f}%")
        elif recent_ann < long_ann - 1.0:
            trend_score -= 10  # Yield declining
            result.reasons.append(f"Yield declining: recent {recent_ann:.1f}% ann. vs 1Y {long_ann:.1f}%")
        else:
            result.reasons.append(f"Yield stable at ~{long_ann:.1f}% annualized")

    if result.relative_strength_vs_peers > 60:
        trend_score += 15
        result.reasons.append("Outperforming peers in category")
    elif result.relative_strength_vs_peers < 40 and result.relative_strength_vs_peers > 0:
        trend_score -= 10
        result.reasons.append("Underperforming peers — consider alternatives")

    # Absolute 1Y return check for debt
    if result.return_1y > 7.5:
        trend_score += 10
    elif result.return_1y > 6.0:
        trend_score += 5
    elif result.return_1y < 4.0 and result.return_1y != 0:
        trend_score -= 15

    result.trend_score = max(0, min(100, trend_score))

    # ── Composite Entry Score ──
    # For debt: Credit quality matters most (40%), then yield (35%), then trend (25%)
    result.entry_score = round(
        result.momentum_score * 0.40 +   # credit quality
        result.valuation_score * 0.35 +   # yield consistency
        result.trend_score * 0.25,        # trend/peer strength
        1
    )

    # ── Entry Signal (debt-specific labels) ──
    if result.entry_score >= 60:
        result.entry_signal = "PARK HERE"
    elif result.entry_score >= 45:
        result.entry_signal = "GOOD ENTRY"
    else:
        result.entry_signal = "REVIEW"

    # Add context for debt
    if not result.reasons:
        result.reasons.append("Short-term debt fund — entry timing matters less than fund quality")

    result.reasons.append(
        f"Debt scoring: Credit Quality={result.momentum_score:.0f}, "
        f"Yield Consistency={result.valuation_score:.0f}, "
        f"Trend={result.trend_score:.0f}"
    )

    return result
