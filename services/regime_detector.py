"""
Market Regime Detector — The Brain of MF-SIGNAL.

Combines multiple signals to determine current market regime and
recommended asset allocation. Inspired by:
- S Naren (ICICI Pru BAF) — PE-based dynamic allocation
- Nilesh Shah (Kotak) — PE band framework
- Prashant Jain — Contrarian cycle investing
- Balanced Advantage Fund models used by top Indian AMCs
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


@dataclass
class MarketRegime:
    """Complete market regime assessment."""
    # Raw inputs
    nifty_pe: float = 0.0
    india_vix: float = 0.0
    trend: str = "SIDEWAYS"
    pct_above_200dma: float = 0.0
    usdinr_3m_chg_pct: float = 0.0
    crude_3m_chg_pct: float = 0.0
    drawdown_from_52w_high: float = 0.0

    # Derived zones
    pe_zone: str = ""
    pe_zone_label: str = ""
    vix_regime: str = ""
    vix_regime_label: str = ""

    # Macro score
    macro_score: float = 0.0
    macro_details: dict = field(default_factory=dict)

    # Target allocation
    equity_pct: float = 0.0
    debt_pct: float = 0.0
    gold_pct: float = 10.0

    # Equity sub-allocation
    large_cap_pct: float = 0.0
    mid_cap_pct: float = 0.0
    small_cap_pct: float = 0.0

    # SIP signal
    sip_multiplier: float = 1.0
    sip_action: str = "NORMAL"

    # Lump sum signal
    lumpsum_signal: str = "STAGGER"
    lumpsum_deploy_pct: float = 0.0

    # Overall sentiment
    overall_sentiment: str = ""
    confidence: float = 0.0


def classify_pe_zone(pe: float) -> tuple[str, str]:
    """Classify Nifty PE into valuation zone."""
    for zone_name, band in config.PE_BANDS.items():
        if band["min"] <= pe < band["max"]:
            return zone_name, band["label"]
    return "FAIR_UPPER", "Fair Value (Upper)"


def classify_vix_regime(vix: float) -> tuple[str, str]:
    """Classify India VIX into volatility regime."""
    for regime_name, band in config.VIX_REGIMES.items():
        if band["min"] <= vix < band["max"]:
            return regime_name, band["label"]
    return "NORMAL", "Normal"


def compute_macro_score(snapshot: dict) -> tuple[float, dict]:
    """
    Compute macro overlay score from -2 to +2.

    Factors (each -1 to +1):
    1. USD/INR trend (stable/appreciating = bullish)
    2. Crude oil trend (low/declining = bullish)
    3. VIX contrarian (high VIX = opportunity, low VIX = caution)
    4. FII sentiment (based on market trend as proxy)
    5. Drawdown opportunity (bigger drawdown = more opportunity)
    """
    details = {}
    score = 0.0

    # 1. USD/INR trend
    usdinr_chg = snapshot.get("usdinr_3m_chg_pct", 0)
    if usdinr_chg < -1:
        s = 1.0
        details["usdinr"] = f"INR appreciating ({usdinr_chg:+.1f}%) -> Bullish"
    elif usdinr_chg < 1:
        s = 0.5
        details["usdinr"] = f"INR stable ({usdinr_chg:+.1f}%) -> Mildly Bullish"
    elif usdinr_chg < 3:
        s = -0.5
        details["usdinr"] = f"INR weakening ({usdinr_chg:+.1f}%) -> Mildly Bearish"
    else:
        s = -1.0
        details["usdinr"] = f"INR depreciating ({usdinr_chg:+.1f}%) -> Bearish"
    score += s

    # 2. Crude oil trend
    crude = snapshot.get("crude_oil", 75)
    crude_chg = snapshot.get("crude_3m_chg_pct", 0)
    if crude < 65:
        s = 1.0
        details["crude"] = f"Crude low (${crude:.0f}) -> Bullish"
    elif crude < 80 and crude_chg <= 0:
        s = 0.5
        details["crude"] = f"Crude moderate (${crude:.0f}, {crude_chg:+.1f}%) -> Mildly Bullish"
    elif crude < 90:
        s = -0.5
        details["crude"] = f"Crude elevated (${crude:.0f}) -> Mildly Bearish"
    else:
        s = -1.0
        details["crude"] = f"Crude high (${crude:.0f}) -> Bearish"
    score += s

    # 3. VIX contrarian signal
    vix = snapshot.get("india_vix", 15)
    if vix > 25:
        s = 1.0
        details["vix_contrarian"] = f"VIX high ({vix:.1f}) -> Opportunity (buy fear)"
    elif vix > 18:
        s = 0.5
        details["vix_contrarian"] = f"VIX elevated ({vix:.1f}) -> Mildly bullish (some fear)"
    elif vix > 13:
        s = 0.0
        details["vix_contrarian"] = f"VIX normal ({vix:.1f}) -> Neutral"
    else:
        s = -0.5
        details["vix_contrarian"] = f"VIX low ({vix:.1f}) -> Complacency caution"
    score += s

    # 4. Trend as proxy for market sentiment
    trend = snapshot.get("trend", "SIDEWAYS")
    if trend == "BULL":
        s = 0.5
        details["trend_sentiment"] = "Uptrend -> Momentum positive"
    elif trend == "BEAR":
        s = -0.5
        details["trend_sentiment"] = "Downtrend -> Momentum negative"
    else:
        s = 0.0
        details["trend_sentiment"] = "Sideways -> Neutral"
    score += s

    # 5. Drawdown opportunity
    dd = abs(snapshot.get("drawdown_from_52w_high", 0))
    if dd > 20:
        s = 1.0
        details["drawdown"] = f"Major drawdown ({dd:.1f}%) -> Strong opportunity"
    elif dd > 10:
        s = 0.5
        details["drawdown"] = f"Significant dip ({dd:.1f}%) -> Opportunity"
    elif dd > 5:
        s = 0.0
        details["drawdown"] = f"Minor correction ({dd:.1f}%) -> Neutral"
    else:
        s = -0.5
        details["drawdown"] = f"Near highs ({dd:.1f}%) -> Caution"
    score += s

    # Normalize to -2 to +2
    normalized = max(-2, min(2, score * 0.8))
    return round(normalized, 2), details


def compute_pe_equity_allocation(pe: float) -> float:
    """
    Continuous PE-to-equity mapping using S Naren's BAF-style formula.
    Returns equity % (20-95).
    """
    equity = max(20, min(95, 130 - 4.5 * pe))
    return round(equity, 1)


def compute_sip_multiplier(pe_zone: str, vix_regime: str) -> tuple[float, str]:
    """Get SIP multiplier and action label."""
    mult = config.SIP_MULTIPLIERS.get((pe_zone, vix_regime), 1.0)

    if mult >= 2.5:
        action = "TURBO SIP"
    elif mult >= 1.75:
        action = "BOOST SIP"
    elif mult >= 1.25:
        action = "INCREASE SIP"
    elif mult >= 0.9:
        action = "NORMAL SIP"
    elif mult >= 0.6:
        action = "REDUCE SIP"
    else:
        action = "MINIMAL SIP"

    return mult, action


def compute_lumpsum_signal(pe: float, vix: float,
                            drawdown: float, macro_score: float) -> tuple[str, float]:
    """
    Determine lump sum deployment signal.
    Returns (signal_name, deploy_pct_of_cash).
    """
    if pe < 16 and vix > 20:
        return "DEPLOY AGGRESSIVELY", 70
    if pe < 16 and drawdown < -15:
        return "DEPLOY AGGRESSIVELY", 60
    if pe < 18 and macro_score > 0:
        return "DEPLOY", 50
    if pe < 18:
        return "DEPLOY MODERATELY", 40
    if pe < 20:
        return "STAGGER (STP over 3 months)", 30
    if pe < 22:
        return "STAGGER (STP over 6 months)", 20
    if pe < 25:
        return "WAIT (park in liquid fund)", 0
    if pe >= 25 and vix < 15:
        return "BOOK PROFITS (redeem 15-25% equity to debt)", -20
    return "WAIT", 0


def detect_regime(snapshot: dict) -> MarketRegime:
    """
    Main entry point: takes market snapshot, returns full MarketRegime.
    """
    regime = MarketRegime()

    # Raw inputs
    regime.nifty_pe = snapshot.get("nifty_pe", 21)
    regime.india_vix = snapshot.get("india_vix", 15)
    regime.trend = snapshot.get("trend", "SIDEWAYS")
    regime.pct_above_200dma = snapshot.get("pct_above_200dma", 0)
    regime.usdinr_3m_chg_pct = snapshot.get("usdinr_3m_chg_pct", 0)
    regime.crude_3m_chg_pct = snapshot.get("crude_3m_chg_pct", 0)
    regime.drawdown_from_52w_high = snapshot.get("drawdown_from_52w_high", 0)

    # Classify zones
    regime.pe_zone, regime.pe_zone_label = classify_pe_zone(regime.nifty_pe)
    regime.vix_regime, regime.vix_regime_label = classify_vix_regime(regime.india_vix)

    # Macro score
    regime.macro_score, regime.macro_details = compute_macro_score(snapshot)

    # Base equity allocation from PE
    base_equity = compute_pe_equity_allocation(regime.nifty_pe)

    # Trend adjustment (+/- 5%)
    if regime.trend == "BULL":
        base_equity += 5
    elif regime.trend == "BEAR":
        base_equity -= 5

    # Macro adjustment (+/- 5%)
    base_equity += regime.macro_score * 2.5

    # Clamp
    regime.equity_pct = round(max(20, min(95, base_equity)), 1)
    regime.gold_pct = 10.0
    regime.debt_pct = round(100 - regime.equity_pct - regime.gold_pct, 1)

    # Equity sub-allocation (Vijay Kedia SMILE adapted)
    sub_alloc = config.EQUITY_SUB_ALLOCATION.get(regime.pe_zone, {"large": 45, "mid": 30, "small": 25})
    regime.large_cap_pct = sub_alloc["large"]
    regime.mid_cap_pct = sub_alloc["mid"]
    regime.small_cap_pct = sub_alloc["small"]

    # SIP signal
    regime.sip_multiplier, regime.sip_action = compute_sip_multiplier(
        regime.pe_zone, regime.vix_regime
    )

    # Lump sum signal
    regime.lumpsum_signal, regime.lumpsum_deploy_pct = compute_lumpsum_signal(
        regime.nifty_pe, regime.india_vix,
        regime.drawdown_from_52w_high, regime.macro_score
    )

    # Overall sentiment
    if regime.equity_pct >= 80:
        regime.overall_sentiment = "VERY BULLISH"
    elif regime.equity_pct >= 65:
        regime.overall_sentiment = "BULLISH"
    elif regime.equity_pct >= 50:
        regime.overall_sentiment = "NEUTRAL"
    elif regime.equity_pct >= 35:
        regime.overall_sentiment = "CAUTIOUS"
    else:
        regime.overall_sentiment = "DEFENSIVE"

    # Confidence (based on signal alignment)
    signals_aligned = 0
    total_signals = 4
    if (regime.pe_zone in ("DEEP_VALUE", "UNDERVALUED") and regime.trend == "BULL"):
        signals_aligned += 1
    elif (regime.pe_zone in ("EXPENSIVE", "BUBBLE") and regime.trend == "BEAR"):
        signals_aligned += 1
    if regime.macro_score > 0 and regime.equity_pct > 60:
        signals_aligned += 1
    elif regime.macro_score < 0 and regime.equity_pct < 50:
        signals_aligned += 1
    if regime.pe_zone not in ("EXPENSIVE", "BUBBLE"):
        signals_aligned += 1
    if regime.vix_regime != "CRISIS" or regime.pe_zone in ("DEEP_VALUE", "UNDERVALUED"):
        signals_aligned += 1
    regime.confidence = round(signals_aligned / total_signals * 100, 0)

    return regime


def format_regime_report(regime: MarketRegime, snapshot: dict) -> str:
    """Format regime as a readable terminal report."""
    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"  MARKET REGIME REPORT — {snapshot.get('date', 'N/A')}")
    lines.append(f"{'='*60}")
    lines.append(f"")
    lines.append(f"  MARKET DATA")
    lines.append(f"  {'Nifty 50':25s}: {snapshot.get('nifty_price', 0):>10,.0f}")
    lines.append(f"  {'Nifty PE (approx)':25s}: {regime.nifty_pe:>10.1f}  [{regime.pe_zone_label}]")
    lines.append(f"  {'200 DMA':25s}: {snapshot.get('nifty_200dma', 0):>10,.0f}  ({regime.pct_above_200dma:+.1f}%)")
    lines.append(f"  {'Trend':25s}: {regime.trend}")
    lines.append(f"  {'India VIX':25s}: {regime.india_vix:>10.1f}  [{regime.vix_regime_label}]")
    lines.append(f"  {'USD/INR':25s}: {snapshot.get('usdinr', 0):>10.2f}  ({regime.usdinr_3m_chg_pct:+.1f}% 3m)")
    lines.append(f"  {'Crude Oil (WTI)':25s}: ${snapshot.get('crude_oil', 0):>9.1f}  ({regime.crude_3m_chg_pct:+.1f}% 3m)")
    lines.append(f"  {'Drawdown from 52w High':25s}: {regime.drawdown_from_52w_high:>9.1f}%")
    lines.append(f"")
    lines.append(f"  MACRO SCORE: {regime.macro_score:+.1f} / 2.0")
    for k, v in regime.macro_details.items():
        lines.append(f"    - {v}")
    lines.append(f"")
    lines.append(f"  {'─'*56}")
    lines.append(f"  OVERALL SENTIMENT: {regime.overall_sentiment} (Confidence: {regime.confidence:.0f}%)")
    lines.append(f"  {'─'*56}")
    lines.append(f"")
    lines.append(f"  TARGET ALLOCATION")
    lines.append(f"  {'Equity':15s}: {regime.equity_pct:5.1f}%")
    lines.append(f"  {'Debt':15s}: {regime.debt_pct:5.1f}%")
    lines.append(f"  {'Gold':15s}: {regime.gold_pct:5.1f}%")
    lines.append(f"")
    lines.append(f"  EQUITY SUB-ALLOCATION")
    lines.append(f"  {'Large Cap':15s}: {regime.large_cap_pct:5.1f}%")
    lines.append(f"  {'Mid Cap':15s}: {regime.mid_cap_pct:5.1f}%")
    lines.append(f"  {'Small Cap':15s}: {regime.small_cap_pct:5.1f}%")
    lines.append(f"")
    lines.append(f"  SIP RECOMMENDATION")
    lines.append(f"  {'Action':15s}: {regime.sip_action}")
    lines.append(f"  {'Multiplier':15s}: {regime.sip_multiplier:.2f}x base amount")
    if regime.sip_multiplier != 1.0:
        lines.append(f"  {'Example':15s}: If base SIP = Rs 10,000 -> invest Rs {10000 * regime.sip_multiplier:,.0f}")
    lines.append(f"")
    lines.append(f"  LUMP SUM SIGNAL: {regime.lumpsum_signal}")
    if regime.lumpsum_deploy_pct > 0:
        lines.append(f"  Deploy {regime.lumpsum_deploy_pct:.0f}% of available cash into equity")
    elif regime.lumpsum_deploy_pct < 0:
        lines.append(f"  Redeem {abs(regime.lumpsum_deploy_pct):.0f}% of equity to debt/liquid fund")
    lines.append(f"{'='*60}")

    return "\n".join(lines)
