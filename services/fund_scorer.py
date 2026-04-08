"""
Fund Scoring Engine — Scores mutual funds on a 0-100 scale.

Multi-factor model inspired by:
- Jhunjhunwala (GARP) — Growth at Reasonable Price (returns vs cost)
- Rajeev Thakkar (PPFAS) — Quality + Consistency
- Prashant Jain — Contrarian resilience through cycles
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


def percentile_rank(value: float, series: pd.Series) -> float:
    """Compute percentile rank of value within series (0-100)."""
    if series.empty or pd.isna(value):
        return 50.0
    valid = series.dropna()
    if len(valid) == 0:
        return 50.0
    rank = (valid < value).sum() / len(valid) * 100
    return min(100, max(0, rank))


def score_returns(fund: dict, peers: pd.DataFrame) -> float:
    """
    Score returns: weighted combination of 1yr, 3yr, 5yr CAGR.
    Weight: 1yr=20%, 3yr=50%, 5yr=30% (3yr most important for fund evaluation).
    Returns 0-100.
    """
    scores = []
    weights = []

    if fund.get("cagr_1yr") is not None and "cagr_1yr" in peers.columns:
        s = percentile_rank(fund["cagr_1yr"], peers["cagr_1yr"])
        scores.append(s)
        weights.append(0.20)

    if fund.get("cagr_3yr") is not None and "cagr_3yr" in peers.columns:
        s = percentile_rank(fund["cagr_3yr"], peers["cagr_3yr"])
        scores.append(s)
        weights.append(0.50)

    if fund.get("cagr_5yr") is not None and "cagr_5yr" in peers.columns:
        s = percentile_rank(fund["cagr_5yr"], peers["cagr_5yr"])
        scores.append(s)
        weights.append(0.30)

    if not scores:
        return 50.0

    total_weight = sum(weights)
    return sum(s * w for s, w in zip(scores, weights)) / total_weight


def score_risk_adjusted(fund: dict, peers: pd.DataFrame) -> float:
    """
    Score risk-adjusted returns: Sharpe ratio (3yr primary, 1yr secondary).
    Returns 0-100.
    """
    scores = []
    weights = []

    if fund.get("sharpe_3yr") is not None and "sharpe_3yr" in peers.columns:
        s = percentile_rank(fund["sharpe_3yr"], peers["sharpe_3yr"])
        scores.append(s)
        weights.append(0.60)

    if fund.get("sharpe_1yr") is not None and "sharpe_1yr" in peers.columns:
        s = percentile_rank(fund["sharpe_1yr"], peers["sharpe_1yr"])
        scores.append(s)
        weights.append(0.25)

    if fund.get("sortino_1yr") is not None and "sortino_1yr" in peers.columns:
        s = percentile_rank(fund["sortino_1yr"], peers["sortino_1yr"])
        scores.append(s)
        weights.append(0.15)

    if not scores:
        return 50.0

    total_weight = sum(weights)
    return sum(s * w for s, w in zip(scores, weights)) / total_weight


def score_consistency(fund: dict, peers: pd.DataFrame) -> float:
    """
    Score rolling return consistency.
    Higher % of rolling 1yr periods beating zero = more consistent.
    Returns 0-100.
    """
    consistency = fund.get("rolling_return_consistency", 0)
    if consistency is None:
        return 50.0

    if consistency >= 90:
        return 100
    elif consistency >= 80:
        return 85
    elif consistency >= 70:
        return 70
    elif consistency >= 60:
        return 55
    elif consistency >= 50:
        return 40
    elif consistency >= 40:
        return 25
    else:
        return 10


def score_drawdown(fund: dict, peers: pd.DataFrame) -> float:
    """
    Score drawdown resilience: lower max drawdown is better.
    Uses 3yr max drawdown vs category peers.
    Returns 0-100 (inverted — lower drawdown = higher score).
    """
    dd = fund.get("max_drawdown_3yr")
    if dd is None or "max_drawdown_3yr" not in peers.columns:
        return 50.0

    # Invert: lower drawdown = higher score
    valid = peers["max_drawdown_3yr"].dropna()
    if valid.empty:
        return 50.0

    worst_dd = valid.min()  # Most negative
    best_dd = valid.max()  # Least negative (closest to 0)

    if worst_dd == best_dd:
        return 50.0

    # Normalize: best_dd -> 100, worst_dd -> 0
    score = (dd - worst_dd) / (best_dd - worst_dd) * 100
    return max(0, min(100, score))


def score_cost(fund: dict, peers: pd.DataFrame) -> float:
    """
    Score cost efficiency.
    Since we use Direct plans, expense ratios are already low.
    We approximate by penalizing higher volatility as a proxy for hidden costs/turnover.
    Returns 0-100.
    """
    vol = fund.get("volatility_1yr")
    if vol is None or "volatility_1yr" not in peers.columns:
        return 50.0

    valid = peers["volatility_1yr"].dropna()
    if valid.empty:
        return 50.0

    # Lower volatility = higher score (inverse percentile)
    rank = 100 - percentile_rank(vol, valid)
    return max(0, min(100, rank))


def compute_fund_score(fund: dict, peers: pd.DataFrame) -> dict:
    """
    Compute composite fund score (0-100) using weighted multi-factor model.

    Returns dict with component scores and total.
    """
    returns_s = score_returns(fund, peers)
    risk_adj_s = score_risk_adjusted(fund, peers)
    consistency_s = score_consistency(fund, peers)
    drawdown_s = score_drawdown(fund, peers)
    cost_s = score_cost(fund, peers)

    w = config.SCORE_WEIGHTS
    total = (
        returns_s * w["returns"] +
        risk_adj_s * w["risk_adj"] +
        consistency_s * w["consistency"] +
        drawdown_s * w["drawdown"] +
        cost_s * w["cost"]
    )

    # Determine rating
    if total >= config.SCORE_THRESHOLDS["ELITE"]:
        rating = "ELITE"
    elif total >= config.SCORE_THRESHOLDS["GOOD"]:
        rating = "GOOD"
    elif total >= config.SCORE_THRESHOLDS["AVERAGE"]:
        rating = "AVERAGE"
    elif total >= config.SCORE_THRESHOLDS["BELOW_AVERAGE"]:
        rating = "BELOW_AVERAGE"
    else:
        rating = "POOR"

    return {
        "total_score": round(total, 1),
        "rating": rating,
        "returns_score": round(returns_s, 1),
        "risk_adj_score": round(risk_adj_s, 1),
        "consistency_score": round(consistency_s, 1),
        "drawdown_score": round(drawdown_s, 1),
        "cost_score": round(cost_s, 1),
    }


def score_all_funds(all_fund_metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Score all funds within their category peer groups.
    Returns DataFrame with scores appended.
    """
    results = []

    for category in all_fund_metrics["category"].unique():
        cat_funds = all_fund_metrics[all_fund_metrics["category"] == category].copy()

        if cat_funds.empty:
            continue

        for _, fund_row in cat_funds.iterrows():
            fund_dict = fund_row.to_dict()

            error_val = fund_dict.get("error")
            has_error = error_val is not None and not (isinstance(error_val, float) and np.isnan(error_val)) and error_val != ""
            if has_error:
                fund_dict.update({
                    "total_score": 0, "rating": "ERROR",
                    "returns_score": 0, "risk_adj_score": 0,
                    "consistency_score": 0, "drawdown_score": 0, "cost_score": 0,
                })
                results.append(fund_dict)
                continue

            scores = compute_fund_score(fund_dict, cat_funds)
            fund_dict.update(scores)
            results.append(fund_dict)

    result_df = pd.DataFrame(results)

    if not result_df.empty and "total_score" in result_df.columns:
        result_df = result_df.sort_values("total_score", ascending=False)

    return result_df


def format_fund_scores(scored_df: pd.DataFrame) -> str:
    """Format fund scores as terminal-friendly table."""
    lines = []
    lines.append(f"\n{'='*90}")
    lines.append(f"  FUND SCORES & RANKINGS")
    lines.append(f"{'='*90}")

    for category in ["large_cap", "mid_cap", "small_cap", "flexi_cap", "hybrid_baf", "debt_short"]:
        cat_funds = scored_df[scored_df["category"] == category]
        if cat_funds.empty:
            continue

        cat_label = category.replace("_", " ").title()
        lines.append(f"\n  --- {cat_label} ---")
        lines.append(f"  {'Rank':<5} {'Fund Name':<45} {'NAV':>10} {'Score':>6} {'Rating':<12} {'CAGR 1Y':>8} {'CAGR 3Y':>8} {'Sharpe':>7} {'MaxDD':>7}")
        lines.append(f"  {'─'*115}")

        for rank, (_, fund) in enumerate(cat_funds.iterrows(), 1):
            name = str(fund.get("name", "Unknown"))[:43]
            nav = fund.get("current_nav")
            score = fund.get("total_score", 0)
            rating = fund.get("rating", "N/A")
            cagr1 = fund.get("cagr_1yr")
            cagr3 = fund.get("cagr_3yr")
            sharpe = fund.get("sharpe_3yr")
            maxdd = fund.get("max_drawdown_3yr")

            nav_s = f"{nav:>9.2f}" if nav is not None else "      N/A"
            cagr1_s = f"{cagr1:>7.1f}%" if cagr1 is not None else "    N/A"
            cagr3_s = f"{cagr3:>7.1f}%" if cagr3 is not None else "    N/A"
            sharpe_s = f"{sharpe:>6.2f}" if sharpe is not None else "   N/A"
            maxdd_s = f"{maxdd:>6.1f}%" if maxdd is not None else "   N/A"

            lines.append(f"  {rank:<5} {name:<45} {nav_s} {score:>5.1f}  {rating:<12} {cagr1_s} {cagr3_s} {sharpe_s} {maxdd_s}")

    lines.append(f"\n{'='*90}")
    return "\n".join(lines)
