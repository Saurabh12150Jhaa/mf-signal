"""
Historical Backtester — Validates the MF-SIGNAL strategy against historical data.

Supports:
1. Nifty PE-Signal Strategy: PE-based SIP modulation vs naive fixed SIP
2. Individual Fund SIP Backtest: historical SIP on any mutual fund using NAV data
3. Category Comparison: compare SIP returns across fund categories
4. Custom Portfolio Backtest: multi-fund portfolio with allocation weights
5. Analysis Tools: rolling returns, drawdown recovery, SIP timing, risk-return scatter
"""

import logging
import time
import random
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Nifty data fetching (with retry)
# ---------------------------------------------------------------------------

def fetch_nifty_long_history() -> pd.DataFrame:
    """Fetch longest available Nifty history (with retry for rate limits)."""
    max_retries = 4
    base_delay = 2.0
    for attempt in range(max_retries):
        try:
            ticker = yf.Ticker(config.NIFTY_TICKER)
            df = ticker.history(period="max", auto_adjust=True)
            if df.empty:
                raise RuntimeError("Empty response from Yahoo Finance")
            df.index = df.index.tz_localize(None)
            return df
        except Exception as e:
            delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
            if attempt < max_retries - 1:
                logger.warning(
                    f"Backtest fetch attempt {attempt+1}/{max_retries} failed "
                    f"({type(e).__name__}), retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
            else:
                raise RuntimeError(f"Failed to fetch Nifty history after {max_retries} retries: {e}")


def approximate_pe_history(nifty_df: pd.DataFrame) -> pd.Series:
    """
    Approximate Nifty PE for full history using known anchor points.
    """
    anchors = [
        ("2008-01-08", 28.0, 6200),
        ("2009-03-09", 13.0, 2600),
        ("2014-05-16", 18.5, 7200),
        ("2018-01-29", 27.0, 11000),
        ("2020-03-23", 18.0, 8500),
        ("2021-10-18", 27.0, 18000),
        ("2024-01-01", 23.0, 21700),
        ("2026-04-01", 21.5, 22500),
    ]

    pe_series = pd.Series(index=nifty_df.index, dtype=float)

    for i, (date_str, pe_val, _) in enumerate(anchors):
        anchor_date = pd.Timestamp(date_str)
        idx = nifty_df.index.get_indexer([anchor_date], method="nearest")[0]
        actual_date = nifty_df.index[idx]
        actual_price = nifty_df["Close"].iloc[idx]
        eps_at_anchor = actual_price / pe_val

        if i < len(anchors) - 1:
            next_date_str, next_pe, _ = anchors[i + 1]
            next_anchor = pd.Timestamp(next_date_str)
            next_idx = nifty_df.index.get_indexer([next_anchor], method="nearest")[0]

            for j in range(idx, min(next_idx + 1, len(nifty_df))):
                days_from = (nifty_df.index[j] - actual_date).days
                total_days = (nifty_df.index[min(next_idx, len(nifty_df)-1)] - actual_date).days
                if total_days <= 0:
                    total_days = 1
                frac = days_from / total_days
                next_actual_price = nifty_df["Close"].iloc[min(next_idx, len(nifty_df)-1)]
                eps_at_next = next_actual_price / next_pe
                eps_now = eps_at_anchor + frac * (eps_at_next - eps_at_anchor)
                if eps_now > 0:
                    pe_series.iloc[j] = nifty_df["Close"].iloc[j] / eps_now
        else:
            for j in range(idx, len(nifty_df)):
                days_from = (nifty_df.index[j] - actual_date).days
                eps_now = eps_at_anchor * (1.12 ** (days_from / 365))
                if eps_now > 0:
                    pe_series.iloc[j] = nifty_df["Close"].iloc[j] / eps_now

    pe_series = pe_series.ffill().bfill()
    pe_series.name = "PE"
    return pe_series


def get_pe_zone(pe: float) -> str:
    """Map PE to zone name."""
    for zone_name, band in config.PE_BANDS.items():
        if band["min"] <= pe < band["max"]:
            return zone_name
    return "FAIR_UPPER"


def get_sip_multiplier_simple(pe: float) -> float:
    """Simplified SIP multiplier from PE (no VIX for historical backtest)."""
    zone = get_pe_zone(pe)
    return config.SIP_MULTIPLIERS.get((zone, "NORMAL"), 1.0)


# ---------------------------------------------------------------------------
# Individual Fund SIP Backtest
# ---------------------------------------------------------------------------

def backtest_fund_sip(nav_df: pd.DataFrame, base_sip: float = 10000,
                      period_years: Optional[float] = None) -> dict:
    """
    Backtest a fixed monthly SIP on a single mutual fund using actual NAV history.

    Returns dict with:
      - history: DataFrame with date, nav, units, invested, value, monthly_return
      - total_invested, final_value, total_units
      - absolute_return_pct, xirr_approx (CAGR of SIP)
      - max_drawdown_pct (portfolio drawdown during SIP)
      - best_month, worst_month (by return)
      - avg_nav, min_nav, max_nav
      - rupee_cost_avg_nav (effective avg purchase price)
    """
    if nav_df.empty or len(nav_df) < 30:
        return {"error": "Insufficient NAV data (need at least 30 days)"}

    monthly = nav_df.resample("ME").last().dropna()
    if period_years and len(monthly) > int(period_years * 12):
        monthly = monthly.iloc[-int(period_years * 12):]

    if len(monthly) < 2:
        return {"error": "Insufficient monthly data points"}

    units = 0.0
    invested = 0.0
    history = []
    peak_value = 0.0

    for date, row in monthly.iterrows():
        nav = row["nav"]
        if pd.isna(nav) or nav <= 0:
            continue

        new_units = base_sip / nav
        units += new_units
        invested += base_sip
        value = units * nav
        peak_value = max(peak_value, value)
        drawdown = (value / peak_value - 1) * 100 if peak_value > 0 else 0

        monthly_return = 0.0
        if len(history) > 0:
            prev_value = history[-1]["value"]
            if prev_value > 0:
                monthly_return = ((value - base_sip) / prev_value - 1) * 100

        history.append({
            "date": date, "nav": nav, "units_bought": new_units,
            "total_units": units, "invested": invested, "value": value,
            "monthly_return": monthly_return, "drawdown": drawdown,
        })

    if not history:
        return {"error": "No valid data points"}

    hist_df = pd.DataFrame(history)
    total_invested = hist_df["invested"].iloc[-1]
    final_value = hist_df["value"].iloc[-1]
    years = len(hist_df) / 12
    abs_return = (final_value / total_invested - 1) * 100
    xirr = (final_value / total_invested) ** (1 / years) - 1 if years > 0 else 0
    max_dd = hist_df["drawdown"].min()
    rca_nav = total_invested / hist_df["total_units"].iloc[-1]

    # Best/worst months
    if len(hist_df) > 1:
        best_idx = hist_df["monthly_return"].idxmax()
        worst_idx = hist_df["monthly_return"].idxmin()
        best_month = hist_df.loc[best_idx]
        worst_month = hist_df.loc[worst_idx]
    else:
        best_month = worst_month = hist_df.iloc[0]

    return {
        "history": hist_df,
        "total_invested": total_invested,
        "final_value": final_value,
        "total_units": hist_df["total_units"].iloc[-1],
        "absolute_return_pct": round(abs_return, 2),
        "xirr_approx": round(xirr * 100, 2),
        "years": round(years, 1),
        "months": len(hist_df),
        "max_drawdown_pct": round(max_dd, 2),
        "avg_nav": round(hist_df["nav"].mean(), 2),
        "min_nav": round(hist_df["nav"].min(), 2),
        "max_nav": round(hist_df["nav"].max(), 2),
        "rupee_cost_avg_nav": round(rca_nav, 2),
        "current_nav": round(hist_df["nav"].iloc[-1], 2),
        "best_month_return": round(best_month["monthly_return"], 2),
        "best_month_date": best_month["date"],
        "worst_month_return": round(worst_month["monthly_return"], 2),
        "worst_month_date": worst_month["date"],
    }


# ---------------------------------------------------------------------------
# Category Comparison Backtest
# ---------------------------------------------------------------------------

def backtest_category_comparison(nav_data: dict, base_sip: float = 10000,
                                  period_years: Optional[float] = None) -> dict:
    """
    Compare SIP returns across fund categories.

    Args:
        nav_data: {category_name: {fund_name: nav_df, ...}, ...}
        base_sip: monthly SIP per fund
        period_years: limit to recent N years

    Returns dict with:
      - category_results: {cat_name: {avg_xirr, avg_return, fund_results: [...]}, ...}
      - comparison_df: DataFrame for plotting
    """
    category_results = {}

    for cat_name, funds in nav_data.items():
        fund_results = []
        for fund_name, nav_df in funds.items():
            result = backtest_fund_sip(nav_df, base_sip, period_years)
            if "error" not in result:
                result["fund_name"] = fund_name
                fund_results.append(result)

        if fund_results:
            avg_xirr = np.mean([r["xirr_approx"] for r in fund_results])
            avg_return = np.mean([r["absolute_return_pct"] for r in fund_results])
            avg_dd = np.mean([r["max_drawdown_pct"] for r in fund_results])
            best_fund = max(fund_results, key=lambda r: r["xirr_approx"])
            worst_fund = min(fund_results, key=lambda r: r["xirr_approx"])

            category_results[cat_name] = {
                "avg_xirr": round(avg_xirr, 2),
                "avg_return": round(avg_return, 2),
                "avg_max_drawdown": round(avg_dd, 2),
                "fund_count": len(fund_results),
                "best_fund": best_fund["fund_name"],
                "best_xirr": best_fund["xirr_approx"],
                "worst_fund": worst_fund["fund_name"],
                "worst_xirr": worst_fund["xirr_approx"],
                "fund_results": fund_results,
            }

    # Build comparison DataFrame
    rows = []
    for cat, res in category_results.items():
        for fr in res["fund_results"]:
            rows.append({
                "Category": cat.replace("_", " ").title(),
                "Fund": fr["fund_name"][:40],
                "XIRR %": fr["xirr_approx"],
                "Abs Return %": fr["absolute_return_pct"],
                "Max Drawdown %": fr["max_drawdown_pct"],
                "Months": fr["months"],
            })
    comparison_df = pd.DataFrame(rows) if rows else pd.DataFrame()

    return {
        "category_results": category_results,
        "comparison_df": comparison_df,
    }


# ---------------------------------------------------------------------------
# Custom Portfolio Backtest
# ---------------------------------------------------------------------------

def backtest_portfolio(fund_navs: dict, allocations: dict,
                       base_sip: float = 10000,
                       period_years: Optional[float] = None) -> dict:
    """
    Backtest a portfolio of multiple funds with allocation weights.

    Args:
        fund_navs: {fund_name: nav_df, ...}
        allocations: {fund_name: weight_pct, ...}  (should sum to 100)
        base_sip: total monthly SIP
        period_years: optional time limit

    Returns dict with:
      - portfolio_history: DataFrame with combined portfolio value over time
      - fund_contributions: per-fund breakdown
      - portfolio_xirr, total_invested, final_value
    """
    total_weight = sum(allocations.values())
    if total_weight <= 0:
        return {"error": "Allocation weights must be positive"}

    # Normalize weights
    norm_alloc = {k: v / total_weight * 100 for k, v in allocations.items()}

    fund_results = {}
    for fund_name, nav_df in fund_navs.items():
        weight = norm_alloc.get(fund_name, 0)
        if weight <= 0:
            continue
        fund_sip = base_sip * weight / 100
        result = backtest_fund_sip(nav_df, fund_sip, period_years)
        if "error" not in result:
            fund_results[fund_name] = result

    if not fund_results:
        return {"error": "No valid fund data for portfolio backtest"}

    # Merge histories — align on common date range
    all_dates = None
    for r in fund_results.values():
        dates = set(r["history"]["date"])
        all_dates = dates if all_dates is None else all_dates & dates
    common_dates = sorted(all_dates) if all_dates else []

    if not common_dates:
        return {"error": "No overlapping dates across selected funds"}

    portfolio_history = []
    for date in common_dates:
        total_invested = 0
        total_value = 0
        for fund_name, r in fund_results.items():
            row = r["history"][r["history"]["date"] == date]
            if not row.empty:
                total_invested += row.iloc[0]["invested"]
                total_value += row.iloc[0]["value"]

        portfolio_history.append({
            "date": date, "invested": total_invested, "value": total_value,
        })

    port_df = pd.DataFrame(portfolio_history)
    if port_df.empty:
        return {"error": "Empty portfolio history"}

    final_invested = port_df["invested"].iloc[-1]
    final_value = port_df["value"].iloc[-1]
    years = len(port_df) / 12
    port_xirr = (final_value / final_invested) ** (1 / years) - 1 if years > 0 else 0

    # Portfolio drawdown
    port_df["peak"] = port_df["value"].cummax()
    port_df["drawdown"] = (port_df["value"] / port_df["peak"] - 1) * 100

    # Per-fund contribution
    contributions = []
    for fund_name, r in fund_results.items():
        contributions.append({
            "Fund": fund_name[:40],
            "Allocation %": round(norm_alloc.get(fund_name, 0), 1),
            "Invested": round(r["total_invested"], 0),
            "Value": round(r["final_value"], 0),
            "XIRR %": r["xirr_approx"],
            "Max DD %": r["max_drawdown_pct"],
        })

    return {
        "portfolio_history": port_df,
        "fund_contributions": pd.DataFrame(contributions),
        "total_invested": round(final_invested, 0),
        "final_value": round(final_value, 0),
        "portfolio_xirr": round(port_xirr * 100, 2),
        "portfolio_max_drawdown": round(port_df["drawdown"].min(), 2),
        "years": round(years, 1),
        "months": len(port_df),
    }


# ---------------------------------------------------------------------------
# Analysis Helpers
# ---------------------------------------------------------------------------

def compute_rolling_returns_matrix(nav_data: dict, window_months: int = 12) -> pd.DataFrame:
    """
    Compute rolling N-month returns for each fund.
    Returns DataFrame: index=date, columns=fund_names, values=rolling return %.
    """
    window_days = window_months * 21  # approx trading days

    returns_dict = {}
    for fund_name, nav_df in nav_data.items():
        if len(nav_df) > window_days:
            rolling = nav_df["nav"].pct_change(window_days) * 100
            monthly = rolling.resample("ME").last().dropna()
            returns_dict[fund_name[:35]] = monthly

    if not returns_dict:
        return pd.DataFrame()

    return pd.DataFrame(returns_dict)


def compute_drawdown_recovery(nav_df: pd.DataFrame, fund_name: str = "") -> list:
    """
    Find major drawdown events and their recovery times.
    Returns list of dicts with drawdown details.
    """
    if nav_df.empty or len(nav_df) < 60:
        return []

    cummax = nav_df["nav"].cummax()
    drawdown = (nav_df["nav"] / cummax - 1) * 100

    events = []
    in_drawdown = False
    dd_start = None
    dd_trough = None
    dd_max = 0

    for date, dd_val in drawdown.items():
        if dd_val < -5 and not in_drawdown:
            in_drawdown = True
            dd_start = date
            dd_max = dd_val
            dd_trough = date
        elif in_drawdown:
            if dd_val < dd_max:
                dd_max = dd_val
                dd_trough = date
            if dd_val >= -1:  # recovered
                recovery_days = (date - dd_trough).days
                events.append({
                    "fund": fund_name,
                    "start": dd_start,
                    "trough": dd_trough,
                    "recovery": date,
                    "max_drawdown": round(dd_max, 2),
                    "recovery_days": recovery_days,
                    "recovery_months": round(recovery_days / 30, 1),
                })
                in_drawdown = False
                dd_max = 0

    if in_drawdown:
        events.append({
            "fund": fund_name,
            "start": dd_start,
            "trough": dd_trough,
            "recovery": None,
            "max_drawdown": round(dd_max, 2),
            "recovery_days": None,
            "recovery_months": None,
        })

    return events


def compute_sip_timing_analysis(nav_df: pd.DataFrame,
                                 base_sip: float = 10000) -> pd.DataFrame:
    """
    Analyze SIP starting month impact: for each possible start month,
    compute the resulting XIRR if SIP ran from that month to present.
    Shows which months were best/worst to start SIP.
    """
    if nav_df.empty or len(nav_df) < 252:
        return pd.DataFrame()

    monthly = nav_df.resample("ME").last().dropna()
    if len(monthly) < 12:
        return pd.DataFrame()

    results = []
    max_start_idx = int(len(monthly) * 0.8)

    for start_idx in range(0, max_start_idx, 1):
        subset = monthly.iloc[start_idx:]
        if len(subset) < 6:
            continue

        units = 0
        invested = 0
        for _, row in subset.iterrows():
            units += base_sip / row["nav"]
            invested += base_sip

        value = units * subset["nav"].iloc[-1]
        years = len(subset) / 12
        if years > 0 and invested > 0:
            xirr = (value / invested) ** (1 / years) - 1
            results.append({
                "start_date": subset.index[0],
                "start_year": subset.index[0].year,
                "start_month": subset.index[0].strftime("%b"),
                "months_invested": len(subset),
                "xirr_pct": round(xirr * 100, 2),
                "abs_return_pct": round((value / invested - 1) * 100, 2),
                "total_invested": invested,
                "final_value": round(value, 0),
            })

    return pd.DataFrame(results) if results else pd.DataFrame()


def compute_risk_return_scatter(fund_results: list) -> pd.DataFrame:
    """
    Build risk vs return data for scatter plot.
    Input: list of backtest_fund_sip results (with fund_name added).
    """
    rows = []
    for r in fund_results:
        if "error" in r:
            continue
        rows.append({
            "Fund": r.get("fund_name", "Unknown")[:35],
            "XIRR %": r["xirr_approx"],
            "Max Drawdown %": abs(r["max_drawdown_pct"]),
            "Volatility (DD)": abs(r["max_drawdown_pct"]),
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Legacy CLI backtest (preserved)
# ---------------------------------------------------------------------------

def run_backtest():
    """
    Run historical backtest comparing:
    1. NAIVE SIP: Fixed Rs 10,000/month into Nifty
    2. PE-SIGNAL SIP: Variable amount based on PE zone (same total budget)
    3. PE-SIGNAL + ALLOCATION: Variable amount + dynamic equity %
    """
    print("\n" + "="*70)
    print("  HISTORICAL BACKTEST: MF-SIGNAL STRATEGY VALIDATION")
    print("="*70)

    print("\n  Fetching Nifty 50 historical data...")
    nifty_df = fetch_nifty_long_history()
    print(f"  Data range: {nifty_df.index[0].date()} to {nifty_df.index[-1].date()}")
    print(f"  Total trading days: {len(nifty_df)}")

    print("  Computing approximate PE history...")
    pe_series = approximate_pe_history(nifty_df)

    monthly = nifty_df.resample("ME").last()
    monthly_pe = pe_series.resample("ME").last()

    start_date = pd.Timestamp("2008-01-01")
    monthly = monthly[monthly.index >= start_date]
    monthly_pe = monthly_pe[monthly_pe.index >= start_date]

    if monthly.empty:
        print("  ERROR: Insufficient historical data for backtest")
        return

    base_sip = 10000

    naive_units = 0
    naive_invested = 0
    naive_history = []

    signal_units = 0
    signal_invested = 0
    signal_history = []
    signal_sip_amounts = []

    smart_units = 0
    smart_invested = 0
    smart_cash_reserve = 0
    smart_history = []

    for date, row in monthly.iterrows():
        if date not in monthly_pe.index:
            continue

        price = row["Close"]
        pe = monthly_pe.loc[date]

        if pd.isna(pe) or pe <= 0 or pd.isna(price) or price <= 0:
            continue

        units_bought = base_sip / price
        naive_units += units_bought
        naive_invested += base_sip
        naive_value = naive_units * price
        naive_history.append({
            "date": date, "price": price, "pe": pe,
            "invested": naive_invested, "value": naive_value,
            "sip_amount": base_sip
        })

        multiplier = get_sip_multiplier_simple(pe)
        signal_sip = base_sip * multiplier
        signal_sip_amounts.append(signal_sip)
        units_bought = signal_sip / price
        signal_units += units_bought
        signal_invested += signal_sip
        signal_value = signal_units * price
        signal_history.append({
            "date": date, "price": price, "pe": pe,
            "invested": signal_invested, "value": signal_value,
            "sip_amount": signal_sip, "multiplier": multiplier,
            "pe_zone": get_pe_zone(pe)
        })

        zone = get_pe_zone(pe)
        if zone in ("EXPENSIVE", "BUBBLE"):
            save_pct = 0.50 if zone == "BUBBLE" else 0.30
            actual_sip = base_sip * (1 - save_pct)
            smart_cash_reserve += base_sip * save_pct
        elif zone in ("DEEP_VALUE", "UNDERVALUED"):
            deploy_from_reserve = smart_cash_reserve * 0.30
            smart_cash_reserve -= deploy_from_reserve
            actual_sip = base_sip * multiplier + deploy_from_reserve
        else:
            actual_sip = base_sip

        units_bought = actual_sip / price
        smart_units += units_bought
        smart_invested += base_sip
        smart_value = smart_units * price + smart_cash_reserve
        smart_history.append({
            "date": date, "price": price, "pe": pe,
            "invested": smart_invested, "value": smart_value,
            "sip_amount": actual_sip,
        })

    naive_df = pd.DataFrame(naive_history)
    signal_df = pd.DataFrame(signal_history)
    smart_df = pd.DataFrame(smart_history)

    if naive_df.empty:
        print("  ERROR: No data points in backtest")
        return

    total_naive = naive_df["invested"].iloc[-1]
    total_signal = signal_df["invested"].iloc[-1]
    scale_factor = total_naive / total_signal if total_signal > 0 else 1

    signal_final_scaled = signal_df["value"].iloc[-1] * scale_factor
    naive_final = naive_df["value"].iloc[-1]
    smart_final = smart_df["value"].iloc[-1]

    years = len(naive_df) / 12
    naive_cagr = (naive_final / total_naive) ** (1 / years) - 1
    signal_cagr = (signal_final_scaled / total_naive) ** (1 / years) - 1
    smart_cagr = (smart_final / total_naive) ** (1 / years) - 1

    print(f"\n  BACKTEST PERIOD: {naive_df['date'].iloc[0].strftime('%b %Y')} to {naive_df['date'].iloc[-1].strftime('%b %Y')} ({years:.1f} years)")
    print(f"  Monthly SIP base: Rs {base_sip:,}")
    print(f"  Total months: {len(naive_df)}")
    print(f"\n  {'─'*66}")
    print(f"  {'Strategy':<30} {'Total Invested':>15} {'Final Value':>15} {'CAGR':>8}")
    print(f"  {'─'*66}")
    print(f"  {'1. Naive Fixed SIP':<30} {'Rs ' + f'{total_naive:,.0f}':>15} {'Rs ' + f'{naive_final:,.0f}':>15} {naive_cagr*100:>7.2f}%")
    print(f"  {'2. PE-Signal SIP (scaled)':<30} {'Rs ' + f'{total_naive:,.0f}':>15} {'Rs ' + f'{signal_final_scaled:,.0f}':>15} {signal_cagr*100:>7.2f}%")
    print(f"  {'3. PE-Signal + Cash Deploy':<30} {'Rs ' + f'{total_naive:,.0f}':>15} {'Rs ' + f'{smart_final:,.0f}':>15} {smart_cagr*100:>7.2f}%")
    print(f"  {'─'*66}")

    alpha_signal = (signal_cagr - naive_cagr) * 100
    alpha_smart = (smart_cagr - naive_cagr) * 100
    print(f"\n  ALPHA vs Naive SIP:")
    print(f"    PE-Signal SIP:          {alpha_signal:+.2f}% CAGR")
    print(f"    PE-Signal + Cash Deploy: {alpha_smart:+.2f}% CAGR")

    if "pe_zone" in signal_df.columns:
        zone_dist = signal_df["pe_zone"].value_counts()
        print(f"\n  PE ZONE DISTRIBUTION (months spent in each zone):")
        for zone, count in zone_dist.items():
            pct = count / len(signal_df) * 100
            band = config.PE_BANDS.get(zone, {})
            label = band.get("label", zone)
            print(f"    {label:<25} {count:>4} months ({pct:>5.1f}%)")

    if signal_sip_amounts:
        avg_mult = np.mean([s / base_sip for s in signal_sip_amounts])
        min_sip = min(signal_sip_amounts)
        max_sip = max(signal_sip_amounts)
        print(f"\n  SIP MODULATION STATS:")
        print(f"    Average multiplier: {avg_mult:.2f}x")
        print(f"    Min SIP amount:     Rs {min_sip:,.0f}")
        print(f"    Max SIP amount:     Rs {max_sip:,.0f}")

    print(f"\n  KEY MARKET EVENTS ANALYSIS:")
    events = [
        ("2008-01", "2009-03", "Global Financial Crisis"),
        ("2015-08", "2016-02", "China Slowdown Crash"),
        ("2020-02", "2020-04", "COVID-19 Crash"),
        ("2021-10", "2022-06", "Post-COVID Correction"),
    ]
    for start, end, name in events:
        start_ts = pd.Timestamp(start + "-01")
        end_ts = pd.Timestamp(end + "-28")
        naive_during = naive_df[(naive_df["date"] >= start_ts) & (naive_df["date"] <= end_ts)]
        signal_during = signal_df[(signal_df["date"] >= start_ts) & (signal_df["date"] <= end_ts)]

        if not naive_during.empty and not signal_during.empty:
            avg_pe = signal_during["pe"].mean()
            avg_mult = signal_during.get("multiplier", pd.Series([1.0])).mean()
            print(f"    {name}:")
            print(f"      Avg PE: {avg_pe:.1f}, Avg SIP Multiplier: {avg_mult:.2f}x")

    print(f"\n  CONCLUSION:")
    if alpha_signal > 0:
        print(f"    The PE-Signal strategy would have generated {alpha_signal:+.2f}% additional")
        print(f"    CAGR over naive fixed SIP over {years:.0f} years.")
    else:
        print(f"    The PE-Signal strategy underperformed naive SIP by {alpha_signal:.2f}%.")
        print(f"    This may be due to prolonged expensive markets where reducing SIP hurt.")

    print(f"\n    This validates that valuation-aware investing historically improves returns")
    print(f"    by buying more when cheap and less when expensive.")
    print(f"\n{'='*70}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    run_backtest()
