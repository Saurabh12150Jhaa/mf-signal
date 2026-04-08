"""
NAV Fetcher — Fetches mutual fund NAV data from MFAPI and computes derived metrics.
"""

import logging
import sqlite3
import time
import warnings
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import requests
from urllib3.exceptions import InsecureRequestWarning

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)

# Suppress insecure request warnings (needed for Zscaler/corporate proxy environments)
warnings.filterwarnings("ignore", category=InsecureRequestWarning)

_session = requests.Session()
_session.headers.update({"User-Agent": "MF-Signal/1.0"})
# Try with certifi first; if SSL fails, fall back to verify=False
_ssl_verify: bool | str = True
try:
    import certifi
    _session.get("https://api.mfapi.in/mf", verify=certifi.where(), timeout=5)
    _ssl_verify = certifi.where()
except Exception:
    try:
        _session.get("https://api.mfapi.in/mf", verify=True, timeout=5)
        _ssl_verify = True
    except Exception:
        logger.info("SSL verification failed (likely corporate proxy). Using verify=False.")
        _ssl_verify = False


def _db():
    """Get SQLite connection with auto-create tables."""
    conn = sqlite3.connect(str(config.DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS nav_cache (
            scheme_code INTEGER,
            date TEXT,
            nav REAL,
            PRIMARY KEY (scheme_code, date)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fund_meta (
            scheme_code INTEGER PRIMARY KEY,
            scheme_name TEXT,
            fund_house TEXT,
            scheme_category TEXT,
            scheme_type TEXT,
            last_updated TEXT
        )
    """)
    return conn


def fetch_nav_history(scheme_code: int, use_cache: bool = True) -> pd.DataFrame:
    """
    Fetch full NAV history for a scheme from MFAPI.
    Caches in SQLite to avoid repeated API calls.
    Returns DataFrame with date index and 'nav' column.
    """
    conn = _db()

    if use_cache:
        cached = pd.read_sql_query(
            "SELECT date, nav FROM nav_cache WHERE scheme_code = ? ORDER BY date",
            conn, params=(scheme_code,)
        )
        if not cached.empty:
            last_date = cached["date"].max()
            days_old = (datetime.now() - datetime.strptime(last_date, "%Y-%m-%d")).days
            if days_old <= 1:
                cached["date"] = pd.to_datetime(cached["date"])
                cached.set_index("date", inplace=True)
                conn.close()
                return cached

    url = f"{config.MFAPI_BASE}/{scheme_code}"
    try:
        resp = _session.get(url, timeout=30, verify=_ssl_verify)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error(f"Failed to fetch NAV for scheme {scheme_code}: {e}")
        conn.close()
        return pd.DataFrame(columns=["nav"])

    if data.get("status") != "SUCCESS" or not data.get("data"):
        logger.warning(f"No data for scheme {scheme_code}")
        conn.close()
        return pd.DataFrame(columns=["nav"])

    meta = data.get("meta", {})
    conn.execute("""
        INSERT OR REPLACE INTO fund_meta
        (scheme_code, scheme_name, fund_house, scheme_category, scheme_type, last_updated)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        scheme_code,
        meta.get("scheme_name", ""),
        meta.get("fund_house", ""),
        meta.get("scheme_category", ""),
        meta.get("scheme_type", ""),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    ))

    rows = []
    for entry in data["data"]:
        try:
            dt = datetime.strptime(entry["date"], "%d-%m-%Y").strftime("%Y-%m-%d")
            nav_val = float(entry["nav"])
            rows.append((scheme_code, dt, nav_val))
        except (ValueError, KeyError):
            continue

    if rows:
        conn.executemany(
            "INSERT OR REPLACE INTO nav_cache (scheme_code, date, nav) VALUES (?, ?, ?)",
            rows
        )
        conn.commit()

    df = pd.read_sql_query(
        "SELECT date, nav FROM nav_cache WHERE scheme_code = ? ORDER BY date",
        conn, params=(scheme_code,)
    )
    conn.close()

    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return df


def compute_fund_metrics(nav_df: pd.DataFrame) -> dict:
    """
    Compute comprehensive performance metrics from NAV history.

    Returns dict with:
      - cagr_1yr, cagr_3yr, cagr_5yr
      - volatility_1yr (annualized)
      - sharpe_1yr, sharpe_3yr (assuming 6.5% risk-free rate)
      - sortino_1yr
      - max_drawdown_1yr, max_drawdown_3yr
      - rolling_return_consistency (% of rolling 1yr periods positive)
      - current_nav, nav_1yr_ago, nav_3yr_ago, nav_5yr_ago
    """
    if nav_df.empty or len(nav_df) < 252:
        return {}

    nav = nav_df["nav"]
    daily_returns = nav.pct_change().dropna()
    today = nav.index[-1]
    risk_free = 0.065

    def _cagr(start_nav, end_nav, years):
        if start_nav <= 0 or years <= 0:
            return None
        return (end_nav / start_nav) ** (1 / years) - 1

    def _get_nav_at(target_date):
        idx = nav.index.get_indexer([target_date], method="nearest")[0]
        if abs((nav.index[idx] - target_date).days) > 10:
            return None
        return nav.iloc[idx]

    def _max_drawdown(series):
        cummax = series.cummax()
        drawdown = (series / cummax - 1)
        return drawdown.min()

    def _sharpe(returns_series, rf_annual, periods=252):
        if len(returns_series) < periods:
            return None
        excess = returns_series - rf_annual / periods
        if excess.std() == 0:
            return None
        return (excess.mean() / excess.std()) * np.sqrt(periods)

    def _sortino(returns_series, rf_annual, periods=252):
        if len(returns_series) < periods:
            return None
        excess = returns_series - rf_annual / periods
        downside = returns_series[returns_series < 0]
        if len(downside) == 0 or downside.std() == 0:
            return None
        return (excess.mean() / downside.std()) * np.sqrt(periods)

    current_nav = nav.iloc[-1]
    date_1yr = today - timedelta(days=365)
    date_3yr = today - timedelta(days=365 * 3)
    date_5yr = today - timedelta(days=365 * 5)

    nav_1yr = _get_nav_at(date_1yr)
    nav_3yr = _get_nav_at(date_3yr)
    nav_5yr = _get_nav_at(date_5yr)

    cagr_1yr = _cagr(nav_1yr, current_nav, 1) if nav_1yr else None
    cagr_3yr = _cagr(nav_3yr, current_nav, 3) if nav_3yr else None
    cagr_5yr = _cagr(nav_5yr, current_nav, 5) if nav_5yr else None

    ret_1yr = daily_returns.iloc[-252:] if len(daily_returns) >= 252 else daily_returns
    ret_3yr = daily_returns.iloc[-756:] if len(daily_returns) >= 756 else daily_returns

    vol_1yr = ret_1yr.std() * np.sqrt(252)
    sharpe_1yr = _sharpe(ret_1yr, risk_free)
    sharpe_3yr = _sharpe(ret_3yr, risk_free)
    sortino_1yr = _sortino(ret_1yr, risk_free)

    nav_1yr_window = nav.iloc[-252:] if len(nav) >= 252 else nav
    nav_3yr_window = nav.iloc[-756:] if len(nav) >= 756 else nav
    max_dd_1yr = _max_drawdown(nav_1yr_window)
    max_dd_3yr = _max_drawdown(nav_3yr_window)

    consistency = 0.0
    if len(nav) >= 504:
        rolling_1yr_ret = nav.pct_change(252).dropna()
        consistency = (rolling_1yr_ret > 0).mean()

    return {
        "current_nav": round(current_nav, 4),
        "nav_1yr_ago": round(nav_1yr, 4) if nav_1yr else None,
        "nav_3yr_ago": round(nav_3yr, 4) if nav_3yr else None,
        "nav_5yr_ago": round(nav_5yr, 4) if nav_5yr else None,
        "cagr_1yr": round(cagr_1yr * 100, 2) if cagr_1yr is not None else None,
        "cagr_3yr": round(cagr_3yr * 100, 2) if cagr_3yr is not None else None,
        "cagr_5yr": round(cagr_5yr * 100, 2) if cagr_5yr is not None else None,
        "volatility_1yr": round(vol_1yr * 100, 2),
        "sharpe_1yr": round(sharpe_1yr, 3) if sharpe_1yr else None,
        "sharpe_3yr": round(sharpe_3yr, 3) if sharpe_3yr else None,
        "sortino_1yr": round(sortino_1yr, 3) if sortino_1yr else None,
        "max_drawdown_1yr": round(max_dd_1yr * 100, 2),
        "max_drawdown_3yr": round(max_dd_3yr * 100, 2),
        "rolling_return_consistency": round(consistency * 100, 2),
    }


def fetch_fund_with_metrics(scheme_code: int, name: str = "") -> dict:
    """Fetch NAV and compute all metrics for a single fund."""
    logger.info(f"Fetching: {name or scheme_code}")
    nav_df = fetch_nav_history(scheme_code)
    if nav_df.empty:
        return {"scheme_code": scheme_code, "name": name, "error": "No NAV data"}

    metrics = compute_fund_metrics(nav_df)
    metrics["scheme_code"] = scheme_code
    metrics["name"] = name
    metrics["data_points"] = len(nav_df)
    return metrics


def fetch_all_funds_metrics() -> pd.DataFrame:
    """Fetch and compute metrics for entire fund universe."""
    results = []
    for category, funds in config.FUND_UNIVERSE.items():
        for fund in funds:
            try:
                metrics = fetch_fund_with_metrics(fund["code"], fund["name"])
                metrics["category"] = category
                results.append(metrics)
                time.sleep(0.3)  # rate-limit courtesy
            except Exception as e:
                logger.error(f"Error fetching {fund['name']}: {e}")
                results.append({
                    "scheme_code": fund["code"],
                    "name": fund["name"],
                    "category": category,
                    "error": str(e),
                })

    df = pd.DataFrame(results)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print("Testing NAV fetch for Parag Parikh Flexi Cap...")
    m = fetch_fund_with_metrics(122639, "Parag Parikh Flexi Cap Fund - Direct Growth")
    for k, v in m.items():
        print(f"  {k:35s}: {v}")
