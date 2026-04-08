"""
Market Data Fetcher — Fetches Nifty price, PE, VIX, macro indicators.
Uses yfinance (free) + NSE data + derived calculations.

Includes retry logic with exponential backoff to handle Yahoo Finance
rate-limiting (common on Streamlit Cloud shared IPs).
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
# Retry helper for yfinance rate limits
# ---------------------------------------------------------------------------
_MAX_RETRIES = 4
_BASE_DELAY = 2.0  # seconds


def _yf_fetch_with_retry(ticker_symbol: str, period: str = "1y",
                          max_retries: int = _MAX_RETRIES) -> pd.DataFrame:
    """
    Fetch yfinance history with exponential backoff on rate-limit errors.
    Returns empty DataFrame on persistent failure (never raises).
    """
    for attempt in range(max_retries):
        try:
            ticker = yf.Ticker(ticker_symbol)
            df = ticker.history(period=period, auto_adjust=True)
            if not df.empty:
                df.index = df.index.tz_localize(None)
            return df
        except Exception as e:
            err_name = type(e).__name__
            is_rate_limit = "RateLimit" in err_name or "429" in str(e)
            delay = _BASE_DELAY * (2 ** attempt) + random.uniform(0, 1)
            if attempt < max_retries - 1:
                logger.warning(
                    f"yfinance {ticker_symbol} attempt {attempt+1}/{max_retries} "
                    f"failed ({err_name}), retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
            else:
                logger.error(
                    f"yfinance {ticker_symbol} failed after {max_retries} attempts: {e}"
                )
    return pd.DataFrame()


def fetch_nifty_history(period: str = "5y") -> pd.DataFrame:
    """Fetch Nifty 50 OHLCV history."""
    df = _yf_fetch_with_retry(config.NIFTY_TICKER, period=period)
    if df.empty:
        raise RuntimeError("Failed to fetch Nifty 50 data from Yahoo Finance after retries")
    return df


def fetch_india_vix(period: str = "1y") -> pd.DataFrame:
    """Fetch India VIX history."""
    df = _yf_fetch_with_retry(config.INDIA_VIX_TICKER, period=period)
    if df.empty:
        logger.warning("India VIX data empty from yfinance, using fallback")
        return pd.DataFrame(columns=["Close"])
    return df


def fetch_usdinr(period: str = "1y") -> pd.DataFrame:
    """Fetch USD/INR exchange rate."""
    return _yf_fetch_with_retry(config.USDINR_TICKER, period=period)


def fetch_crude_oil(period: str = "1y") -> pd.DataFrame:
    """Fetch WTI Crude Oil futures price."""
    return _yf_fetch_with_retry(config.CRUDE_TICKER, period=period)


def compute_nifty_pe_approximate(nifty_df: pd.DataFrame,
                                  known_pe: float = 21.5,
                                  known_pe_date: str = "2026-04-01") -> pd.Series:
    """
    Approximate Nifty PE from price changes.

    Since free real-time PE data is hard to get programmatically, we derive
    approximate PE using a known anchor point and price ratio.

    Logic: PE(today) ≈ known_PE * (price_today / price_at_known_date)
           * (1 / earnings_growth_factor)

    For short-term (recent months), earnings growth factor ≈ 1.0,
    so PE scales roughly with price.
    For longer periods, we apply ~12% annual earnings growth (Nifty long-term avg).
    """
    if nifty_df.empty:
        return pd.Series(dtype=float)

    known_date = pd.Timestamp(known_pe_date)
    closest_idx = nifty_df.index.get_indexer([known_date], method="nearest")[0]
    anchor_price = nifty_df["Close"].iloc[closest_idx]
    anchor_date = nifty_df.index[closest_idx]

    annual_earnings_growth = 0.12
    daily_earnings_growth = (1 + annual_earnings_growth) ** (1 / 252) - 1

    days_from_anchor = (nifty_df.index - anchor_date).days
    earnings_factor = (1 + daily_earnings_growth) ** days_from_anchor.values
    price_ratio = nifty_df["Close"] / anchor_price
    pe_series = known_pe * price_ratio / earnings_factor

    pe_series.name = "PE"
    return pe_series


def compute_200dma(nifty_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 200-day moving average and trend classification."""
    df = nifty_df[["Close"]].copy()
    df["DMA_200"] = df["Close"].rolling(window=200).mean()
    df["DMA_200_slope"] = df["DMA_200"].diff(20) / df["DMA_200"].shift(20) * 100
    df["pct_above_200dma"] = (df["Close"] / df["DMA_200"] - 1) * 100

    conditions = [
        (df["Close"] > df["DMA_200"]) & (df["DMA_200_slope"] > 0),
        (df["pct_above_200dma"].abs() <= 3),
        (df["Close"] < df["DMA_200"]) & (df["DMA_200_slope"] < 0),
    ]
    choices = ["BULL", "SIDEWAYS", "BEAR"]
    df["trend"] = np.select(conditions, choices, default="SIDEWAYS")
    return df


def compute_drawdown_from_high(nifty_df: pd.DataFrame, window: int = 252) -> pd.Series:
    """Compute drawdown from rolling 52-week high."""
    rolling_max = nifty_df["Close"].rolling(window=window, min_periods=1).max()
    drawdown = (nifty_df["Close"] / rolling_max - 1) * 100
    drawdown.name = "drawdown_pct"
    return drawdown


def get_current_market_snapshot() -> dict:
    """
    Fetch all current market data and return as a single snapshot dict.
    This is the main entry point for the regime detector.
    """
    logger.info("Fetching market data...")

    # Fetch sequentially with small delays to avoid rate-limit bursts
    nifty_df = fetch_nifty_history(period="2y")
    time.sleep(1)
    vix_df = fetch_india_vix(period="3mo")
    time.sleep(1)
    usdinr_df = fetch_usdinr(period="3mo")
    time.sleep(1)
    crude_df = fetch_crude_oil(period="3mo")

    nifty_pe = compute_nifty_pe_approximate(nifty_df)
    dma_df = compute_200dma(nifty_df)
    drawdown = compute_drawdown_from_high(nifty_df)

    current_price = nifty_df["Close"].iloc[-1]
    current_pe = nifty_pe.iloc[-1]
    current_vix = vix_df["Close"].iloc[-1] if not vix_df.empty else 15.0
    current_usdinr = usdinr_df["Close"].iloc[-1] if not usdinr_df.empty else 85.0
    current_crude = crude_df["Close"].iloc[-1] if not crude_df.empty else 75.0

    trend = dma_df["trend"].iloc[-1]
    pct_above_200dma = dma_df["pct_above_200dma"].iloc[-1]
    dma_200 = dma_df["DMA_200"].iloc[-1]
    current_drawdown = drawdown.iloc[-1]

    usdinr_3m_chg = 0.0
    if not usdinr_df.empty and len(usdinr_df) > 60:
        usdinr_3m_chg = (usdinr_df["Close"].iloc[-1] / usdinr_df["Close"].iloc[-60] - 1) * 100

    crude_3m_chg = 0.0
    if not crude_df.empty and len(crude_df) > 60:
        crude_3m_chg = (crude_df["Close"].iloc[-1] / crude_df["Close"].iloc[-60] - 1) * 100

    snapshot = {
        "date": nifty_df.index[-1].strftime("%Y-%m-%d"),
        "nifty_price": round(current_price, 2),
        "nifty_pe": round(current_pe, 2),
        "nifty_200dma": round(dma_200, 2),
        "pct_above_200dma": round(pct_above_200dma, 2),
        "trend": trend,
        "india_vix": round(current_vix, 2),
        "usdinr": round(current_usdinr, 2),
        "usdinr_3m_chg_pct": round(usdinr_3m_chg, 2),
        "crude_oil": round(current_crude, 2),
        "crude_3m_chg_pct": round(crude_3m_chg, 2),
        "drawdown_from_52w_high": round(current_drawdown, 2),
        "nifty_history": nifty_df,
        "pe_history": nifty_pe,
        "vix_history": vix_df,
        "dma_history": dma_df,
    }

    logger.info(f"Market snapshot: Nifty={current_price:.0f}, PE≈{current_pe:.1f}, "
                f"VIX={current_vix:.1f}, Trend={trend}")
    return snapshot


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    snapshot = get_current_market_snapshot()
    print(f"\n{'='*50}")
    print(f"  MARKET SNAPSHOT - {snapshot['date']}")
    print(f"{'='*50}")
    for k, v in snapshot.items():
        if not isinstance(v, (pd.DataFrame, pd.Series)):
            print(f"  {k:30s}: {v}")
