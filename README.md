# MF-SIGNAL

**Mutual Fund Signal, Intelligence & Guidance for NAV Allocation Logic**

A rules-based Indian mutual fund investment decision engine with a Streamlit dashboard.

## What it does

- **Market Regime Detection** — PE-based valuation zones, VIX regime, macro scoring, trend analysis
- **Fund Scoring** — Multi-factor 0-100 scoring (returns, risk-adjusted, consistency, drawdown, cost)
- **Investment Signals** — ENTER/HOLD/EXIT per fund with SIP multiplier recommendations
- **Data Verification** — Automated checks on all data sources for correctness and freshness
- **Historical Backtest** — PE-signal SIP vs naive fixed SIP comparison (2008-2026)

## Quick Start (Local)

```bash
# Clone and setup
git clone https://github.com/YOUR_USERNAME/mf-signal.git
cd mf-signal
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run CLI
python mf_signal.py                # Full report
python mf_signal.py --regime-only  # Market regime only (fast)
python mf_signal.py --verify       # Data verification
python mf_signal.py --backtest     # Historical backtest

# Run Dashboard
streamlit run ui/app.py
```

## Dashboard

The Streamlit dashboard has 6 tabs:

| Tab | Description |
|-----|-------------|
| Market Regime | Live Nifty, PE, VIX, allocation recommendation, charts |
| Fund Scores | Multi-factor rankings per category with detailed metrics |
| Signals & Actions | Top picks with NAV, CAGR, Sharpe, allocation % |
| Fund Explorer | Deep-dive into any fund's NAV history and performance |
| Data Verification | Validates all data sources, ranges, freshness |
| Backtest | PE-Signal SIP vs Naive SIP historical comparison |

## Data Sources

- **Yahoo Finance** (yfinance) — Nifty 50, India VIX, USD/INR, Crude Oil
- **MFAPI** (api.mfapi.in) — Mutual fund NAV history for 32 curated funds
- **SQLite** — Local NAV cache at `~/.mf-signal/mf_signal.db`

## Strategy Inspirations

| Investor | Principle |
|----------|-----------|
| S Naren (ICICI Pru) | PE-based dynamic asset allocation |
| Nilesh Shah (Kotak) | PE band framework |
| Prashant Jain | Contrarian cycle investing, anti-panic holds |
| Vijay Kedia | SMILE framework for cap allocation |
| Jhunjhunwala | Growth at reasonable price |
| Rajeev Thakkar (PPFAS) | Quality + consistency |

## Disclaimer

This is **not SEBI-registered investment advice**. This tool is for educational and informational purposes only. Consult a qualified financial advisor before making investment decisions.
