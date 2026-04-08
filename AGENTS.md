# MF-SIGNAL

Mutual Fund Signal, Intelligence & Guidance for NAV Allocation Logic.

## Quick Start

```bash
cd /Users/saurabhjha/mf-signal
source .venv/bin/activate

# Quick market regime check (5 seconds)
python mf_signal.py --regime-only

# Full report with fund scores + signals (15-30 seconds)
python mf_signal.py

# Data verification (validates all data sources, ranges, freshness)
python mf_signal.py --verify

# Full report + verification combined
python mf_signal.py --verify  # when no other flags, runs standalone verify
# (add --verify to normal run to append verification at end)

# Historical backtest validation (10 seconds)
python mf_signal.py --backtest

# Debug mode
python mf_signal.py --debug

# Interactive Dashboard (opens in browser at http://localhost:8501)
.venv/bin/streamlit run ui/app.py
```

**Note:** Due to a shell alias (`python` -> `/opt/homebrew/bin/python3.12`), always use `.venv/bin/python` or `.venv/bin/streamlit` instead of bare `python`/`streamlit` commands.

## Architecture

- `config.py` — All configuration, PE bands, SIP multipliers, fund universe
- `services/market_data.py` — Fetches Nifty, VIX, USD/INR, Crude from Yahoo Finance
- `services/nav_fetcher.py` — Fetches MF NAV from api.mfapi.in, caches in SQLite
- `services/regime_detector.py` — Market regime detection (PE zone + VIX + trend + macro)
- `services/fund_scorer.py` — Multi-factor fund scoring (0-100 scale)
- `services/signal_generator.py` — ENTER/HOLD/EXIT signal generation (with NAV + metrics)
- `services/data_verifier.py` — Data verification engine (range checks, staleness, MFAPI validation)
- `services/backtester.py` — Historical strategy validation
- `mf_signal.py` — CLI entry point
- `ui/app.py` — Streamlit dashboard (6 tabs: Regime, Scores, Signals, Explorer, Verification, Backtest)

## Data Sources

- Yahoo Finance (yfinance) — Nifty 50, India VIX, USD/INR, Crude Oil
- MFAPI (api.mfapi.in) — Mutual fund NAV history
- SQLite cache at `~/.mf-signal/mf_signal.db`

## Adding New Funds

Edit `FUND_UNIVERSE` in `config.py`. Find scheme codes at `https://api.mfapi.in/mf/search?q=FUND_NAME`.
After adding, run `python mf_signal.py --verify` to confirm the scheme code maps to the correct fund.

## Data Verification

The `--verify` flag runs these checks:
1. **Range validation** — All market data (Nifty, PE, VIX, USD/INR, Crude) within expected ranges
2. **Staleness detection** — Warns if data is old (weekend/holiday aware)
3. **Fallback detection** — Warns if hardcoded defaults are used instead of live data
4. **PE sanity check** — Validates approximate PE is reasonable (and notes it's an approximation)
5. **Scheme code validation** — Cross-checks a sample of scheme codes against MFAPI to ensure names match
6. **Duplicate detection** — Ensures no scheme code is used for multiple funds
7. **NAV cache freshness** — Checks all funds have recent cached data
8. **Fund metrics validation** — Ensures NAV is positive, CAGR is within range, no error funds

## Known Limitations

- **PE is approximate**: Derived from price ratio with anchor (PE=21.5 on 2026-04-01, 12% annual earnings growth). For precise PE, compare with niftyindices.com.
- **Expense ratio not available**: Cost score uses volatility as proxy since free expense ratio data isn't available via API.
