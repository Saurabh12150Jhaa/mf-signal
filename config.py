"""
MF-SIGNAL Configuration
Mutual Fund Signal, Intelligence & Guidance for NAV Allocation Logic
"""

import os
import ssl
import certifi
from pathlib import Path
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# SSL / Proxy fix (same pattern as indian-options-checklist)
# ---------------------------------------------------------------------------
_ca_bundle = certifi.where()
for _env in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
    os.environ.setdefault(_env, _ca_bundle)

# ---------------------------------------------------------------------------
# Timezone
# ---------------------------------------------------------------------------
IST = ZoneInfo("Asia/Kolkata")

# ---------------------------------------------------------------------------
# Data persistence
# ---------------------------------------------------------------------------
DATA_DIR = Path.home() / ".mf-signal"
DB_PATH = DATA_DIR / "mf_signal.db"
PE_HISTORY_CSV = DATA_DIR / "nifty_pe_history.csv"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# MFAPI endpoints
# ---------------------------------------------------------------------------
MFAPI_BASE = "https://api.mfapi.in/mf"
AMFI_NAV_URL = "https://www.amfiindia.com/spages/NAVAll.txt"

# ---------------------------------------------------------------------------
# Yahoo Finance tickers
# ---------------------------------------------------------------------------
NIFTY_TICKER = "^NSEI"
SENSEX_TICKER = "^BSESN"
INDIA_VIX_TICKER = "^INDIAVIX"
USDINR_TICKER = "USDINR=X"
CRUDE_TICKER = "CL=F"
GOLD_TICKER = "GC=F"
NIFTY_BANK_TICKER = "^NSEBANK"

# ---------------------------------------------------------------------------
# Nifty PE Valuation Bands (based on 20+ years historical data)
# ---------------------------------------------------------------------------
PE_BANDS = {
    "DEEP_VALUE":  {"min": 0,  "max": 15, "equity_pct": 90, "label": "Deep Value / Crisis"},
    "UNDERVALUED": {"min": 15, "max": 18, "equity_pct": 78, "label": "Undervalued"},
    "FAIR_LOWER":  {"min": 18, "max": 20, "equity_pct": 65, "label": "Fair Value (Lower)"},
    "FAIR_UPPER":  {"min": 20, "max": 22, "equity_pct": 55, "label": "Fair Value (Upper)"},
    "EXPENSIVE":   {"min": 22, "max": 25, "equity_pct": 42, "label": "Expensive"},
    "BUBBLE":      {"min": 25, "max": 999, "equity_pct": 28, "label": "Bubble / Euphoria"},
}

# ---------------------------------------------------------------------------
# VIX Regimes
# ---------------------------------------------------------------------------
VIX_REGIMES = {
    "COMPLACENCY": {"min": 0,  "max": 13, "label": "Complacency"},
    "NORMAL":      {"min": 13, "max": 18, "label": "Normal"},
    "ELEVATED":    {"min": 18, "max": 25, "label": "Elevated Fear"},
    "CRISIS":      {"min": 25, "max": 999, "label": "Crisis / Panic"},
}

# ---------------------------------------------------------------------------
# SIP Multiplier Table (PE zone x VIX regime)
# ---------------------------------------------------------------------------
SIP_MULTIPLIERS = {
    # (PE zone, VIX regime) -> multiplier
    ("DEEP_VALUE", "CRISIS"):      3.00,
    ("DEEP_VALUE", "ELEVATED"):    2.50,
    ("DEEP_VALUE", "NORMAL"):      2.00,
    ("DEEP_VALUE", "COMPLACENCY"): 2.00,
    ("UNDERVALUED", "CRISIS"):     2.00,
    ("UNDERVALUED", "ELEVATED"):   1.75,
    ("UNDERVALUED", "NORMAL"):     1.50,
    ("UNDERVALUED", "COMPLACENCY"):1.25,
    ("FAIR_LOWER", "CRISIS"):      1.50,
    ("FAIR_LOWER", "ELEVATED"):    1.25,
    ("FAIR_LOWER", "NORMAL"):      1.00,
    ("FAIR_LOWER", "COMPLACENCY"): 1.00,
    ("FAIR_UPPER", "CRISIS"):      1.25,
    ("FAIR_UPPER", "ELEVATED"):    1.00,
    ("FAIR_UPPER", "NORMAL"):      1.00,
    ("FAIR_UPPER", "COMPLACENCY"): 0.85,
    ("EXPENSIVE", "CRISIS"):       1.00,
    ("EXPENSIVE", "ELEVATED"):     0.85,
    ("EXPENSIVE", "NORMAL"):       0.75,
    ("EXPENSIVE", "COMPLACENCY"):  0.60,
    ("BUBBLE", "CRISIS"):          0.75,
    ("BUBBLE", "ELEVATED"):        0.60,
    ("BUBBLE", "NORMAL"):          0.50,
    ("BUBBLE", "COMPLACENCY"):     0.40,
}

# ---------------------------------------------------------------------------
# Equity Sub-Allocation by PE zone (Vijay Kedia SMILE adapted)
# ---------------------------------------------------------------------------
EQUITY_SUB_ALLOCATION = {
    "DEEP_VALUE":  {"large": 30, "mid": 30, "small": 40},
    "UNDERVALUED": {"large": 35, "mid": 35, "small": 30},
    "FAIR_LOWER":  {"large": 40, "mid": 30, "small": 30},
    "FAIR_UPPER":  {"large": 45, "mid": 30, "small": 25},
    "EXPENSIVE":   {"large": 55, "mid": 30, "small": 15},
    "BUBBLE":      {"large": 65, "mid": 25, "small": 10},
}

# ---------------------------------------------------------------------------
# Fund Scoring Weights
# ---------------------------------------------------------------------------
SCORE_WEIGHTS = {
    "returns":     0.30,
    "risk_adj":    0.25,
    "consistency": 0.20,
    "drawdown":    0.15,
    "cost":        0.10,
}

# ---------------------------------------------------------------------------
# Fund Score Thresholds
# ---------------------------------------------------------------------------
SCORE_THRESHOLDS = {
    "ELITE":         80,
    "GOOD":          60,
    "AVERAGE":       40,
    "BELOW_AVERAGE": 20,
}

# ---------------------------------------------------------------------------
# Curated Fund Universe (scheme_code from MFAPI)
# Category: large_cap, mid_cap, small_cap, flexi_cap, hybrid_baf, debt_short
# ---------------------------------------------------------------------------
FUND_UNIVERSE = {
    # Large Cap (many renamed by SEBI recategorization)
    "large_cap": [
        {"code": 118825, "name": "Mirae Asset Large Cap Fund - Direct Plan - Growth", "benchmark": "Nifty 100 TRI"},
        {"code": 120586, "name": "ICICI Prudential Bluechip Fund - Direct Plan - Growth", "benchmark": "Nifty 100 TRI"},
        {"code": 120465, "name": "Axis Bluechip Fund - Direct Plan - Growth", "benchmark": "Nifty 50 TRI"},
        {"code": 119598, "name": "SBI Blue Chip Fund - Direct Plan - Growth", "benchmark": "S&P BSE 100 TRI"},
        {"code": 120152, "name": "Kotak Bluechip Fund - Direct Plan - Growth", "benchmark": "Nifty 100 TRI"},
        {"code": 119018, "name": "HDFC Large Cap Fund - Direct Plan - Growth", "benchmark": "Nifty 100 TRI"},
        {"code": 118269, "name": "Canara Robeco Bluechip Equity Fund - Direct Plan - Growth", "benchmark": "Nifty 100 TRI"},
        {"code": 120656, "name": "UTI Mastershare Unit Scheme - Direct Plan - Growth", "benchmark": "S&P BSE 100 TRI"},
    ],
    # Mid Cap
    "mid_cap": [
        {"code": 127042, "name": "Motilal Oswal Midcap Fund - Direct Plan - Growth", "benchmark": "Nifty Midcap 150 TRI"},
        {"code": 118989, "name": "HDFC Mid-Cap Opportunities Fund - Direct Plan - Growth", "benchmark": "Nifty Midcap 150 TRI"},
        {"code": 119775, "name": "Kotak Emerging Equity Fund - Direct Plan - Growth", "benchmark": "Nifty Midcap 150 TRI"},
        {"code": 120505, "name": "Axis Midcap Fund - Direct Plan - Growth", "benchmark": "Nifty Midcap 150 TRI"},
        {"code": 119071, "name": "DSP Midcap Fund - Direct Plan - Growth", "benchmark": "Nifty Midcap 150 TRI"},
        {"code": 119716, "name": "SBI Magnum Midcap Fund - Direct Plan - Growth", "benchmark": "S&P BSE Mid-Cap TRI"},
    ],
    # Small Cap
    "small_cap": [
        {"code": 120828, "name": "Quant Small Cap Fund - Direct Plan - Growth", "benchmark": "Nifty Smallcap 250 TRI"},
        {"code": 125497, "name": "SBI Small Cap Fund - Direct Plan - Growth", "benchmark": "S&P BSE Small Cap TRI"},
        {"code": 118778, "name": "Nippon India Small Cap Fund - Direct Plan - Growth", "benchmark": "Nifty Smallcap 250 TRI"},
        {"code": 125354, "name": "Axis Small Cap Fund - Direct Plan - Growth", "benchmark": "Nifty Smallcap 250 TRI"},
        {"code": 120164, "name": "Kotak Small Cap Fund - Direct Plan - Growth", "benchmark": "Nifty Smallcap 250 TRI"},
        {"code": 130503, "name": "HDFC Small Cap Fund - Direct Plan - Growth", "benchmark": "Nifty Smallcap 250 TRI"},
    ],
    # Flexi Cap
    "flexi_cap": [
        {"code": 122639, "name": "Parag Parikh Flexi Cap Fund - Direct Plan - Growth", "benchmark": "Nifty 500 TRI"},
        {"code": 118955, "name": "HDFC Flexi Cap Fund - Direct Plan - Growth", "benchmark": "Nifty 500 TRI"},
        {"code": 120166, "name": "Kotak Flexicap Fund - Direct Plan - Growth", "benchmark": "Nifty 500 TRI"},
        {"code": 120662, "name": "UTI Flexi Cap Fund - Direct Plan - Growth", "benchmark": "Nifty 500 TRI"},
        {"code": 118275, "name": "Canara Robeco Flexi Cap Fund - Direct Plan - Growth", "benchmark": "Nifty 500 TRI"},
        {"code": 119718, "name": "SBI Flexicap Fund - Direct Plan - Growth", "benchmark": "S&P BSE 500 TRI"},
    ],
    # Balanced Advantage / Dynamic Asset Allocation
    "hybrid_baf": [
        {"code": 118968, "name": "HDFC Balanced Advantage Fund - Direct Plan - Growth", "benchmark": "CRISIL Hybrid 35+65 Aggressive"},
        {"code": 120377, "name": "ICICI Prudential Balanced Advantage Fund - Direct Plan - Growth", "benchmark": "CRISIL Hybrid 35+65 Aggressive"},
        {"code": 118615, "name": "Edelweiss Balanced Advantage Fund - Direct Plan - Growth", "benchmark": "CRISIL Hybrid 35+65 Aggressive"},
        {"code": 149134, "name": "SBI Balanced Advantage Fund - Direct Plan - Growth", "benchmark": "CRISIL Hybrid 35+65 Aggressive"},
    ],
    # Debt - Short Duration (for parking)
    "debt_short": [
        {"code": 119016, "name": "HDFC Short Term Debt Fund - Direct Plan - Growth", "benchmark": "CRISIL Short Duration Fund BI"},
        {"code": 120754, "name": "ICICI Prudential Short Term Fund - Direct Plan - Growth", "benchmark": "CRISIL Short Duration Fund BI"},
    ],
}

# ---------------------------------------------------------------------------
# All scheme codes (flattened for batch fetching)
# ---------------------------------------------------------------------------
ALL_SCHEME_CODES = []
for category, funds in FUND_UNIVERSE.items():
    for fund in funds:
        if fund["code"] not in ALL_SCHEME_CODES:
            ALL_SCHEME_CODES.append(fund["code"])
