"""
MF-SIGNAL Interactive Dashboard
Streamlit-based UI for the MF-SIGNAL engine.
"""

import sys
import os
import time
import logging

# Ensure project root is on path (parent of ui/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from services.market_data import (
    get_current_market_snapshot,
    fetch_nifty_history,
    fetch_india_vix,
)
from services.nav_fetcher import fetch_all_funds_metrics, fetch_nav_history
from services.regime_detector import detect_regime, MarketRegime
from services.fund_scorer import score_all_funds
from services.signal_generator import (
    generate_fund_signals,
    get_top_picks,
    get_exit_alerts,
    get_anti_panic_holds,
    FundSignal,
)
from services.data_verifier import run_full_verification, VerifyReport
from services.backtester import (
    fetch_nifty_long_history,
    approximate_pe_history,
    get_pe_zone,
    get_sip_multiplier_simple,
    backtest_fund_sip,
    backtest_category_comparison,
    backtest_portfolio,
    compute_rolling_returns_matrix,
    compute_drawdown_recovery,
    compute_sip_timing_analysis,
    compute_risk_return_scatter,
)
from services.entry_timing import analyze_entry_timing, analyze_all_funds_entry, get_entry_summary
import config

_APP_VERSION = "3.1"

logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MF-SIGNAL",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #1a73e8 0%, #00c853 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header {
        color: #666;
        font-size: 0.95rem;
        margin-top: -10px;
        margin-bottom: 20px;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        border-left: 4px solid #1a73e8;
    }
    .signal-enter { color: #00c853; font-weight: 700; }
    .signal-hold { color: #ff9800; font-weight: 700; }
    .signal-exit { color: #f44336; font-weight: 700; }
    .sentiment-bullish { color: #00c853; }
    .sentiment-defensive { color: #f44336; }
    .sentiment-neutral { color: #ff9800; }
    div[data-testid="stMetric"] {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 10px 15px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data loading
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_market_snapshot():
    return get_current_market_snapshot()


@st.cache_data(ttl=3600, show_spinner=False)
def load_fund_metrics():
    return fetch_all_funds_metrics()


@st.cache_data(ttl=3600, show_spinner=False)
def load_nav_for_fund(scheme_code: int):
    return fetch_nav_history(scheme_code)


def get_regime(snapshot):
    return detect_regime(snapshot)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## MF-SIGNAL")
    st.markdown("*Mutual Fund Signal, Intelligence & Guidance*")
    st.divider()

    base_sip = st.number_input("Your Base Monthly SIP (Rs)", value=10000, step=1000, min_value=500)
    lump_sum_available = st.number_input("Lump Sum Available (Rs)", value=100000, step=10000, min_value=0)

    st.divider()
    st.markdown("**Inspired by:**")
    st.markdown("Jhunjhunwala | S Naren | Prashant Jain | Vijay Kedia | Rajeev Thakkar")

    st.divider()
    if st.button("Refresh Data", type="primary", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.caption("Data: Yahoo Finance + MFAPI")
    st.caption("Not SEBI-registered advice")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<p class="main-header">MF-SIGNAL Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Mutual Fund Signal, Intelligence & Guidance for NAV Allocation Logic</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
snapshot = None
regime = None
_data_error = None

try:
    with st.spinner("Fetching live market data (may take a moment on first load)..."):
        snapshot = load_market_snapshot()
        regime = get_regime(snapshot)
except Exception as e:
    _data_error = str(e)

if _data_error or snapshot is None:
    st.error(
        "**Could not fetch market data from Yahoo Finance.**\n\n"
        "This is usually caused by rate-limiting on Streamlit Cloud's shared IPs. "
        "Please wait a minute and click **Refresh Data** in the sidebar.\n\n"
        f"Error: `{_data_error or 'Unknown'}`"
    )
    st.info("Tip: The Fund Scores and Fund Explorer tabs still work — they use MFAPI (not Yahoo Finance).")
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_regime, tab_funds, tab_signals, tab_entry, tab_explorer, tab_verify, tab_backtest = st.tabs([
    "Market Regime", "Fund Scores", "Signals & Actions", "Entry Timing",
    "Fund Explorer", "Data Verification", "Backtest"
])


# ===================== TAB 1: MARKET REGIME =====================
with tab_regime:
    st.header("Market Regime Assessment")

    # Top metrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Nifty 50", f"{snapshot['nifty_price']:,.0f}", f"{regime.pct_above_200dma:+.1f}% vs 200DMA")
    c2.metric("Nifty PE", f"{regime.nifty_pe:.1f}", regime.pe_zone_label)
    c3.metric("India VIX", f"{regime.india_vix:.1f}", regime.vix_regime_label)
    c4.metric("USD/INR", f"{snapshot['usdinr']:.2f}", f"{regime.usdinr_3m_chg_pct:+.1f}% (3m)")
    c5.metric("Crude Oil", f"${snapshot['crude_oil']:.1f}", f"{regime.crude_3m_chg_pct:+.1f}% (3m)")

    st.divider()

    # Sentiment and allocation
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Overall Sentiment")

        sentiment_color = {
            "VERY BULLISH": "#00c853", "BULLISH": "#4caf50",
            "NEUTRAL": "#ff9800", "CAUTIOUS": "#ff5722", "DEFENSIVE": "#f44336"
        }
        color = sentiment_color.get(regime.overall_sentiment, "#666")

        st.markdown(
            f'<h2 style="color:{color}; text-align:center; margin:20px 0;">'
            f'{regime.overall_sentiment}</h2>',
            unsafe_allow_html=True
        )
        st.markdown(f"<p style='text-align:center; color:#888;'>Confidence: {regime.confidence:.0f}%</p>", unsafe_allow_html=True)

        # Macro score gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=regime.macro_score,
            title={"text": "Macro Score"},
            gauge={
                "axis": {"range": [-2, 2]},
                "bar": {"color": color},
                "steps": [
                    {"range": [-2, -1], "color": "#ffcdd2"},
                    {"range": [-1, 0], "color": "#fff9c4"},
                    {"range": [0, 1], "color": "#c8e6c9"},
                    {"range": [1, 2], "color": "#a5d6a7"},
                ],
            }
        ))
        fig_gauge.update_layout(height=250, margin=dict(t=40, b=0, l=30, r=30))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Macro details
        st.markdown("**Macro Factors:**")
        for key, detail in regime.macro_details.items():
            if "Bullish" in detail or "bullish" in detail:
                st.markdown(f"- :green[{detail}]")
            elif "Bearish" in detail or "bearish" in detail:
                st.markdown(f"- :red[{detail}]")
            else:
                st.markdown(f"- :orange[{detail}]")

    with col_right:
        st.subheader("Target Asset Allocation")

        # Donut chart
        fig_alloc = go.Figure(data=[go.Pie(
            labels=["Equity", "Debt", "Gold"],
            values=[regime.equity_pct, regime.debt_pct, regime.gold_pct],
            hole=0.55,
            marker_colors=["#1a73e8", "#4caf50", "#ffc107"],
            textinfo="label+percent",
            textfont_size=14,
        )])
        fig_alloc.update_layout(
            height=300,
            margin=dict(t=20, b=20, l=20, r=20),
            showlegend=False,
            annotations=[dict(text=f"{regime.equity_pct:.0f}%<br>Equity", x=0.5, y=0.5,
                             font_size=16, showarrow=False)]
        )
        st.plotly_chart(fig_alloc, use_container_width=True)

        # Equity sub-allocation
        st.markdown("**Equity Sub-Allocation:**")
        sub_cols = st.columns(3)
        sub_cols[0].metric("Large Cap", f"{regime.large_cap_pct}%")
        sub_cols[1].metric("Mid Cap", f"{regime.mid_cap_pct}%")
        sub_cols[2].metric("Small Cap", f"{regime.small_cap_pct}%")

    st.divider()

    # SIP and Lump Sum recommendations
    sip_col, lump_col = st.columns(2)

    with sip_col:
        st.subheader("SIP Recommendation")
        recommended_sip = base_sip * regime.sip_multiplier

        sip_color = "#00c853" if regime.sip_multiplier >= 1.5 else (
            "#4caf50" if regime.sip_multiplier >= 1.0 else (
                "#ff9800" if regime.sip_multiplier >= 0.75 else "#f44336"
            )
        )
        st.markdown(
            f'<div style="background:{sip_color}22; border-left:4px solid {sip_color}; '
            f'padding:15px; border-radius:8px;">'
            f'<h3 style="color:{sip_color}; margin:0;">{regime.sip_action}</h3>'
            f'<p style="margin:5px 0;">Multiplier: <b>{regime.sip_multiplier:.2f}x</b></p>'
            f'<p style="margin:5px 0;">Your base SIP: Rs {base_sip:,}</p>'
            f'<h3 style="margin:10px 0;">Invest: Rs {recommended_sip:,.0f} this month</h3>'
            f'</div>',
            unsafe_allow_html=True
        )

    with lump_col:
        st.subheader("Lump Sum Signal")
        lump_color = "#00c853" if regime.lumpsum_deploy_pct > 30 else (
            "#ff9800" if regime.lumpsum_deploy_pct > 0 else "#f44336"
        )
        deploy_amount = lump_sum_available * max(0, regime.lumpsum_deploy_pct) / 100

        st.markdown(
            f'<div style="background:{lump_color}22; border-left:4px solid {lump_color}; '
            f'padding:15px; border-radius:8px;">'
            f'<h3 style="color:{lump_color}; margin:0;">{regime.lumpsum_signal}</h3>'
            f'<p style="margin:5px 0;">Available: Rs {lump_sum_available:,}</p>'
            f'{"<h3 style=" + chr(34) + "margin:10px 0;" + chr(34) + ">Deploy: Rs " + f"{deploy_amount:,.0f}" + "</h3>" if deploy_amount > 0 else "<p><i>Hold cash / park in liquid fund</i></p>"}'
            f'</div>',
            unsafe_allow_html=True
        )

    st.divider()

    # Nifty chart with 200 DMA
    st.subheader("Nifty 50 with 200 DMA")
    dma_df = snapshot.get("dma_history", pd.DataFrame())
    if not dma_df.empty:
        fig_nifty = go.Figure()
        fig_nifty.add_trace(go.Scatter(
            x=dma_df.index, y=dma_df["Close"],
            name="Nifty 50", line=dict(color="#1a73e8", width=2)
        ))
        fig_nifty.add_trace(go.Scatter(
            x=dma_df.index, y=dma_df["DMA_200"],
            name="200 DMA", line=dict(color="#ff9800", width=1.5, dash="dash")
        ))
        fig_nifty.update_layout(
            height=400, margin=dict(t=10, b=10, l=10, r=10),
            xaxis_title="", yaxis_title="Price",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified"
        )
        st.plotly_chart(fig_nifty, use_container_width=True)

    # PE history chart
    pe_hist = snapshot.get("pe_history", pd.Series())
    if not pe_hist.empty:
        st.subheader("Nifty PE Ratio (Approximate)")
        fig_pe = go.Figure()
        fig_pe.add_trace(go.Scatter(
            x=pe_hist.index, y=pe_hist.values,
            name="Nifty PE", line=dict(color="#7c4dff", width=2),
            fill="tozeroy", fillcolor="rgba(124, 77, 255, 0.1)"
        ))
        # PE band lines
        for pe_val, label, color in [(15, "Undervalued", "#4caf50"), (18, "Fair Low", "#8bc34a"),
                                      (22, "Fair High", "#ff9800"), (25, "Expensive", "#f44336")]:
            fig_pe.add_hline(y=pe_val, line_dash="dot", line_color=color, opacity=0.5,
                            annotation_text=label, annotation_position="right")

        fig_pe.update_layout(
            height=350, margin=dict(t=10, b=10, l=10, r=10),
            xaxis_title="", yaxis_title="PE Ratio",
            hovermode="x unified"
        )
        st.plotly_chart(fig_pe, use_container_width=True)


# ===================== TAB 2: FUND SCORES =====================
with tab_funds:
    st.header("Fund Scores & Rankings")
    st.markdown("*Multi-factor scoring: Returns (30%) + Risk-Adjusted (25%) + Consistency (20%) + Drawdown (15%) + Cost (10%)*")

    with st.spinner("Fetching & scoring mutual funds..."):
        all_metrics = load_fund_metrics()
        scored = score_all_funds(all_metrics)

    if scored.empty:
        st.error("Could not fetch fund data. Check internet connection.")
    else:
        # Category filter
        categories = scored["category"].unique().tolist()
        cat_labels = {c: c.replace("_", " ").title() for c in categories}
        selected_cat = st.selectbox("Category", categories, format_func=lambda x: cat_labels.get(x, x))

        cat_df = scored[scored["category"] == selected_cat].copy()

        if not cat_df.empty:
            # Score bar chart
            fig_scores = go.Figure()

            colors = []
            for _, row in cat_df.iterrows():
                s = row.get("total_score", 0)
                if s >= 70:
                    colors.append("#00c853")
                elif s >= 60:
                    colors.append("#4caf50")
                elif s >= 40:
                    colors.append("#ff9800")
                else:
                    colors.append("#f44336")

            short_names = [str(n)[:35] for n in cat_df["name"].values]
            fig_scores.add_trace(go.Bar(
                x=cat_df["total_score"].values,
                y=short_names,
                orientation="h",
                marker_color=colors,
                text=[f"{s:.0f}" for s in cat_df["total_score"].values],
                textposition="outside",
            ))
            fig_scores.update_layout(
                height=max(300, len(cat_df) * 55),
                margin=dict(t=10, b=10, l=10, r=40),
                xaxis=dict(range=[0, 110], title="Score (0-100)"),
                yaxis=dict(autorange="reversed"),
            )
            # Score thresholds
            fig_scores.add_vline(x=60, line_dash="dot", line_color="green", opacity=0.4)
            fig_scores.add_vline(x=40, line_dash="dot", line_color="orange", opacity=0.4)
            st.plotly_chart(fig_scores, use_container_width=True)

            # Detailed table
            st.subheader("Detailed Metrics")
            display_cols = ["name", "current_nav", "total_score", "rating", "cagr_1yr", "cagr_3yr", "cagr_5yr",
                          "sharpe_3yr", "sortino_1yr", "max_drawdown_3yr",
                          "rolling_return_consistency", "volatility_1yr"]
            available_cols = [c for c in display_cols if c in cat_df.columns]
            display_df = cat_df[available_cols].copy()

            col_rename = {
                "name": "Fund Name", "current_nav": "NAV", "total_score": "Score", "rating": "Rating",
                "cagr_1yr": "1Y CAGR %", "cagr_3yr": "3Y CAGR %", "cagr_5yr": "5Y CAGR %",
                "sharpe_3yr": "Sharpe 3Y", "sortino_1yr": "Sortino 1Y",
                "max_drawdown_3yr": "Max DD 3Y %", "rolling_return_consistency": "Consistency %",
                "volatility_1yr": "Vol 1Y %"
            }
            display_df = display_df.rename(columns=col_rename)
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            # Score breakdown radar chart
            st.subheader("Score Breakdown")
            breakdown_cols = ["returns_score", "risk_adj_score", "consistency_score",
                            "drawdown_score", "cost_score"]
            if all(c in cat_df.columns for c in breakdown_cols):
                selected_fund = st.selectbox(
                    "Select fund for breakdown",
                    cat_df["name"].values
                )
                fund_row = cat_df[cat_df["name"] == selected_fund].iloc[0]

                categories_radar = ["Returns", "Risk-Adjusted", "Consistency", "Drawdown", "Cost"]
                values = [fund_row[c] for c in breakdown_cols]

                fig_radar = go.Figure(data=go.Scatterpolar(
                    r=values + [values[0]],
                    theta=categories_radar + [categories_radar[0]],
                    fill="toself",
                    fillcolor="rgba(26, 115, 232, 0.2)",
                    line=dict(color="#1a73e8", width=2),
                    name=selected_fund[:30],
                ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    height=400, margin=dict(t=40, b=40, l=60, r=60),
                    showlegend=False
                )
                st.plotly_chart(fig_radar, use_container_width=True)


# ===================== TAB 3: SIGNALS & ACTIONS =====================
with tab_signals:
    st.header("Investment Signals & Actions")

    with st.spinner("Generating signals..."):
        if "scored" not in dir() or scored.empty:
            all_metrics = load_fund_metrics()
            scored = score_all_funds(all_metrics)

        signals = generate_fund_signals(scored, regime)
        top_picks = get_top_picks(signals)
        exits = get_exit_alerts(signals)
        anti_panic = get_anti_panic_holds(signals)

    # Summary metrics
    enter_count = sum(1 for s in signals if s.signal in ("ENTER", "STRONG ENTER"))
    hold_count = sum(1 for s in signals if "HOLD" in s.signal)
    exit_count = sum(1 for s in signals if s.signal == "EXIT")

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Strong Enter / Enter", enter_count)
    mc2.metric("Hold", hold_count)
    mc3.metric("Exit", exit_count)
    mc4.metric("SIP Multiplier", f"{regime.sip_multiplier:.2f}x")

    st.divider()

    # Top Picks
    st.subheader("Top Picks by Category")
    if top_picks:
        for cat, picks in top_picks.items():
            cat_label = cat.replace("_", " ").title()
            with st.expander(f"{cat_label} ({len(picks)} picks)", expanded=True):
                for i, p in enumerate(picks):
                    signal_color = "#00c853" if "STRONG" in p.signal else "#4caf50"
                    recommended_sip_fund = base_sip * regime.sip_multiplier * p.allocation_pct / 100

                    nav_str = f"Rs {p.current_nav:,.2f}" if p.current_nav else "N/A"
                    cagr1_str = f"{p.cagr_1yr:+.1f}%" if p.cagr_1yr is not None else "N/A"
                    cagr3_str = f"{p.cagr_3yr:+.1f}%" if p.cagr_3yr is not None else "N/A"
                    cagr5_str = f"{p.cagr_5yr:+.1f}%" if p.cagr_5yr is not None else "N/A"
                    sharpe_str = f"{p.sharpe_3yr:.2f}" if p.sharpe_3yr is not None else "N/A"
                    maxdd_str = f"{p.max_drawdown_3yr:.1f}%" if p.max_drawdown_3yr is not None else "N/A"
                    vol_str = f"{p.volatility_1yr:.1f}%" if p.volatility_1yr is not None else "N/A"

                    st.markdown(
                        f'<div style="background:{signal_color}11; border-left:3px solid {signal_color}; '
                        f'padding:12px 15px; margin:5px 0; border-radius:5px;">'
                        f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                        f'<div><b style="color:{signal_color};">[{p.signal}]</b> '
                        f'<b>{p.name[:60]}</b></div>'
                        f'<div style="text-align:right;"><b style="font-size:1.1em;">NAV: {nav_str}</b></div>'
                        f'</div>'
                        f'<div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:8px; margin-top:8px; color:#555; font-size:0.85em;">'
                        f'<div>Score: <b>{p.score:.0f}</b></div>'
                        f'<div>1Y CAGR: <b>{cagr1_str}</b></div>'
                        f'<div>3Y CAGR: <b>{cagr3_str}</b></div>'
                        f'<div>5Y CAGR: <b>{cagr5_str}</b></div>'
                        f'<div>Sharpe(3Y): <b>{sharpe_str}</b></div>'
                        f'<div>Max DD(3Y): <b>{maxdd_str}</b></div>'
                        f'<div>Vol(1Y): <b>{vol_str}</b></div>'
                        f'<div>Alloc: <b>{p.allocation_pct:.1f}%</b></div>'
                        f'</div>'
                        f'<div style="margin-top:6px; color:#777; font-size:0.8em;">'
                        f'SIP: {p.sip_action}'
                        f'</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
    else:
        st.info("No ENTER signals in current market regime. This is normal in DEFENSIVE mode.")

    st.divider()

    # Exit Alerts
    if exits:
        st.subheader("Exit Alerts")
        for e in exits:
            st.markdown(
                f'<div style="background:#f4433611; border-left:3px solid #f44336; '
                f'padding:10px 15px; margin:5px 0; border-radius:5px;">'
                f'<b style="color:#f44336;">[EXIT]</b> '
                f'<b>{e.name[:60]}</b><br>'
                f'<span style="color:#666;">{e.reason}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

    # Anti-panic holds
    if anti_panic:
        st.subheader("Anti-Panic Holds (Prashant Jain Principle)")
        st.markdown("*These funds have low scores but the market is in a crash — hold & boost SIP instead of panic-selling.*")
        for h in anti_panic:
            st.markdown(
                f'<div style="background:#ff980011; border-left:3px solid #ff9800; '
                f'padding:10px 15px; margin:5px 0; border-radius:5px;">'
                f'<b style="color:#ff9800;">[HOLD - Anti-Panic]</b> '
                f'<b>{h.name[:60]}</b><br>'
                f'<span style="color:#666;">{h.reason}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.divider()

    # All signals table
    st.subheader("All Fund Signals")
    signals_data = []
    for s in signals:
        signals_data.append({
            "Fund": s.name[:50],
            "Category": s.category.replace("_", " ").title(),
            "NAV": f"Rs {s.current_nav:,.2f}" if s.current_nav else "N/A",
            "Score": s.score,
            "Signal": s.signal,
            "1Y CAGR": f"{s.cagr_1yr:.1f}%" if s.cagr_1yr is not None else "N/A",
            "3Y CAGR": f"{s.cagr_3yr:.1f}%" if s.cagr_3yr is not None else "N/A",
            "Sharpe 3Y": f"{s.sharpe_3yr:.2f}" if s.sharpe_3yr is not None else "N/A",
            "Max DD 3Y": f"{s.max_drawdown_3yr:.1f}%" if s.max_drawdown_3yr is not None else "N/A",
            "SIP Action": s.sip_action,
            "Alloc %": f"{s.allocation_pct:.1f}%",
        })
    signals_df = pd.DataFrame(signals_data)
    st.dataframe(signals_df, use_container_width=True, hide_index=True)


# ===================== TAB 4: ENTRY TIMING =====================
with tab_entry:
    st.header("Entry Timing Dashboard")
    st.markdown(
        "*Should you enter this fund today, next week, or skip it? "
        "Combines NAV technicals, momentum, and relative strength into an Entry Score.*"
    )

    entry_mode = st.radio("View", ["All Funds Overview", "Single Fund Deep Dive"], horizontal=True, key="entry_mode")

    if entry_mode == "All Funds Overview":
        if st.button("Analyze All Funds", type="primary", key="entry_all_run"):
            nav_data = {}
            total_funds = sum(len(v) for v in config.FUND_UNIVERSE.values())
            progress = st.progress(0, text="Fetching NAV data for all 32 funds...")
            done = 0

            for cat, funds in config.FUND_UNIVERSE.items():
                nav_data[cat] = {}
                for f in funds:
                    nav_df = load_nav_for_fund(f["code"])
                    if not nav_df.empty:
                        nav_data[cat][f["name"]] = nav_df
                    done += 1
                    progress.progress(done / total_funds, text=f"Fetching {f['name'][:30]}...")
            progress.empty()

            with st.spinner("Computing entry timing signals..."):
                results = analyze_all_funds_entry(nav_data)
                summary = get_entry_summary(results)

            if not results:
                st.error("Could not analyze any funds.")
            else:
                # Summary cards
                s1, s2, s3, s4, s5 = st.columns(5)
                s1.metric("Total Funds", summary["total"])
                s2.metric("Strong Buy", summary["strong_buy"], delta=None)
                s3.metric("Buy", summary["buy"], delta=None)
                s4.metric("Wait", summary["wait"], delta=None)
                s5.metric("Avoid", summary["avoid"], delta=None)

                st.markdown(f"**Average Entry Score:** {summary['avg_entry_score']}/100 | "
                            f"**Best Category for Entry:** {summary['best_category']}")
                st.divider()

                # Entry signal color map (includes debt-specific signals)
                signal_colors = {
                    "STRONG BUY": "#00c853", "BUY": "#4caf50",
                    "WAIT": "#ff9800", "AVOID": "#f44336",
                    "PARK HERE": "#1a73e8", "GOOD ENTRY": "#4caf50",
                    "REVIEW": "#ff9800", "NO DATA": "#999",
                }

                # Group by signal (equity signals first, then debt signals)
                for signal_label in ["STRONG BUY", "BUY", "PARK HERE", "GOOD ENTRY",
                                     "WAIT", "REVIEW", "AVOID"]:
                    group = [r for r in results if r.entry_signal == signal_label]
                    if not group:
                        continue
                    color = signal_colors.get(signal_label, "#666")
                    st.subheader(f"{signal_label} ({len(group)} funds)")

                    for r in group:
                        cat_label = r.category.replace("_", " ").title()
                        reasons_str = " | ".join(r.reasons[:3])
                        st.markdown(
                            f'<div style="background:{color}11; border-left:3px solid {color}; '
                            f'padding:12px 15px; margin:5px 0; border-radius:5px;">'
                            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                            f'<div><b style="color:{color};">[{r.entry_signal}]</b> '
                            f'<b>{r.fund_name[:55]}</b> <small style="color:#888;">({cat_label})</small></div>'
                            f'<div style="text-align:right;"><b style="font-size:1.2em;">'
                            f'Score: {r.entry_score:.0f}</b>/100</div>'
                            f'</div>'
                            f'<div style="display:grid; grid-template-columns: repeat(5, 1fr); gap:6px; margin-top:8px; color:#555; font-size:0.82em;">'
                            f'<div>NAV: <b>Rs {r.current_nav}</b></div>'
                            f'<div>vs 200-DMA: <b>{r.pct_vs_200dma:+.1f}%</b></div>'
                            f'<div>From 52W High: <b>{r.drawdown_from_52w_high:+.1f}%</b></div>'
                            f'<div>1M: <b>{r.return_1m:+.1f}%</b></div>'
                            f'<div>1Y: <b>{r.return_1y:+.1f}%</b></div>'
                            f'</div>'
                            f'<div style="margin-top:6px; color:#777; font-size:0.78em;">{reasons_str}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                st.divider()

                # Scatter: Entry Score vs 1Y Return by Category
                st.subheader("Entry Score vs 1-Year Return")
                scatter_data = []
                for r in results:
                    if r.entry_signal != "NO DATA":
                        scatter_data.append({
                            "Fund": r.fund_name[:30],
                            "Category": r.category.replace("_", " ").title(),
                            "Entry Score": r.entry_score,
                            "1Y Return %": r.return_1y,
                            "Signal": r.entry_signal,
                        })
                if scatter_data:
                    sdf = pd.DataFrame(scatter_data)
                    fig_entry_scatter = px.scatter(sdf, x="1Y Return %", y="Entry Score",
                        color="Category", hover_name="Fund",
                        color_discrete_sequence=px.colors.qualitative.Set2)
                    fig_entry_scatter.update_traces(marker=dict(size=12))
                    fig_entry_scatter.add_hline(y=55, line_dash="dot", line_color="green",
                        annotation_text="BUY threshold", opacity=0.4)
                    fig_entry_scatter.add_hline(y=40, line_dash="dot", line_color="orange",
                        annotation_text="WAIT threshold", opacity=0.4)
                    fig_entry_scatter.update_layout(height=450, margin=dict(t=10, b=10, l=10, r=10))
                    st.plotly_chart(fig_entry_scatter, use_container_width=True)

                # Full data table
                st.subheader("Full Entry Timing Data")
                table_rows = []
                for r in results:
                    table_rows.append({
                        "Fund": r.fund_name[:40],
                        "Category": r.category.replace("_", " ").title(),
                        "Signal": r.entry_signal,
                        "Entry Score": r.entry_score,
                        "NAV": r.current_nav,
                        "vs 200-DMA %": r.pct_vs_200dma,
                        "vs 50-DMA %": r.pct_vs_50dma,
                        "52W High DD %": r.drawdown_from_52w_high,
                        "1M Ret %": r.return_1m,
                        "3M Ret %": r.return_3m,
                        "1Y Ret %": r.return_1y,
                        "Peer Rank": r.relative_strength_vs_peers,
                        "Val Score": r.valuation_score,
                        "Mom Score": r.momentum_score,
                        "Trend Score": r.trend_score,
                    })
                st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        else:
            st.info(
                "Click **Analyze All Funds** to scan all 32 funds and rank them by entry attractiveness.\n\n"
                "**How Entry Score works:**\n"
                "- **Valuation (40%):** NAV vs 200-DMA + distance from 52-week high (deeper discount = higher score)\n"
                "- **Momentum (30%):** Contrarian — recent dips score higher (SIP buying opportunity)\n"
                "- **Trend (30%):** Long-term health — 1Y return + golden cross + peer ranking\n\n"
                "**Signals:** STRONG BUY (70+) | BUY (55-70) | WAIT (40-55) | AVOID (<40)"
            )

    else:  # Single Fund Deep Dive
        all_funds_list = []
        for cat, funds in config.FUND_UNIVERSE.items():
            for f in funds:
                all_funds_list.append({
                    "name": f["name"], "code": f["code"], "category": cat,
                    "label": f"{f['name']}  ({cat.replace('_',' ').title()})"
                })

        sel_label = st.selectbox("Select Fund", [f["label"] for f in all_funds_list], key="entry_fund_sel")
        sel_fund = next(f for f in all_funds_list if f["label"] == sel_label)

        if st.button("Analyze Entry Timing", type="primary", key="entry_single_run"):
            with st.spinner(f"Analyzing {sel_fund['name'][:40]}..."):
                nav_df = load_nav_for_fund(sel_fund["code"])

                # Also get peer data for relative strength
                peer_1y = {}
                for pf in config.FUND_UNIVERSE.get(sel_fund["category"], []):
                    pnav = load_nav_for_fund(pf["code"])
                    if not pnav.empty and len(pnav) >= 252:
                        peer_1y[pf["name"]] = (pnav["nav"].iloc[-1] / pnav["nav"].iloc[-252] - 1) * 100

                peer_series = pd.Series(peer_1y) if peer_1y else None
                r = analyze_entry_timing(nav_df, sel_fund["name"], sel_fund["code"],
                                          sel_fund["category"], peer_series)

            if r.entry_signal == "NO DATA":
                st.error("Could not fetch NAV data for this fund.")
            else:
                # Signal banner
                signal_colors = {"STRONG BUY": "#00c853", "BUY": "#4caf50",
                                 "WAIT": "#ff9800", "AVOID": "#f44336",
                                 "PARK HERE": "#1a73e8", "GOOD ENTRY": "#4caf50",
                                 "REVIEW": "#ff9800"}
                color = signal_colors.get(r.entry_signal, "#666")
                is_debt = sel_fund["category"] in ("debt_short",)

                st.markdown(
                    f'<div style="background:{color}15; border:2px solid {color}; '
                    f'padding:20px; border-radius:10px; text-align:center; margin-bottom:20px;">'
                    f'<h2 style="color:{color}; margin:0;">{r.entry_signal}</h2>'
                    f'<p style="font-size:1.3em; margin:5px 0;">Entry Score: <b>{r.entry_score:.0f}</b> / 100</p>'
                    f'<p style="color:#666;">{r.fund_name}</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                # Key metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Current NAV", f"Rs {r.current_nav}", f"as of {r.nav_date}")
                m2.metric("vs 200-DMA", f"{r.pct_vs_200dma:+.1f}%",
                          "Below (good)" if r.pct_vs_200dma < 0 else "Above")
                m3.metric("From 52W High", f"{r.drawdown_from_52w_high:+.1f}%",
                          f"High: Rs {r.high_52w}")
                m4.metric("Peer Rank", f"{r.relative_strength_vs_peers:.0f}th pctl",
                          "Top quartile" if r.relative_strength_vs_peers > 75 else (
                              "Bottom quartile" if r.relative_strength_vs_peers < 25 else ""))

                m5, m6, m7, m8 = st.columns(4)
                m5.metric("1-Month", f"{r.return_1m:+.1f}%")
                m6.metric("3-Month", f"{r.return_3m:+.1f}%")
                m7.metric("6-Month", f"{r.return_6m:+.1f}%")
                m8.metric("1-Year", f"{r.return_1y:+.1f}%")

                st.divider()

                # Score breakdown
                st.subheader("Score Breakdown")
                score_col1, score_col2 = st.columns([1, 1])

                with score_col1:
                    # Radar chart — labels differ for debt vs equity
                    if is_debt:
                        radar_labels = ["Yield (35%)", "Credit (40%)", "Trend (25%)", "Yield (35%)"]
                    else:
                        radar_labels = ["Valuation (40%)", "Momentum (30%)", "Trend (30%)", "Valuation (40%)"]
                    fig_radar = go.Figure(data=go.Scatterpolar(
                        r=[r.valuation_score, r.momentum_score, r.trend_score, r.valuation_score],
                        theta=radar_labels,
                        fill="toself",
                        fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.18)",
                        line=dict(color=color, width=2),
                    ))
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                        height=350, margin=dict(t=20, b=20, l=60, r=60), showlegend=False)
                    st.plotly_chart(fig_radar, use_container_width=True)

                with score_col2:
                    st.markdown("**Sub-Score Details:**")
                    if is_debt:
                        sub_scores = [
                            ("Yield Consistency", r.valuation_score,
                             f"Annualized yield stable across 1M/3M/6M/1Y windows"),
                            ("Credit Quality", r.momentum_score,
                             f"Based on worst daily/weekly losses — proxy for credit events"),
                            ("Trend", r.trend_score,
                             f"1Y: {r.return_1y:+.1f}%, Peer rank: {r.relative_strength_vs_peers:.0f}th pctl"),
                        ]
                    else:
                        sub_scores = [
                            ("Valuation", r.valuation_score,
                             f"NAV is {r.pct_vs_200dma:+.1f}% vs 200-DMA, {r.drawdown_from_52w_high:+.1f}% from peak"),
                            ("Momentum", r.momentum_score,
                             f"1M: {r.return_1m:+.1f}%, 3M: {r.return_3m:+.1f}% (contrarian: dips score higher)"),
                            ("Trend", r.trend_score,
                             f"1Y: {r.return_1y:+.1f}%, Peer rank: {r.relative_strength_vs_peers:.0f}th pctl"),
                        ]
                    for label, score, desc in sub_scores:
                        bar_color = "#00c853" if score >= 60 else ("#ff9800" if score >= 40 else "#f44336")
                        st.markdown(
                            f'<div style="margin:8px 0;">'
                            f'<b>{label}:</b> {score:.0f}/100<br>'
                            f'<div style="background:#e0e0e0; border-radius:4px; height:12px; width:100%;">'
                            f'<div style="background:{bar_color}; border-radius:4px; height:12px; width:{score}%;"></div>'
                            f'</div>'
                            f'<small style="color:#777;">{desc}</small>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                st.divider()

                # Reasoning
                st.subheader("Analysis")
                for reason in r.reasons:
                    st.markdown(f"- {reason}")

                # NAV chart with DMAs
                if not nav_df.empty and len(nav_df) > 200:
                    st.subheader("NAV with Moving Averages")
                    chart_df = nav_df.copy()
                    chart_df["50-DMA"] = chart_df["nav"].rolling(50).mean()
                    chart_df["200-DMA"] = chart_df["nav"].rolling(200).mean()
                    # Show last 2 years
                    chart_df = chart_df.iloc[-504:]

                    fig_nav_entry = go.Figure()
                    fig_nav_entry.add_trace(go.Scatter(x=chart_df.index, y=chart_df["nav"],
                        name="NAV", line=dict(color="#1a73e8", width=2)))
                    fig_nav_entry.add_trace(go.Scatter(x=chart_df.index, y=chart_df["50-DMA"],
                        name="50-DMA", line=dict(color="#ff9800", width=1.5, dash="dash")))
                    fig_nav_entry.add_trace(go.Scatter(x=chart_df.index, y=chart_df["200-DMA"],
                        name="200-DMA", line=dict(color="#f44336", width=1.5, dash="dot")))
                    fig_nav_entry.update_layout(height=400, margin=dict(t=10, b=10, l=10, r=10),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        hovermode="x unified")
                    st.plotly_chart(fig_nav_entry, use_container_width=True)

                # Action recommendation
                st.subheader("What Should You Do?")
                if r.entry_signal == "PARK HERE":
                    st.info(
                        "**PARK HERE** — This debt fund is delivering consistent yields with excellent "
                        "credit stability. Safe for parking surplus cash, emergency funds, or as the "
                        "debt portion of your portfolio. Entry timing doesn't matter much for quality "
                        "short-term debt funds — start anytime."
                    )
                elif r.entry_signal == "GOOD ENTRY":
                    st.info(
                        "**GOOD ENTRY** — Decent debt fund for parking money. Yields are acceptable "
                        "and credit quality looks fine. Can use for short-term goals or as portfolio ballast."
                    )
                elif r.entry_signal == "REVIEW":
                    st.warning(
                        "**REVIEW** — Something needs attention. Check for possible credit quality "
                        "concerns, declining yields, or peer underperformance. Consider switching to "
                        "a better-rated debt fund in the same category."
                    )
                elif r.entry_signal == "STRONG BUY":
                    st.success(
                        "**STRONG BUY** — This fund is at an attractive entry point. "
                        "Consider starting or boosting your SIP, or deploying lump sum if available. "
                        "The combination of discounted NAV, recent correction, and healthy long-term trend "
                        "makes this a high-conviction entry."
                    )
                elif r.entry_signal == "BUY":
                    st.success(
                        "**BUY** — Good entry conditions. Continue or start SIP at normal amounts. "
                        "The fund shows reasonable valuation and acceptable momentum."
                    )
                elif r.entry_signal == "WAIT":
                    st.warning(
                        "**WAIT** — Conditions are neutral. If you already have SIP running, continue as normal. "
                        "For new entry, consider waiting for a dip or spreading entry over 2-3 months via STP."
                    )
                else:
                    st.error(
                        "**AVOID** — Entry conditions are unfavorable right now. The fund may be overheated "
                        "or underperforming peers. Look at alternatives in the same category, or wait for "
                        "better conditions. If you hold this fund, don't panic-sell — just pause fresh investment."
                    )


# ===================== TAB 5: FUND EXPLORER =====================
with tab_explorer:
    st.header("Fund Explorer")
    st.markdown("*Explore individual fund NAV history and performance*")

    # Build fund list from universe
    all_funds = []
    for cat, funds in config.FUND_UNIVERSE.items():
        for f in funds:
            all_funds.append(f"{f['name']} ({cat.replace('_', ' ').title()})")

    selected_fund_name = st.selectbox("Select Fund", all_funds)

    # Find the scheme code
    selected_code = None
    selected_short_name = ""
    for cat, funds in config.FUND_UNIVERSE.items():
        for f in funds:
            full_name = f"{f['name']} ({cat.replace('_', ' ').title()})"
            if full_name == selected_fund_name:
                selected_code = f["code"]
                selected_short_name = f["name"]
                break

    if selected_code:
        with st.spinner(f"Loading {selected_short_name}..."):
            nav_df = load_nav_for_fund(selected_code)

        if nav_df.empty:
            st.warning("No NAV data available for this fund.")
        else:
            # NAV chart
            fig_nav = go.Figure()
            fig_nav.add_trace(go.Scatter(
                x=nav_df.index, y=nav_df["nav"],
                name="NAV", line=dict(color="#1a73e8", width=2),
                fill="tozeroy", fillcolor="rgba(26, 115, 232, 0.08)"
            ))
            # Add moving averages
            if len(nav_df) > 50:
                nav_df["MA50"] = nav_df["nav"].rolling(50).mean()
                fig_nav.add_trace(go.Scatter(
                    x=nav_df.index, y=nav_df["MA50"],
                    name="50-Day MA", line=dict(color="#ff9800", width=1, dash="dash")
                ))
            if len(nav_df) > 200:
                nav_df["MA200"] = nav_df["nav"].rolling(200).mean()
                fig_nav.add_trace(go.Scatter(
                    x=nav_df.index, y=nav_df["MA200"],
                    name="200-Day MA", line=dict(color="#f44336", width=1, dash="dash")
                ))

            fig_nav.update_layout(
                title=selected_short_name[:60],
                height=450, margin=dict(t=40, b=10, l=10, r=10),
                xaxis_title="", yaxis_title="NAV",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified"
            )
            st.plotly_chart(fig_nav, use_container_width=True)

            # Performance metrics
            if len(nav_df) >= 252:
                from services.nav_fetcher import compute_fund_metrics
                metrics = compute_fund_metrics(nav_df)

                if metrics:
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    mc1.metric("1Y CAGR", f"{metrics.get('cagr_1yr', 'N/A')}%")
                    mc2.metric("3Y CAGR", f"{metrics.get('cagr_3yr', 'N/A')}%")
                    mc3.metric("5Y CAGR", f"{metrics.get('cagr_5yr', 'N/A')}%")
                    mc4.metric("Current NAV", f"{metrics.get('current_nav', 'N/A')}")

                    mc5, mc6, mc7, mc8 = st.columns(4)
                    mc5.metric("Sharpe (3Y)", f"{metrics.get('sharpe_3yr', 'N/A')}")
                    mc6.metric("Sortino (1Y)", f"{metrics.get('sortino_1yr', 'N/A')}")
                    mc7.metric("Max DD (3Y)", f"{metrics.get('max_drawdown_3yr', 'N/A')}%")
                    mc8.metric("Consistency", f"{metrics.get('rolling_return_consistency', 'N/A')}%")

            # Rolling returns chart
            if len(nav_df) > 252:
                st.subheader("Rolling 1-Year Returns")
                rolling_ret = nav_df["nav"].pct_change(252) * 100
                rolling_ret = rolling_ret.dropna()

                fig_roll = go.Figure()
                colors_roll = ["#00c853" if v > 0 else "#f44336" for v in rolling_ret.values]
                fig_roll.add_trace(go.Bar(
                    x=rolling_ret.index, y=rolling_ret.values,
                    marker_color=colors_roll, name="Rolling 1Y Return %"
                ))
                fig_roll.add_hline(y=0, line_color="gray", line_width=1)
                fig_roll.update_layout(
                    height=300, margin=dict(t=10, b=10, l=10, r=10),
                    xaxis_title="", yaxis_title="Return %",
                    showlegend=False
                )
                st.plotly_chart(fig_roll, use_container_width=True)

            # Drawdown chart
            if len(nav_df) > 30:
                st.subheader("Drawdown from Peak")
                cummax = nav_df["nav"].cummax()
                drawdown = (nav_df["nav"] / cummax - 1) * 100

                fig_dd = go.Figure()
                fig_dd.add_trace(go.Scatter(
                    x=drawdown.index, y=drawdown.values,
                    fill="tozeroy", fillcolor="rgba(244, 67, 54, 0.15)",
                    line=dict(color="#f44336", width=1),
                    name="Drawdown %"
                ))
                fig_dd.update_layout(
                    height=250, margin=dict(t=10, b=10, l=10, r=10),
                    xaxis_title="", yaxis_title="Drawdown %",
                    showlegend=False
                )
                st.plotly_chart(fig_dd, use_container_width=True)


# ===================== TAB 6: DATA VERIFICATION =====================
with tab_verify:
    st.header("Data Verification")
    st.markdown("*Validates that all data used for calculations is correct and fresh*")

    if st.button("Run Verification Checks", type="primary"):
        with st.spinner("Running verification checks (validating market data, scheme codes, NAV cache)..."):
            # Get fund metrics if available
            try:
                fund_metrics = load_fund_metrics()
            except Exception:
                fund_metrics = None

            report = run_full_verification(
                snapshot=snapshot,
                all_metrics=fund_metrics if fund_metrics is not None and not fund_metrics.empty else None,
                check_mfapi=True,
            )

        # Summary metrics
        vc1, vc2, vc3, vc4 = st.columns(4)
        vc1.metric("Total Checks", report.total)
        vc2.metric("Passed", report.pass_count, delta=None)
        vc3.metric("Warnings", report.warn_count, delta=None)
        vc4.metric("Failed", report.fail_count, delta=None)

        st.divider()

        # Show failures first
        fail_checks = [c for c in report.checks if c.status == "FAIL"]
        warn_checks = [c for c in report.checks if c.status == "WARN"]
        pass_checks = [c for c in report.checks if c.status == "PASS"]

        if fail_checks:
            st.subheader("Failures")
            for c in fail_checks:
                st.markdown(
                    f'<div style="background:#f4433611; border-left:3px solid #f44336; '
                    f'padding:10px 15px; margin:5px 0; border-radius:5px;">'
                    f'<b style="color:#f44336;">[FAIL]</b> <b>{c.name}</b><br>'
                    f'<span style="color:#666; white-space:pre-wrap;">{c.message}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        if warn_checks:
            st.subheader("Warnings")
            for c in warn_checks:
                st.markdown(
                    f'<div style="background:#ff980011; border-left:3px solid #ff9800; '
                    f'padding:10px 15px; margin:5px 0; border-radius:5px;">'
                    f'<b style="color:#ff9800;">[WARN]</b> <b>{c.name}</b><br>'
                    f'<span style="color:#666; white-space:pre-wrap;">{c.message}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        if pass_checks:
            with st.expander(f"Passed Checks ({len(pass_checks)})", expanded=False):
                for c in pass_checks:
                    st.markdown(
                        f'<div style="background:#00c85311; border-left:3px solid #00c853; '
                        f'padding:8px 12px; margin:3px 0; border-radius:5px;">'
                        f'<b style="color:#00c853;">[PASS]</b> <b>{c.name}</b> — '
                        f'<span style="color:#666;">{c.message}</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

        # Overall verdict
        st.divider()
        if report.fail_count == 0 and report.warn_count == 0:
            st.success("All checks passed! Data appears reliable.")
        elif report.fail_count == 0:
            st.warning(f"No critical failures, but {report.warn_count} warning(s). Review above.")
        else:
            st.error(f"{report.fail_count} check(s) FAILED. Data may be unreliable — review and fix before trusting results.")

        # Raw data snapshot for manual verification
        st.subheader("Raw Market Data (for manual cross-check)")
        st.markdown("*Compare these values with [NSE India](https://www.nseindia.com/) or [Google Finance](https://www.google.com/finance/quote/NIFTY_50:INDEXNSE)*")

        raw_data = {
            "Field": ["Nifty 50", "Nifty PE (approx)", "200 DMA", "% Above 200 DMA",
                      "Trend", "India VIX", "USD/INR", "Crude Oil (WTI)",
                      "Drawdown from 52W High", "Data Date"],
            "Value": [
                f"{snapshot.get('nifty_price', 'N/A'):,.2f}" if isinstance(snapshot.get('nifty_price'), (int, float)) else "N/A",
                f"{snapshot.get('nifty_pe', 'N/A'):.2f}" if isinstance(snapshot.get('nifty_pe'), (int, float)) else "N/A",
                f"{snapshot.get('nifty_200dma', 'N/A'):,.2f}" if isinstance(snapshot.get('nifty_200dma'), (int, float)) else "N/A",
                f"{snapshot.get('pct_above_200dma', 'N/A'):.2f}%" if isinstance(snapshot.get('pct_above_200dma'), (int, float)) else "N/A",
                snapshot.get('trend', 'N/A'),
                f"{snapshot.get('india_vix', 'N/A'):.2f}" if isinstance(snapshot.get('india_vix'), (int, float)) else "N/A",
                f"{snapshot.get('usdinr', 'N/A'):.2f}" if isinstance(snapshot.get('usdinr'), (int, float)) else "N/A",
                f"${snapshot.get('crude_oil', 'N/A'):.2f}" if isinstance(snapshot.get('crude_oil'), (int, float)) else "N/A",
                f"{snapshot.get('drawdown_from_52w_high', 'N/A'):.2f}%" if isinstance(snapshot.get('drawdown_from_52w_high'), (int, float)) else "N/A",
                snapshot.get('date', 'N/A'),
            ],
            "Source": ["Yahoo Finance (^NSEI)", "Approximated (anchor: PE=21.5 on 2026-04-01)",
                      "Computed (200-day rolling avg)", "Computed", "Computed (price vs 200 DMA + slope)",
                      "Yahoo Finance (^INDIAVIX)", "Yahoo Finance (USDINR=X)",
                      "Yahoo Finance (CL=F)", "Computed (252-day rolling max)", "Yahoo Finance"],
        }
        st.dataframe(pd.DataFrame(raw_data), use_container_width=True, hide_index=True)
    else:
        st.info("Click 'Run Verification Checks' to validate all data sources, ranges, freshness, and scheme codes.")


# ===================== TAB 7: BACKTEST =====================
with tab_backtest:
    st.header("Strategy Backtest & Analysis")

    bt_mode = st.radio(
        "Backtest Mode",
        ["PE-Signal Strategy (Nifty)", "Individual Fund SIP", "Category Comparison",
         "Custom Portfolio", "Analysis Tools"],
        horizontal=True,
    )

    bt_sip = st.sidebar.number_input("Backtest SIP (Rs)", value=10000, step=1000,
                                      min_value=500, key="bt_sip")

    # ── Helper: build fund list ──
    def _build_fund_list():
        funds = []
        for cat, flist in config.FUND_UNIVERSE.items():
            for f in flist:
                funds.append({"name": f["name"], "code": f["code"],
                              "category": cat, "label": f"{f['name']}  ({cat.replace('_',' ').title()})"})
        return funds
    _all_funds = _build_fund_list()

    # ================================================================
    # MODE 1: PE-Signal Strategy (Nifty) — existing behaviour
    # ================================================================
    if bt_mode == "PE-Signal Strategy (Nifty)":
        st.markdown("*Compares PE-based SIP modulation vs naive fixed SIP on Nifty 50 index (2008-present)*")

        if st.button("Run Nifty PE-Signal Backtest", type="primary", key="bt_nifty"):
            try:
                with st.spinner("Fetching Nifty history & computing PE..."):
                    nifty_df = fetch_nifty_long_history()
                    pe_series = approximate_pe_history(nifty_df)

                    monthly = nifty_df.resample("ME").last()
                    monthly_pe = pe_series.resample("ME").last()
                    start_date = pd.Timestamp("2008-01-01")
                    monthly = monthly[monthly.index >= start_date]
                    monthly_pe = monthly_pe[monthly_pe.index >= start_date]

                    naive_units = signal_units = 0
                    naive_invested = signal_invested = 0
                    naive_history, signal_history = [], []

                    for date, row in monthly.iterrows():
                        if date not in monthly_pe.index:
                            continue
                        price = row["Close"]
                        pe = monthly_pe.loc[date]
                        if pd.isna(pe) or pe <= 0 or pd.isna(price) or price <= 0:
                            continue
                        naive_units += bt_sip / price
                        naive_invested += bt_sip
                        naive_history.append({"date": date, "value": naive_units * price,
                                              "invested": naive_invested})
                        mult = get_sip_multiplier_simple(pe)
                        sig_sip = bt_sip * mult
                        signal_units += sig_sip / price
                        signal_invested += sig_sip
                        signal_history.append({"date": date, "value": signal_units * price,
                                               "invested": signal_invested, "pe": pe,
                                               "multiplier": mult, "zone": get_pe_zone(pe)})

                    naive_df_bt = pd.DataFrame(naive_history)
                    signal_df_bt = pd.DataFrame(signal_history)
                    total_naive = naive_df_bt["invested"].iloc[-1]
                    total_signal = signal_df_bt["invested"].iloc[-1]
                    scale = total_naive / total_signal if total_signal > 0 else 1
                    years = len(naive_df_bt) / 12
                    naive_final = naive_df_bt["value"].iloc[-1]
                    signal_final = signal_df_bt["value"].iloc[-1] * scale
                    naive_cagr = (naive_final / total_naive) ** (1/years) - 1
                    signal_cagr = (signal_final / total_naive) ** (1/years) - 1
                    alpha = (signal_cagr - naive_cagr) * 100

                rc1, rc2, rc3 = st.columns(3)
                rc1.metric("Naive SIP CAGR", f"{naive_cagr*100:.2f}%")
                rc2.metric("PE-Signal SIP CAGR", f"{signal_cagr*100:.2f}%", f"+{alpha:.2f}% alpha")
                rc3.metric("Period", f"{years:.1f} years")
                vc1, vc2 = st.columns(2)
                vc1.metric("Naive Final Value", f"Rs {naive_final:,.0f}", f"on Rs {total_naive:,.0f} invested")
                vc2.metric("Signal Final Value", f"Rs {signal_final:,.0f}", f"on Rs {total_naive:,.0f} invested")
                st.divider()

                fig_bt = go.Figure()
                fig_bt.add_trace(go.Scatter(x=naive_df_bt["date"], y=naive_df_bt["value"],
                    name="Naive Fixed SIP", line=dict(color="#999", width=2)))
                fig_bt.add_trace(go.Scatter(x=signal_df_bt["date"], y=signal_df_bt["value"] * scale,
                    name="PE-Signal SIP", line=dict(color="#1a73e8", width=2)))
                fig_bt.add_trace(go.Scatter(x=naive_df_bt["date"], y=naive_df_bt["invested"],
                    name="Amount Invested", line=dict(color="#ccc", width=1, dash="dot")))
                fig_bt.update_layout(title="Portfolio Value Over Time", height=450,
                    margin=dict(t=40, b=10, l=10, r=10), xaxis_title="", yaxis_title="Value (Rs)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    hovermode="x unified")
                st.plotly_chart(fig_bt, use_container_width=True)

                # PE + Multiplier chart
                st.subheader("PE Zones & SIP Multiplier Over Time")
                fig_pe_bt = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.6, 0.4], subplot_titles=["Nifty PE Ratio", "SIP Multiplier"])
                fig_pe_bt.add_trace(go.Scatter(x=signal_df_bt["date"], y=signal_df_bt["pe"],
                    name="PE", line=dict(color="#7c4dff", width=2)), row=1, col=1)
                for pe_val, label, color in [(15, "Cheap", "#4caf50"), (22, "Expensive", "#f44336"),
                                              (25, "Bubble", "#d32f2f")]:
                    fig_pe_bt.add_hline(y=pe_val, line_dash="dot", line_color=color, opacity=0.4, row=1, col=1)
                zone_colors = {"DEEP_VALUE": "#1b5e20", "UNDERVALUED": "#4caf50",
                    "FAIR_LOWER": "#8bc34a", "FAIR_UPPER": "#ff9800",
                    "EXPENSIVE": "#ff5722", "BUBBLE": "#f44336"}
                mult_colors = [zone_colors.get(z, "#999") for z in signal_df_bt["zone"]]
                fig_pe_bt.add_trace(go.Bar(x=signal_df_bt["date"], y=signal_df_bt["multiplier"],
                    name="Multiplier", marker_color=mult_colors), row=2, col=1)
                fig_pe_bt.add_hline(y=1.0, line_dash="dash", line_color="gray", row=2, col=1)
                fig_pe_bt.update_layout(height=500, margin=dict(t=40, b=10, l=10, r=10), showlegend=False)
                st.plotly_chart(fig_pe_bt, use_container_width=True)

                st.subheader("Time Spent in Each PE Zone")
                zone_counts = signal_df_bt["zone"].value_counts()
                fig_zone = go.Figure(data=[go.Pie(
                    labels=[config.PE_BANDS.get(z, {}).get("label", z) for z in zone_counts.index],
                    values=zone_counts.values,
                    marker_colors=[zone_colors.get(z, "#999") for z in zone_counts.index],
                    hole=0.4, textinfo="label+percent")])
                fig_zone.update_layout(height=350, margin=dict(t=10, b=10, l=10, r=10))
                st.plotly_chart(fig_zone, use_container_width=True)

            except Exception as e:
                st.error(f"**Backtest failed:** `{e}`\n\nThis is likely due to Yahoo Finance rate-limiting. Please wait a minute and try again.")

    # ================================================================
    # MODE 2: Individual Fund SIP Backtest
    # ================================================================
    elif bt_mode == "Individual Fund SIP":
        st.markdown("*Backtest a monthly SIP on any individual mutual fund using actual NAV history from MFAPI*")

        sel_fund_label = st.selectbox("Select Fund", [f["label"] for f in _all_funds], key="bt_fund_sel")
        sel_fund = next(f for f in _all_funds if f["label"] == sel_fund_label)

        bt_period = st.selectbox("SIP Period", ["Max Available", "10 Years", "5 Years", "3 Years", "1 Year"],
                                  key="bt_period")
        period_map = {"Max Available": None, "10 Years": 10, "5 Years": 5, "3 Years": 3, "1 Year": 1}

        if st.button("Run Fund SIP Backtest", type="primary", key="bt_fund_run"):
            with st.spinner(f"Fetching NAV history for {sel_fund['name'][:40]}..."):
                nav_df = load_nav_for_fund(sel_fund["code"])

            if nav_df.empty:
                st.error("Could not fetch NAV data for this fund.")
            else:
                result = backtest_fund_sip(nav_df, bt_sip, period_map[bt_period])
                if "error" in result:
                    st.warning(result["error"])
                else:
                    st.success(f"SIP Backtest: {sel_fund['name'][:50]}")

                    # Key metrics
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total Invested", f"Rs {result['total_invested']:,.0f}")
                    m2.metric("Current Value", f"Rs {result['final_value']:,.0f}")
                    m3.metric("XIRR (CAGR)", f"{result['xirr_approx']}%")
                    m4.metric("Absolute Return", f"{result['absolute_return_pct']}%")

                    m5, m6, m7, m8 = st.columns(4)
                    m5.metric("Max Drawdown", f"{result['max_drawdown_pct']}%")
                    m6.metric("Rupee Cost Avg NAV", f"Rs {result['rupee_cost_avg_nav']}")
                    m7.metric("Current NAV", f"Rs {result['current_nav']}")
                    m8.metric("SIP Duration", f"{result['months']} months ({result['years']}y)")

                    st.divider()

                    # Wealth growth chart
                    hist = result["history"]
                    fig_wealth = go.Figure()
                    fig_wealth.add_trace(go.Scatter(x=hist["date"], y=hist["value"],
                        name="Portfolio Value", line=dict(color="#1a73e8", width=2),
                        fill="tonexty" if False else None))
                    fig_wealth.add_trace(go.Scatter(x=hist["date"], y=hist["invested"],
                        name="Amount Invested", line=dict(color="#ccc", width=1.5, dash="dash")))
                    fig_wealth.update_layout(title="SIP Wealth Growth", height=400,
                        margin=dict(t=40, b=10, l=10, r=10),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        hovermode="x unified")
                    st.plotly_chart(fig_wealth, use_container_width=True)

                    # Units accumulation
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.subheader("Units Accumulated")
                        fig_units = go.Figure()
                        fig_units.add_trace(go.Scatter(x=hist["date"], y=hist["total_units"],
                            name="Total Units", fill="tozeroy",
                            fillcolor="rgba(76, 175, 80, 0.15)", line=dict(color="#4caf50", width=2)))
                        fig_units.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10))
                        st.plotly_chart(fig_units, use_container_width=True)

                    with col_b:
                        st.subheader("NAV History During SIP")
                        fig_nav_bt = go.Figure()
                        fig_nav_bt.add_trace(go.Scatter(x=hist["date"], y=hist["nav"],
                            name="NAV", line=dict(color="#7c4dff", width=2)))
                        fig_nav_bt.add_hline(y=result["rupee_cost_avg_nav"], line_dash="dash",
                            line_color="#ff9800", annotation_text="Avg Cost")
                        fig_nav_bt.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10))
                        st.plotly_chart(fig_nav_bt, use_container_width=True)

                    # Drawdown chart
                    st.subheader("Portfolio Drawdown")
                    fig_dd = go.Figure()
                    fig_dd.add_trace(go.Scatter(x=hist["date"], y=hist["drawdown"],
                        fill="tozeroy", fillcolor="rgba(244, 67, 54, 0.15)",
                        line=dict(color="#f44336", width=1), name="Drawdown %"))
                    fig_dd.update_layout(height=250, margin=dict(t=10, b=10, l=10, r=10))
                    st.plotly_chart(fig_dd, use_container_width=True)

                    # Rupee cost averaging insight
                    st.subheader("Rupee Cost Averaging Insight")
                    st.markdown(
                        f"Your average purchase NAV via SIP: **Rs {result['rupee_cost_avg_nav']}** vs "
                        f"Average market NAV: **Rs {result['avg_nav']}** — "
                        f"SIP bought more units when NAV was low, reducing your effective cost by "
                        f"**Rs {max(0, result['avg_nav'] - result['rupee_cost_avg_nav']):.2f}** per unit."
                    )

    # ================================================================
    # MODE 3: Category Comparison
    # ================================================================
    elif bt_mode == "Category Comparison":
        st.markdown("*Compare SIP returns across fund categories — Large Cap vs Mid Cap vs Small Cap etc.*")

        available_cats = list(config.FUND_UNIVERSE.keys())
        cat_labels = {c: c.replace("_", " ").title() for c in available_cats}
        selected_cats = st.multiselect("Select Categories to Compare",
            available_cats, default=["large_cap", "mid_cap", "small_cap", "flexi_cap"],
            format_func=lambda x: cat_labels.get(x, x), key="bt_cat_sel")

        bt_cat_period = st.selectbox("SIP Period", ["Max Available", "5 Years", "3 Years"],
                                      key="bt_cat_period")
        cat_period_map = {"Max Available": None, "5 Years": 5, "3 Years": 3}

        if st.button("Run Category Comparison", type="primary", key="bt_cat_run"):
            if len(selected_cats) < 2:
                st.warning("Select at least 2 categories to compare.")
            else:
                nav_data = {}
                progress = st.progress(0, text="Fetching NAV data...")
                total_funds = sum(len(config.FUND_UNIVERSE[c]) for c in selected_cats)
                fetched = 0

                for cat in selected_cats:
                    nav_data[cat] = {}
                    for f in config.FUND_UNIVERSE[cat]:
                        nav_df = load_nav_for_fund(f["code"])
                        if not nav_df.empty:
                            nav_data[cat][f["name"]] = nav_df
                        fetched += 1
                        progress.progress(fetched / total_funds, text=f"Fetching {f['name'][:30]}...")

                progress.empty()

                with st.spinner("Computing backtest results..."):
                    comp = backtest_category_comparison(nav_data, bt_sip, cat_period_map[bt_cat_period])

                cat_res = comp["category_results"]
                if not cat_res:
                    st.error("No valid data for comparison.")
                else:
                    # Category summary cards
                    st.subheader("Category Average XIRR")
                    cols = st.columns(len(cat_res))
                    sorted_cats = sorted(cat_res.items(), key=lambda x: x[1]["avg_xirr"], reverse=True)
                    for i, (cat, res) in enumerate(sorted_cats):
                        cat_label = cat.replace("_", " ").title()
                        color = "#00c853" if res["avg_xirr"] >= 12 else ("#ff9800" if res["avg_xirr"] >= 8 else "#f44336")
                        cols[i].markdown(
                            f'<div style="background:{color}11; border-left:3px solid {color}; padding:12px; border-radius:5px; text-align:center;">'
                            f'<b>{cat_label}</b><br>'
                            f'<span style="font-size:1.5em; color:{color};">{res["avg_xirr"]}%</span><br>'
                            f'<small>Avg Max DD: {res["avg_max_drawdown"]:.1f}%</small><br>'
                            f'<small>Best: {res["best_fund"][:25]} ({res["best_xirr"]}%)</small>'
                            f'</div>', unsafe_allow_html=True)

                    st.divider()

                    # Bar chart comparison
                    st.subheader("Fund-wise XIRR Comparison")
                    comp_df = comp["comparison_df"]
                    if not comp_df.empty:
                        fig_comp = px.bar(comp_df, x="XIRR %", y="Fund", color="Category",
                            orientation="h", color_discrete_sequence=px.colors.qualitative.Set2)
                        fig_comp.update_layout(height=max(400, len(comp_df) * 30),
                            margin=dict(t=10, b=10, l=10, r=10),
                            yaxis=dict(autorange="reversed"))
                        st.plotly_chart(fig_comp, use_container_width=True)

                    # Risk-return scatter
                    st.subheader("Risk vs Return (XIRR vs Max Drawdown)")
                    all_fund_results = []
                    for cat, res in cat_res.items():
                        for fr in res["fund_results"]:
                            fr["fund_name"] = fr.get("fund_name", "?")
                            fr["_category"] = cat.replace("_", " ").title()
                            all_fund_results.append(fr)

                    scatter_rows = []
                    for r in all_fund_results:
                        if "error" not in r:
                            scatter_rows.append({
                                "Fund": r["fund_name"][:30],
                                "Category": r["_category"],
                                "XIRR %": r["xirr_approx"],
                                "Max Drawdown %": abs(r["max_drawdown_pct"]),
                            })
                    if scatter_rows:
                        sdf = pd.DataFrame(scatter_rows)
                        fig_scatter = px.scatter(sdf, x="Max Drawdown %", y="XIRR %",
                            color="Category", hover_name="Fund", size_max=15,
                            color_discrete_sequence=px.colors.qualitative.Set2)
                        fig_scatter.update_traces(marker=dict(size=12))
                        fig_scatter.update_layout(height=450, margin=dict(t=10, b=10, l=10, r=10))
                        st.plotly_chart(fig_scatter, use_container_width=True)

                    # Detailed table
                    st.subheader("Detailed Results")
                    if not comp_df.empty:
                        st.dataframe(comp_df.sort_values("XIRR %", ascending=False),
                                     use_container_width=True, hide_index=True)

    # ================================================================
    # MODE 4: Custom Portfolio Backtest
    # ================================================================
    elif bt_mode == "Custom Portfolio":
        st.markdown("*Build a portfolio of multiple funds with allocation weights and backtest combined SIP*")

        # Fund selector
        sel_labels = st.multiselect("Select Funds for Portfolio",
            [f["label"] for f in _all_funds], key="bt_port_funds",
            default=[_all_funds[0]["label"], _all_funds[8]["label"], _all_funds[14]["label"]]
                if len(_all_funds) > 14 else [_all_funds[0]["label"]])

        sel_funds_port = [f for f in _all_funds if f["label"] in sel_labels]

        if sel_funds_port:
            st.markdown("**Set allocation weights (will be normalized to 100%):**")
            allocations = {}
            alloc_cols = st.columns(min(len(sel_funds_port), 4))
            for i, f in enumerate(sel_funds_port):
                col = alloc_cols[i % len(alloc_cols)]
                w = col.number_input(f["name"][:25], value=100 // len(sel_funds_port),
                    min_value=1, max_value=100, key=f"alloc_{f['code']}")
                allocations[f["name"]] = w

            port_period = st.selectbox("SIP Period", ["Max Available", "5 Years", "3 Years"],
                                        key="bt_port_period")
            port_period_map = {"Max Available": None, "5 Years": 5, "3 Years": 3}

            if st.button("Run Portfolio Backtest", type="primary", key="bt_port_run"):
                fund_navs = {}
                with st.spinner("Fetching NAV data for selected funds..."):
                    for f in sel_funds_port:
                        nav_df = load_nav_for_fund(f["code"])
                        if not nav_df.empty:
                            fund_navs[f["name"]] = nav_df

                if len(fund_navs) < 2:
                    st.warning("Need NAV data for at least 2 funds.")
                else:
                    result = backtest_portfolio(fund_navs, allocations, bt_sip,
                                                port_period_map[port_period])
                    if "error" in result:
                        st.warning(result["error"])
                    else:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Total Invested", f"Rs {result['total_invested']:,.0f}")
                        m2.metric("Portfolio Value", f"Rs {result['final_value']:,.0f}")
                        m3.metric("Portfolio XIRR", f"{result['portfolio_xirr']}%")
                        m4.metric("Max Drawdown", f"{result['portfolio_max_drawdown']}%")

                        st.divider()

                        # Portfolio growth chart
                        port_hist = result["portfolio_history"]
                        fig_port = go.Figure()
                        fig_port.add_trace(go.Scatter(x=port_hist["date"], y=port_hist["value"],
                            name="Portfolio Value", line=dict(color="#1a73e8", width=2)))
                        fig_port.add_trace(go.Scatter(x=port_hist["date"], y=port_hist["invested"],
                            name="Invested", line=dict(color="#ccc", width=1.5, dash="dash")))
                        fig_port.update_layout(title="Portfolio Growth", height=400,
                            margin=dict(t=40, b=10, l=10, r=10), hovermode="x unified",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                        st.plotly_chart(fig_port, use_container_width=True)

                        # Portfolio drawdown
                        fig_pdd = go.Figure()
                        fig_pdd.add_trace(go.Scatter(x=port_hist["date"], y=port_hist["drawdown"],
                            fill="tozeroy", fillcolor="rgba(244, 67, 54, 0.15)",
                            line=dict(color="#f44336", width=1), name="Drawdown %"))
                        fig_pdd.update_layout(title="Portfolio Drawdown", height=250,
                            margin=dict(t=40, b=10, l=10, r=10))
                        st.plotly_chart(fig_pdd, use_container_width=True)

                        # Per-fund contribution table
                        st.subheader("Per-Fund Contribution")
                        st.dataframe(result["fund_contributions"], use_container_width=True, hide_index=True)

                        # Allocation pie
                        contrib = result["fund_contributions"]
                        fig_pie = go.Figure(data=[go.Pie(
                            labels=contrib["Fund"], values=contrib["Value"],
                            hole=0.4, textinfo="label+percent")])
                        fig_pie.update_layout(title="Value Distribution", height=350,
                            margin=dict(t=40, b=10, l=10, r=10))
                        st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("Select funds above to build your portfolio.")

    # ================================================================
    # MODE 5: Analysis Tools
    # ================================================================
    elif bt_mode == "Analysis Tools":
        st.markdown("*Advanced analysis: SIP timing, drawdown recovery, rolling returns, and risk-return mapping*")

        analysis_type = st.selectbox("Analysis Type",
            ["SIP Timing Analysis", "Drawdown Recovery", "Rolling Returns Heatmap", "Risk vs Return Map"],
            key="bt_analysis_type")

        # ── SIP Timing ──
        if analysis_type == "SIP Timing Analysis":
            st.markdown("*Which month was the best/worst to start SIP? Shows XIRR for every possible start month.*")
            sel_label = st.selectbox("Select Fund", [f["label"] for f in _all_funds], key="bt_timing_fund")
            sel_f = next(f for f in _all_funds if f["label"] == sel_label)

            if st.button("Analyze SIP Timing", type="primary", key="bt_timing_run"):
                with st.spinner("Fetching NAV and computing..."):
                    nav_df = load_nav_for_fund(sel_f["code"])

                if nav_df.empty:
                    st.error("Could not fetch NAV data.")
                else:
                    timing = compute_sip_timing_analysis(nav_df, bt_sip)
                    if timing.empty:
                        st.warning("Not enough history for timing analysis (need 1+ year).")
                    else:
                        best = timing.loc[timing["xirr_pct"].idxmax()]
                        worst = timing.loc[timing["xirr_pct"].idxmin()]

                        b1, b2 = st.columns(2)
                        b1.metric("Best Start", f"{best['start_date'].strftime('%b %Y')}",
                                  f"XIRR: {best['xirr_pct']}%")
                        b2.metric("Worst Start", f"{worst['start_date'].strftime('%b %Y')}",
                                  f"XIRR: {worst['xirr_pct']}%")

                        # XIRR by start date
                        fig_timing = go.Figure()
                        colors_t = ["#00c853" if v > 0 else "#f44336" for v in timing["xirr_pct"]]
                        fig_timing.add_trace(go.Bar(x=timing["start_date"], y=timing["xirr_pct"],
                            marker_color=colors_t, name="XIRR %"))
                        fig_timing.add_hline(y=0, line_color="gray")
                        fig_timing.update_layout(title="SIP XIRR by Start Month",
                            height=400, margin=dict(t=40, b=10, l=10, r=10),
                            xaxis_title="SIP Start Month", yaxis_title="XIRR %")
                        st.plotly_chart(fig_timing, use_container_width=True)

                        # Takeaway
                        avg_xirr = timing["xirr_pct"].mean()
                        positive_pct = (timing["xirr_pct"] > 0).mean() * 100
                        st.info(
                            f"**Key Insight:** Starting SIP at *any* month in this fund's history produced "
                            f"positive returns **{positive_pct:.0f}%** of the time. "
                            f"Average XIRR across all start months: **{avg_xirr:.1f}%**. "
                            f"This shows SIP timing matters less than consistency."
                        )

        # ── Drawdown Recovery ──
        elif analysis_type == "Drawdown Recovery":
            st.markdown("*How long did each fund take to recover from major drawdowns (>5%)?*")
            sel_label = st.selectbox("Select Fund", [f["label"] for f in _all_funds], key="bt_dd_fund")
            sel_f = next(f for f in _all_funds if f["label"] == sel_label)

            if st.button("Analyze Drawdowns", type="primary", key="bt_dd_run"):
                with st.spinner("Fetching NAV data..."):
                    nav_df = load_nav_for_fund(sel_f["code"])

                if nav_df.empty:
                    st.error("Could not fetch NAV data.")
                else:
                    events = compute_drawdown_recovery(nav_df, sel_f["name"])

                    if not events:
                        st.info("No major drawdowns (>5%) found in this fund's history.")
                    else:
                        # Drawdown events table
                        dd_rows = []
                        for ev in events:
                            dd_rows.append({
                                "Drawdown Start": ev["start"].strftime("%b %Y") if ev["start"] else "N/A",
                                "Trough": ev["trough"].strftime("%b %Y") if ev["trough"] else "N/A",
                                "Recovery": ev["recovery"].strftime("%b %Y") if ev["recovery"] else "Ongoing",
                                "Max Drawdown": f"{ev['max_drawdown']}%",
                                "Recovery Time": f"{ev['recovery_months']} months" if ev["recovery_months"] else "Not recovered",
                            })
                        st.dataframe(pd.DataFrame(dd_rows), use_container_width=True, hide_index=True)

                        # Avg recovery time
                        recovered = [e for e in events if e["recovery_months"] is not None]
                        if recovered:
                            avg_rec = np.mean([e["recovery_months"] for e in recovered])
                            max_dd_ev = min(events, key=lambda e: e["max_drawdown"])
                            st.info(
                                f"**Average recovery time:** {avg_rec:.0f} months. "
                                f"**Worst drawdown:** {max_dd_ev['max_drawdown']}% "
                                f"(started {max_dd_ev['start'].strftime('%b %Y')})."
                            )

                        # Visual drawdown chart
                        cummax = nav_df["nav"].cummax()
                        dd_series = (nav_df["nav"] / cummax - 1) * 100
                        fig_dd_hist = go.Figure()
                        fig_dd_hist.add_trace(go.Scatter(x=dd_series.index, y=dd_series.values,
                            fill="tozeroy", fillcolor="rgba(244, 67, 54, 0.15)",
                            line=dict(color="#f44336", width=1), name="Drawdown %"))
                        fig_dd_hist.add_hline(y=-5, line_dash="dot", line_color="orange",
                            annotation_text="-5% threshold")
                        fig_dd_hist.update_layout(title="Historical Drawdown", height=350,
                            margin=dict(t=40, b=10, l=10, r=10))
                        st.plotly_chart(fig_dd_hist, use_container_width=True)

        # ── Rolling Returns Heatmap ──
        elif analysis_type == "Rolling Returns Heatmap":
            st.markdown("*Rolling 1-year returns for multiple funds side-by-side*")

            sel_cat = st.selectbox("Select Category",
                list(config.FUND_UNIVERSE.keys()),
                format_func=lambda x: x.replace("_", " ").title(), key="bt_roll_cat")

            if st.button("Generate Heatmap", type="primary", key="bt_roll_run"):
                nav_data = {}
                funds_in_cat = config.FUND_UNIVERSE[sel_cat]
                with st.spinner(f"Fetching NAV data for {len(funds_in_cat)} funds..."):
                    for f in funds_in_cat:
                        nav_df = load_nav_for_fund(f["code"])
                        if not nav_df.empty:
                            nav_data[f["name"][:30]] = nav_df

                if not nav_data:
                    st.error("Could not fetch NAV data.")
                else:
                    rolling_df = compute_rolling_returns_matrix(nav_data, window_months=12)
                    if rolling_df.empty:
                        st.warning("Not enough history for rolling returns.")
                    else:
                        # Heatmap
                        fig_heat = go.Figure(data=go.Heatmap(
                            z=rolling_df.T.values,
                            x=rolling_df.index,
                            y=rolling_df.columns,
                            colorscale=[[0, "#f44336"], [0.5, "#fff9c4"], [1, "#4caf50"]],
                            zmid=0,
                            text=np.round(rolling_df.T.values, 1),
                            texttemplate="%{text}%",
                            textfont={"size": 9},
                            colorbar_title="Return %",
                        ))
                        fig_heat.update_layout(
                            title=f"Rolling 1-Year Returns — {sel_cat.replace('_',' ').title()}",
                            height=max(350, len(nav_data) * 60),
                            margin=dict(t=40, b=10, l=10, r=10))
                        st.plotly_chart(fig_heat, use_container_width=True)

                        # Stats
                        st.subheader("Rolling Return Statistics")
                        stats_rows = []
                        for col in rolling_df.columns:
                            s = rolling_df[col].dropna()
                            stats_rows.append({
                                "Fund": col,
                                "Avg 1Y Return %": round(s.mean(), 1),
                                "Median %": round(s.median(), 1),
                                "Best %": round(s.max(), 1),
                                "Worst %": round(s.min(), 1),
                                "% Positive": round((s > 0).mean() * 100, 0),
                            })
                        st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

        # ── Risk vs Return Map ──
        elif analysis_type == "Risk vs Return Map":
            st.markdown("*All funds plotted on a risk-return chart — ideal funds are top-left (high return, low risk)*")

            map_period = st.selectbox("Period", ["Max Available", "5 Years", "3 Years"], key="bt_rr_period")
            rr_period_map = {"Max Available": None, "5 Years": 5, "3 Years": 3}

            if st.button("Generate Risk-Return Map", type="primary", key="bt_rr_run"):
                all_results = []
                total_f = sum(len(v) for v in config.FUND_UNIVERSE.values())
                progress = st.progress(0, text="Backtesting all funds...")
                done = 0

                for cat, funds in config.FUND_UNIVERSE.items():
                    for f in funds:
                        nav_df = load_nav_for_fund(f["code"])
                        if not nav_df.empty:
                            r = backtest_fund_sip(nav_df, bt_sip, rr_period_map[map_period])
                            if "error" not in r:
                                r["fund_name"] = f["name"]
                                r["_category"] = cat.replace("_", " ").title()
                                all_results.append(r)
                        done += 1
                        progress.progress(done / total_f, text=f"Processing {f['name'][:25]}...")

                progress.empty()

                if not all_results:
                    st.error("Could not compute results for any fund.")
                else:
                    scatter_rows = []
                    for r in all_results:
                        scatter_rows.append({
                            "Fund": r["fund_name"][:30],
                            "Category": r["_category"],
                            "XIRR %": r["xirr_approx"],
                            "Max Drawdown %": abs(r["max_drawdown_pct"]),
                        })
                    sdf = pd.DataFrame(scatter_rows)

                    fig_rr = px.scatter(sdf, x="Max Drawdown %", y="XIRR %",
                        color="Category", hover_name="Fund",
                        color_discrete_sequence=px.colors.qualitative.Set2)
                    fig_rr.update_traces(marker=dict(size=14))
                    fig_rr.update_layout(
                        title="Risk vs Return — All Funds",
                        height=550, margin=dict(t=40, b=10, l=10, r=10),
                        xaxis_title="Risk (Max Drawdown %)",
                        yaxis_title="Return (XIRR %)")
                    # Quadrant lines at medians
                    med_x = sdf["Max Drawdown %"].median()
                    med_y = sdf["XIRR %"].median()
                    fig_rr.add_hline(y=med_y, line_dash="dot", line_color="gray", opacity=0.4)
                    fig_rr.add_vline(x=med_x, line_dash="dot", line_color="gray", opacity=0.4)
                    st.plotly_chart(fig_rr, use_container_width=True)

                    st.caption("Top-left quadrant = best risk-adjusted funds (high return, low drawdown)")

                    # Table
                    st.dataframe(sdf.sort_values("XIRR %", ascending=False),
                                 use_container_width=True, hide_index=True)

# Footer
st.divider()
st.markdown(
    f'<p style="text-align:center; color:#999; font-size:0.8rem;">'
    f'MF-SIGNAL v{_APP_VERSION} | Data: Yahoo Finance + MFAPI | '
    f'Not SEBI-registered investment advice. Consult a qualified financial advisor.'
    f'</p>',
    unsafe_allow_html=True
)
