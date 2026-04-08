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
)
import config

_APP_VERSION = "2.1"  # bump on each deploy to verify Streamlit Cloud picks it up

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
tab_regime, tab_funds, tab_signals, tab_explorer, tab_verify, tab_backtest = st.tabs([
    "Market Regime", "Fund Scores", "Signals & Actions", "Fund Explorer", "Data Verification", "Backtest"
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


# ===================== TAB 4: FUND EXPLORER =====================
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


# ===================== TAB 5: DATA VERIFICATION =====================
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


# ===================== TAB 6: BACKTEST =====================
with tab_backtest:
    st.header("Strategy Backtest")
    st.markdown("*Compares PE-Signal SIP vs Naive Fixed SIP using historical Nifty data*")

    if st.button("Run Backtest", type="primary"):
        try:
            with st.spinner("Running historical backtest (2008-2026)..."):
                nifty_df = fetch_nifty_long_history()
                pe_series = approximate_pe_history(nifty_df)

                monthly = nifty_df.resample("ME").last()
                monthly_pe = pe_series.resample("ME").last()

                start_date = pd.Timestamp("2008-01-01")
                monthly = monthly[monthly.index >= start_date]
                monthly_pe = monthly_pe[monthly_pe.index >= start_date]

                bt_base_sip = 10000
                naive_units = signal_units = 0
                naive_invested = signal_invested = 0
                naive_history = []
                signal_history = []

                for date, row in monthly.iterrows():
                    if date not in monthly_pe.index:
                        continue
                    price = row["Close"]
                    pe = monthly_pe.loc[date]
                    if pd.isna(pe) or pe <= 0 or pd.isna(price) or price <= 0:
                        continue

                    # Naive
                    naive_units += bt_base_sip / price
                    naive_invested += bt_base_sip
                    naive_history.append({
                        "date": date, "value": naive_units * price,
                        "invested": naive_invested
                    })

                    # Signal
                    mult = get_sip_multiplier_simple(pe)
                    sig_sip = bt_base_sip * mult
                    signal_units += sig_sip / price
                    signal_invested += sig_sip
                    signal_history.append({
                        "date": date, "value": signal_units * price,
                        "invested": signal_invested, "pe": pe,
                        "multiplier": mult, "zone": get_pe_zone(pe)
                    })

                naive_df_bt = pd.DataFrame(naive_history)
                signal_df_bt = pd.DataFrame(signal_history)

                # Scale signal to same total invested
                total_naive = naive_df_bt["invested"].iloc[-1]
                total_signal = signal_df_bt["invested"].iloc[-1]
                scale = total_naive / total_signal if total_signal > 0 else 1

                years = len(naive_df_bt) / 12
                naive_final = naive_df_bt["value"].iloc[-1]
                signal_final = signal_df_bt["value"].iloc[-1] * scale

                naive_cagr = (naive_final / total_naive) ** (1/years) - 1
                signal_cagr = (signal_final / total_naive) ** (1/years) - 1
                alpha = (signal_cagr - naive_cagr) * 100

            # Results
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Naive SIP CAGR", f"{naive_cagr*100:.2f}%")
            rc2.metric("PE-Signal SIP CAGR", f"{signal_cagr*100:.2f}%", f"+{alpha:.2f}% alpha")
            rc3.metric("Period", f"{years:.1f} years")

            vc1, vc2 = st.columns(2)
            vc1.metric("Naive Final Value", f"Rs {naive_final:,.0f}", f"on Rs {total_naive:,.0f} invested")
            vc2.metric("Signal Final Value", f"Rs {signal_final:,.0f}", f"on Rs {total_naive:,.0f} invested")

            st.divider()

            # Portfolio value chart
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(
                x=naive_df_bt["date"], y=naive_df_bt["value"],
                name="Naive Fixed SIP", line=dict(color="#999", width=2)
            ))
            fig_bt.add_trace(go.Scatter(
                x=signal_df_bt["date"], y=signal_df_bt["value"] * scale,
                name="PE-Signal SIP", line=dict(color="#1a73e8", width=2)
            ))
            fig_bt.add_trace(go.Scatter(
                x=naive_df_bt["date"], y=naive_df_bt["invested"],
                name="Amount Invested", line=dict(color="#ccc", width=1, dash="dot")
            ))
            fig_bt.update_layout(
                title="Portfolio Value Over Time",
                height=450, margin=dict(t=40, b=10, l=10, r=10),
                xaxis_title="", yaxis_title="Value (Rs)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified"
            )
            st.plotly_chart(fig_bt, use_container_width=True)

            # PE history with zones
            st.subheader("PE Zones & SIP Multiplier Over Time")
            fig_pe_bt = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                      row_heights=[0.6, 0.4],
                                      subplot_titles=["Nifty PE Ratio", "SIP Multiplier"])

            fig_pe_bt.add_trace(go.Scatter(
                x=signal_df_bt["date"], y=signal_df_bt["pe"],
                name="PE", line=dict(color="#7c4dff", width=2)
            ), row=1, col=1)

            for pe_val, label, color in [(15, "Cheap", "#4caf50"), (22, "Expensive", "#f44336"),
                                          (25, "Bubble", "#d32f2f")]:
                fig_pe_bt.add_hline(y=pe_val, line_dash="dot", line_color=color,
                                    opacity=0.4, row=1, col=1)

            zone_colors = {"DEEP_VALUE": "#1b5e20", "UNDERVALUED": "#4caf50",
                          "FAIR_LOWER": "#8bc34a", "FAIR_UPPER": "#ff9800",
                          "EXPENSIVE": "#ff5722", "BUBBLE": "#f44336"}
            mult_colors = [zone_colors.get(z, "#999") for z in signal_df_bt["zone"]]

            fig_pe_bt.add_trace(go.Bar(
                x=signal_df_bt["date"], y=signal_df_bt["multiplier"],
                name="Multiplier", marker_color=mult_colors
            ), row=2, col=1)
            fig_pe_bt.add_hline(y=1.0, line_dash="dash", line_color="gray", row=2, col=1)

            fig_pe_bt.update_layout(
                height=500, margin=dict(t=40, b=10, l=10, r=10),
                showlegend=False
            )
            st.plotly_chart(fig_pe_bt, use_container_width=True)

            # Zone distribution
            st.subheader("Time Spent in Each PE Zone")
            zone_counts = signal_df_bt["zone"].value_counts()
            fig_zone = go.Figure(data=[go.Pie(
                labels=[config.PE_BANDS.get(z, {}).get("label", z) for z in zone_counts.index],
                values=zone_counts.values,
                marker_colors=[zone_colors.get(z, "#999") for z in zone_counts.index],
                hole=0.4,
                textinfo="label+percent"
            )])
            fig_zone.update_layout(height=350, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_zone, use_container_width=True)

        except Exception as e:
            st.error(
                f"**Backtest failed:** `{e}`\n\n"
                "This is likely due to Yahoo Finance rate-limiting. "
                "Please wait a minute and try again."
            )
    else:
        st.info("Click 'Run Backtest' to validate the PE-Signal strategy against historical data (2008-2026).")

# Footer
st.divider()
st.markdown(
    f'<p style="text-align:center; color:#999; font-size:0.8rem;">'
    f'MF-SIGNAL v{_APP_VERSION} | Data: Yahoo Finance + MFAPI | '
    f'Not SEBI-registered investment advice. Consult a qualified financial advisor.'
    f'</p>',
    unsafe_allow_html=True
)
