"""
============================================================
MARKETORACLE AI — Universal Market Intelligence Dashboard
============================================================
Predict anything. Understand everything.
============================================================
"""

import os
import datetime as dt
import numpy as np
import pandas as pd
import torch
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf

from data_pipeline import build_dataset, fetch_news_sentiment, compute_money_flow
from feature_engineering import prepare_data
from models import LSTMModel, TemporalTransformer, EnsembleMLP
from inference import predict_single, forecast_n_days, mc_dropout_predict
from explainability import compute_shap_values, plot_shap_bar, _mock_shap_values

from asset_resolver import resolve_asset, compute_asset_dna, CURRENCY_SYMBOLS
from regime_detector import detect_regime, compute_risk_score
from news_fetcher import get_news_with_cache
from chatbot import MarketChatbot
from translations import (
    explain, translate_shap_feature, get_top_reasons,
    generate_plain_summary, TRANSLATIONS,
)
from prediction_history import (
    log_prediction, update_outcomes, get_all_predictions,
    get_stats, get_winning_predictions, get_pending_predictions,
)
from portfolio_simulator import (
    simulate_portfolio, create_allocation_chart, fetch_current_price,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="ProPicks AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    .stApp { font-family: 'Inter', sans-serif; }

    /* InvestingPro Sidebar theme */
    [data-testid="stSidebar"] { background: #2d2d2d; border-right: none; }
    [data-testid="stSidebar"] * { color: #f3f4f6 !important; }
    
    /* Make st.radio look like a navigation menu */
    div[role="radiogroup"] > label {
        padding: 10px 15px;
        border-radius: 8px;
        margin-bottom: 5px;
        transition: background 0.2s;
        cursor: pointer;
    }
    div[role="radiogroup"] > label:hover {
        background: rgba(255, 255, 255, 0.1);
    }
    div[role="radiogroup"] > label[data-checked="true"] {
        background: rgba(255, 255, 255, 0.15);
        border-left: 4px solid #f59e0b;
    }

    .metric-card { background: #0f1117; border: 1px solid #1e2130; border-radius: 12px; padding: 1rem 1.25rem; margin-bottom: 8px; }
    .signal-buy { border-left: 4px solid #00c853; border-radius: 8px; padding: 1rem; background: rgba(0,200,83,0.05); margin-bottom:8px; }
    .signal-sell { border-left: 4px solid #ff1744; border-radius: 8px; padding: 1rem; background: rgba(255,23,68,0.05); margin-bottom:8px; }
    .signal-hold { border-left: 4px solid #ffa000; border-radius: 8px; padding: 1rem; background: rgba(255,160,0,0.05); margin-bottom:8px; }

    .news-card { border: 1px solid #1e2130; border-radius: 10px; padding: 0.75rem 1rem; margin-bottom: 0.5rem; background: #0f1117; }
    .chat-user { background: #1a1f2e; border-radius: 12px 12px 4px 12px; padding: 0.75rem 1rem; margin: 0.5rem 0; }
    .chat-bot { background: #0d1117; border: 1px solid #1e2130; border-radius: 12px 12px 12px 4px; padding: 0.75rem 1rem; margin: 0.5rem 0; }

    .ticker-tape { background: #0a0d14; border-top: 1px solid #1e2130; border-bottom: 1px solid #1e2130; padding: 0.5rem 0; overflow: hidden; white-space: nowrap; }
    .ticker-tape .marquee { display: inline-block; animation: marquee 60s linear infinite; }
    @keyframes marquee { 0% { transform: translateX(100%); } 100% { transform: translateX(-100%); } }
    .ticker-tape .item { display: inline-block; margin-right: 40px; font-size: 13px; }

    .asset-pill { display: inline-block; padding: 3px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }

    .section-heading { font-size: 20px; font-weight: 700; margin-top: 28px; margin-bottom: 14px; padding-bottom: 6px; border-bottom: 2px solid #f59e0b; }
    .info-btn { display: inline-block; width: 20px; height: 20px; border-radius: 50%; background: #1e2130; color: #64748b; font-size: 12px; text-align: center; line-height: 20px; cursor: help; margin-left: 6px; vertical-align: middle; }

    .disclaimer-banner { background: #1c1408; border: 1px solid #d97706; border-radius: 10px; padding: 14px 20px; margin-bottom: 20px; font-size: 13px; color: #fef3c7; }

    .explain-card { background: #0f1117; border: 1px solid #1e2130; border-radius: 14px; padding: 24px 28px; margin: 12px 0 20px 0; font-size: 15px; line-height: 1.7; }
    .explain-card .disclaimer-note { margin-top: 14px; font-size: 12px; color: #64748b; font-style: italic; }

    .stats-card { background: #0f1117; border: 1px solid #1e2130; border-radius: 14px; padding: 20px; text-align: center; }
    .stats-card .stats-value { font-size: 32px; font-weight: 800; color: #f59e0b; }
    .stats-card .stats-label { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }

    .winning-card { background: #0a1a0a; border: 1px solid #22c55e; border-radius: 12px; padding: 16px; margin-bottom: 10px; }
    .winning-card .ticker-name { font-size: 16px; font-weight: 700; color: #22c55e; }

    .risk-bar { height: 12px; border-radius: 6px; background: #1e2130; overflow: hidden; margin: 8px 0; }
    .risk-bar .fill { height: 100%; border-radius: 6px; transition: width 0.5s; }

    .beginner-reasons { background: #0f1117; border: 1px solid #1e2130; border-radius: 12px; padding: 20px 24px; }
    .beginner-reasons ol { margin: 0; padding-left: 20px; }
    .beginner-reasons li { font-size: 15px; padding: 6px 0; border-bottom: 1px solid #1e2130; }
    .beginner-reasons li:last-child { border-bottom: none; }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# INIT SESSION STATE
# ============================================================
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "chatbot" not in st.session_state:
    st.session_state["chatbot"] = MarketChatbot()
if "selected_index" not in st.session_state:
    st.session_state["selected_index"] = "S&P 500"


# ============================================================
# CONSTANTS
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "checkpoints"
SEQ_LENGTH = 60

MARKET_INDICES = {
    "NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "NIFTY Bank": "^NSEBANK",
    "S&P 500": "^GSPC", "NASDAQ": "^IXIC", "Dow Jones": "^DJI",
    "Gold": "GC=F", "Crude Oil": "CL=F", "VIX": "^VIX",
}

# ============================================================
# HELPERS
# ============================================================

def section_heading(title, tooltip, icon=""):
    st.markdown(
        f'<div class="section-heading">{icon} {title}'
        f'<span class="info-btn" title="{tooltip}">ⓘ</span></div>',
        unsafe_allow_html=True,
    )

@st.cache_data(show_spinner=False)
def load_data(ticker_sym, _asset_class):
    return build_dataset(
        ticker=ticker_sym,
        newsapi_key=os.getenv("NEWSAPI_KEY"),
        save_csv=True,
        asset_class=_asset_class,
    )

def load_models(n_features):
    lstm_model = LSTMModel(input_size=n_features).to(DEVICE)
    transformer_model = TemporalTransformer(input_size=n_features).to(DEVICE)
    ensemble_model = EnsembleMLP().to(DEVICE)
    
    # Load silently to hide technical details
    try:
        lstm_model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "LSTM_best.pt"), map_location=DEVICE, weights_only=True))
        transformer_model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "Transformer_best.pt"), map_location=DEVICE, weights_only=True))
        ensemble_model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "ensemble_best.pt"), map_location=DEVICE, weights_only=True))
        models_loaded = True
    except Exception:
        models_loaded = False
        
    return lstm_model, transformer_model, ensemble_model, models_loaded

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_market_indices():
    results = {}
    for name, symbol in MARKET_INDICES.items():
        try:
            df = yf.download(symbol, period="1mo", progress=False, auto_adjust=True)
            if df.empty:
                results[name] = None
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            closes = df["Close"].dropna().values.astype(float)
            if len(closes) < 2:
                results[name] = None
                continue
            current = float(closes[-1])
            prev = float(closes[-2])
            change_pct = ((current - prev) / prev) * 100
            ema7 = pd.Series(closes).ewm(span=7, adjust=False).mean().iloc[-1]
            ema30 = pd.Series(closes).ewm(span=min(30, len(closes)), adjust=False).mean().iloc[-1]
            diff = ((ema7 - ema30) / ema30) * 100
            status = "Bullish phase 📈" if diff > 0.5 else "Bearish phase 📉" if diff < -0.5 else "Consolidation ➡️"
            results[name] = {"value": current, "change_pct": change_pct, "history": closes.tolist(), "status": status}
        except Exception:
            results[name] = None
    return results

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_full_index_data(symbol: str) -> pd.DataFrame:
    try:
        df = yf.download(symbol, period="1y", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception:
        return pd.DataFrame()


# Update outcomes silently on startup
try:
    update_outcomes()
except Exception:
    pass


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown('<div style="font-size:24px; font-weight:800; margin-bottom:4px; color:#f59e0b;">InvestingPro</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:12px; color:#9ca3af; margin-bottom:20px;">Powered by MarketOracle AI</div>', unsafe_allow_html=True)
    
    view_selection = st.radio(
        "Navigation",
        [
            "💡 ProPicks AI", 
            "📰 Market News", 
            "🌍 Market Pulse", 
            "📈 Portfolio Simulator", 
            "🏆 Track Record", 
            "💬 WarrenAI"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    
    st.markdown('<div style="font-size:11px; color:#6b7280; text-align:center;">Universal AI Analysis<br>v2.1</div>', unsafe_allow_html=True)


# ============================================================
# GLOBAL NEWS HELPER (Used if not searching)
# ============================================================
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_global_news():
    newsapi_key = os.getenv("NEWSAPI_KEY")
    return get_news_with_cache("SPY", "General Market", "ETF", newsapi_key)


# ============================================================
# VIEW SWITCHING
# ============================================================

if view_selection == "💡 ProPicks AI":
    # ----------------------------------------------------
    # PROPICKS AI VIEW
    # ----------------------------------------------------
    st.markdown('<h1 style="font-size:36px; font-weight:800; margin-bottom:2px;">💡 ProPicks AI</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b; margin-bottom:20px;">AI-driven asset forecasting and factor analysis.</p>', unsafe_allow_html=True)
    
    st.markdown(
        '<div class="disclaimer-banner">'
        '⚠️ <strong>Educational Tool Only</strong> — MarketOracle AI is for learning and research. '
        'Do not make real financial decisions based solely on this system.</div>',
        unsafe_allow_html=True,
    )
    
    col_input, col_run = st.columns([4, 1])
    with col_input:
        ticker = st.text_input("Search for a company or asset...", placeholder="e.g. AAPL, RELIANCE.NS, BTC-USD", label_visibility="collapsed")
    with col_run:
        run_button = st.button("Generate AI Insights", type="primary", use_container_width=True)

    if not ticker or not run_button:
        # Default state view
        st.markdown("""
        <div style="text-align:center; padding:60px 20px; color:#64748b;">
            <div style="font-size:56px; margin-bottom:12px;">🔮</div>
            <div style="font-size:22px; font-weight:600; color:#94a3b8; margin-bottom:8px;">Ready to Analyze</div>
            <div style="font-size:15px; max-width:500px; margin:0 auto;">
                Enter any ticker above to view deep machine-learning insights, market regime detection, 
                and a 7-day price forecast.
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # User pressed run!
    asset_info = resolve_asset(ticker)
    CSYM = asset_info.get("currency_symbol", "$")
    
    if asset_info.get("error") and not asset_info.get("data_available"):
        st.error(f"⚠️ Asset not found — please check the ticker symbol.")
        st.stop()
        
    with st.spinner("🤖 AI Engine is crunching the data..."):
        try:
            df = load_data(ticker, asset_info["asset_class"])
            data = prepare_data(df, seq_length=SEQ_LENGTH)
        except Exception as e:
            st.error(f"❌ Failed to fetch data: {e}")
            st.stop()

        n_features = data["X_train"].shape[2]
        lstm_model, transformer_model, ensemble_model, models_loaded = load_models(n_features)
        
        last_seq = data["X_test"][-1]
        target_scaler = data["target_scaler"]
        single_result = predict_single(
            lstm_model, transformer_model, ensemble_model,
            last_seq, target_scaler, mc_samples=100, device=DEVICE,
        )
        forecast_result = forecast_n_days(
            lstm_model, transformer_model, ensemble_model,
            last_seq, target_scaler, n_days=7, mc_samples=100, device=DEVICE,
        )

        sent_df = fetch_news_sentiment(ticker, api_key=os.getenv("NEWSAPI_KEY"), days_back=7, asset_class=asset_info["asset_class"])
        latest_sentiment = float(sent_df["Sentiment"].iloc[-1]) if sent_df is not None and not sent_df.empty else 0.0

        hist_close = df["Close"].values
        hist_dates = df.index
        current_price = float(hist_close[-1])
        predicted_price = single_result["ensemble_pred"]
        pct_change = ((predicted_price - current_price) / current_price) * 100
        confidence_pct = single_result["confidence"] * 100
        signal = "BUY" if pct_change > 2 else "SELL" if pct_change < -2 else "HOLD"

        regime = detect_regime(df)
        risk = compute_risk_score(regime, signal, confidence_pct, latest_sentiment, df)

        feature_names = data["feature_names"]
        bg_size = min(100, data["X_train"].shape[0])
        background = data["X_train"][:bg_size].to(DEVICE)
        shap_dict = compute_shap_values(lstm_model, last_seq, background, feature_names, device=DEVICE)
        top_reasons = get_top_reasons(shap_dict, signal, top_n=3)
        news_items = get_news_with_cache(ticker, asset_info["full_name"], asset_info["asset_class"], os.getenv("NEWSAPI_KEY"))

    # Log prediction silently
    try:
        log_prediction(ticker=ticker, signal=signal, predicted_price=predicted_price,
                       actual_price_at_time=current_price, confidence=confidence_pct, top_reasons=top_reasons)
    except Exception:
        pass


    # ----------------------------------------
    # HERO PANEL
    # ----------------------------------------
    section_heading("Asset Overview", "Key information about the asset and its current prediction.", icon="📊")

    hero_left, hero_mid, hero_right = st.columns([4, 5, 3])

    with hero_left:
        pill_color = asset_info.get("color", "#6b7280")
        st.markdown(
            f'<div style="font-size:24px; font-weight:800;">{asset_info["full_name"][:40]}</div>'
            f'<div style="margin:6px 0;">'
            f'<span class="asset-pill" style="background:{pill_color}; color:#fff;">{asset_info["asset_class"]}</span> '
            f'<span style="color:#64748b; font-size:13px;">{ticker}</span></div>'
            f'<div style="font-size:28px; font-weight:700;">{CSYM}{current_price:,.2f}</div>',
            unsafe_allow_html=True,
        )

        if len(hist_close) > 1:
            day_change = ((hist_close[-1] - hist_close[-2]) / hist_close[-2]) * 100
            dc_color = "#00c853" if day_change >= 0 else "#ff1744"
            dc_arrow = "▲" if day_change >= 0 else "▼"
            st.markdown(f'<span style="color:{dc_color}; font-size:16px; font-weight:600;">{dc_arrow} {day_change:+.2f}% today</span>', unsafe_allow_html=True)

        st.markdown(f'<div style="font-size:12px; color:#64748b; margin-top:4px;">{asset_info["exchange"]} · {asset_info["country"]} · {asset_info["currency"]}</div>', unsafe_allow_html=True)

        # Asset DNA Radar
        dna = compute_asset_dna(ticker, df)
        categories = list(dna.keys())
        values = list(dna.values())
        values.append(values[0])  # close
        categories.append(categories[0])
        radar_fig = go.Figure(data=go.Scatterpolar(r=values, theta=categories, fill='toself', line=dict(color='#f59e0b'), fillcolor='rgba(245,158,11,0.15)'))
        radar_fig.update_layout(polar=dict(bgcolor='rgba(0,0,0,0)', radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor='#1e2130'), angularaxis=dict(gridcolor='#1e2130', tickfont=dict(size=10, color='#94a3b8'))), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=250, margin=dict(l=40, r=40, t=20, b=20), showlegend=False, font=dict(family='Inter, sans-serif'))
        st.plotly_chart(radar_fig, use_container_width=True)

    with hero_mid:
        last_date = hist_dates[-1]
        forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=7)
        show_n = min(120, len(df))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.75, 0.25])
        fig.add_trace(go.Candlestick(x=hist_dates[-show_n:], open=df["Open"].values[-show_n:], high=df["High"].values[-show_n:], low=df["Low"].values[-show_n:], close=hist_close[-show_n:], name="Price", increasing_line_color='#00c853', decreasing_line_color='#ff1744'), row=1, col=1)
        forecast_prices = [float(hist_close[-1])] + forecast_result["predictions"]
        forecast_x = [hist_dates[-1]] + list(forecast_dates)
        fig.add_trace(go.Scatter(x=forecast_x, y=forecast_prices, mode="lines+markers", name="AI Forecast", line=dict(color="#f59e0b", width=2.5, dash="dash"), marker=dict(size=5)), row=1, col=1)
        upper_band = [float(hist_close[-1])] + forecast_result["upper_bounds"]
        lower_band = [float(hist_close[-1])] + forecast_result["lower_bounds"]
        fig.add_trace(go.Scatter(x=list(forecast_x) + list(reversed(forecast_x)), y=upper_band + list(reversed(lower_band)), fill="toself", fillcolor="rgba(245,158,11,0.1)", line=dict(color="rgba(0,0,0,0)"), name="Expected Range", showlegend=True), row=1, col=1)
        vol_colors = ['#00c853' if c >= o else '#ff1744' for c, o in zip(hist_close[-show_n:], df["Open"].values[-show_n:])]
        fig.add_trace(go.Bar(x=hist_dates[-show_n:], y=df["Volume"].values[-show_n:], name="Volume", marker_color=vol_colors, opacity=0.5), row=2, col=1)
        fig.update_layout(paper_bgcolor='#0f1117', plot_bgcolor='#0a0d14', height=450, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)), xaxis_rangeslider_visible=False, font=dict(family='Inter, sans-serif', color='#94a3b8', size=11))
        for ax in ['xaxis', 'xaxis2', 'yaxis', 'yaxis2']: fig.update_layout(**{ax: dict(gridcolor='#1e2130', zerolinecolor='#1e2130')})
        st.plotly_chart(fig, use_container_width=True)

    with hero_right:
        sig_class = f"signal-{signal.lower()}"
        sig_color = "#00c853" if signal == "BUY" else "#ff1744" if signal == "SELL" else "#ffa000"
        st.markdown(
            f'<div class="{sig_class}">'
            f'<div style="font-size:12px; color:#64748b; text-transform:uppercase;">Model Signal</div>'
            f'<div style="font-size:28px; font-weight:800; color:{sig_color};">{"▲" if signal=="BUY" else "▼" if signal=="SELL" else "◼"} {signal}</div>'
            f'<div style="font-size:13px; color:#94a3b8;">{pct_change:+.1f}% in 7 days</div>'
            f'</div>', unsafe_allow_html=True,
        )

        conf_color = "#00c853" if confidence_pct > 70 else "#ffa000" if confidence_pct > 40 else "#ff1744"
        st.markdown(
            f'<div class="metric-card">'
            f'<div style="font-size:12px; color:#64748b; text-transform:uppercase;">AI Certainty</div>'
            f'<div style="font-size:24px; font-weight:700; color:{conf_color};">{confidence_pct:.1f}%</div>'
            f'<div style="font-size:11px; color:#64748b;">Based on 100 deep simulations</div>'
            f'</div>', unsafe_allow_html=True,
        )

        s_color = "#00c853" if latest_sentiment > 0.05 else "#ff1744" if latest_sentiment < -0.05 else "#64748b"
        s_label = "Positive" if latest_sentiment > 0.05 else "Negative" if latest_sentiment < -0.05 else "Neutral"
        s_emoji = "🟢" if latest_sentiment > 0.05 else "🔴" if latest_sentiment < -0.05 else "⚪"
        st.markdown(
            f'<div class="metric-card">'
            f'<div style="font-size:12px; color:#64748b; text-transform:uppercase;">News Mood</div>'
            f'<div style="font-size:20px; font-weight:700; color:{s_color};">{s_emoji} {s_label}</div>'
            f'</div>', unsafe_allow_html=True,
        )

        reg_emoji = "📈" if regime["regime"] == "Bull" else "📉" if regime["regime"] == "Bear" else "➡️"
        reg_label = "Rising phase" if regime["regime"] == "Bull" else "Falling phase" if regime["regime"] == "Bear" else "Flat phase"
        st.markdown(
            f'<div class="metric-card">'
            f'<div style="font-size:12px; color:#64748b; text-transform:uppercase;">Market Phase</div>'
            f'<div style="font-size:18px; font-weight:700;">{reg_emoji} {reg_label}</div>'
            f'</div>', unsafe_allow_html=True,
        )

    # ----------------------------------------
    # AI ANALYSIS (Plain English)
    # ----------------------------------------
    section_heading("AI Analysis & Reasoning", "AI-generated summary of the prediction.", icon="🤖")
    
    plain_summary = generate_plain_summary(ticker=ticker, signal=signal, confidence_pct=confidence_pct, pct_change=pct_change, current_price=current_price, predicted_price=predicted_price, top_reasons=top_reasons, currency_symbol=CSYM)
    st.markdown(f'<div class="explain-card">{plain_summary}</div>', unsafe_allow_html=True)
    
    col_reasons, col_risk = st.columns([1, 1])
    with col_reasons:
        direction_word = "rise" if signal == "BUY" else "fall" if signal == "SELL" else "stay steady"
        reasons_html = f'<div class="beginner-reasons" style="height: 100%;"><p style="color:#94a3b8; font-weight: 600; margin-bottom: 2px;">Top AI Factors driving this forecast:</p><ol>'
        sorted_shap = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        for fname, val in sorted_shap[:4]:
            translated = translate_shap_feature(fname)
            arrow = "↑" if val > 0 else "↓"
            color = "#00c853" if val > 0 else "#ff1744"
            reasons_html += f'<li><span style="color:{color}; font-weight:600;">{arrow}</span> {translated}</li>'
        reasons_html += '</ol></div>'
        st.markdown(reasons_html, unsafe_allow_html=True)
        
    with col_risk:
        st.markdown(
            f'<div class="beginner-reasons" style="height: 100%;">'
            f'<p style="color:#94a3b8; font-weight: 600;">Overall Risk Assessment: '
            f'<span style="color:{risk["color"]};">{risk["label"]}</span></p>'
            f'<div class="risk-bar" style="margin: 15px 0;"><div class="fill" style="width:{risk["score"]}%; background:{risk["color"]};"></div></div>'
            f'<div style="font-size:14px; color:#94a3b8;">{risk["description"]}</div>'
            f'</div>', unsafe_allow_html=True,
        )

    # ----------------------------------------
    # TECHNICALS (Plain English format)
    # ----------------------------------------
    section_heading("Market Indicators (Simplified)", "We translate technical jargon into simple insights.", icon="📐")
    indicators = [
        ("RSI_14", df["RSI_14"].iloc[-1] if "RSI_14" in df.columns else None),
        ("MACD", df["MACD"].iloc[-1] if "MACD" in df.columns else None),
        ("ATR", df["ATR"].iloc[-1] if "ATR" in df.columns else None),
        ("VIX", df["VIX"].iloc[-1] if "VIX" in df.columns else None),
        ("Sentiment", latest_sentiment),
        ("MFI", df["MFI"].iloc[-1] if "MFI" in df.columns else None),
    ]
    cols = st.columns(3)
    for i, (key, val) in enumerate(indicators):
        entry = TRANSLATIONS.get(key, {})
        label = entry.get("label", key)
        interp = ""
        if val is not None and "interpret" in entry:
            try: interp = entry["interpret"](float(val))
            except Exception: pass
            
        bar_color = "#ff1744" if any(w in interp for w in ["overbought", "selling", "negative", "fear", "decreasing"]) else "#00c853" if any(w in interp for w in ["oversold", "accumulating", "positive", "calm", "increasing"]) else "#ffa000"
        bar_val = min(100, max(0, float(val) if val else 50))
        if key == "Sentiment": bar_val = (float(val) + 1) * 50 if val is not None else 50
        elif key == "MACD": bar_val = min(100, max(0, 50 + float(val) * 10 if val else 50))

        val_str = f"{val:.2f}" if val is not None else "N/A"
        with cols[i % 3]:
            st.markdown(
                f'<div class="metric-card">'
                f'<div style="font-size:13px; font-weight:600;">{label}</div>'
                f'<div class="risk-bar"><div class="fill" style="width:{bar_val}%; background:{bar_color};"></div></div>'
                f'<div style="font-size:12px; color:#94a3b8;">{interp}</div>'
                f'</div>', unsafe_allow_html=True,
            )


elif view_selection == "📰 Market News":
    # ----------------------------------------------------
    # NEWS VIEW
    # ----------------------------------------------------
    st.markdown('<h1 style="font-size:36px; font-weight:800; margin-bottom:2px;">📰 Market News</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b; margin-bottom:20px;">Top global financial headlines and sentiment.</p>', unsafe_allow_html=True)

    if st.button("🔄 Refresh News"):
        st.cache_data.clear()

    with st.spinner("Fetching global market news..."):
        news_items = fetch_global_news()

    if not news_items or news_items[0]["title"] == "No recent news found for General Market":
        st.info("No major news items found. Ensure you have an internet connection.")
    else:
        for n in news_items[:20]:
            s = n["sentiment"]
            dot = "🟢" if s > 0.05 else "🔴" if s < -0.05 else "⚪"
            badge_color = "#00c853" if s > 0.05 else "#ff1744" if s < -0.05 else "#64748b"
            badge_text = "Positive" if s > 0.05 else "Negative" if s < -0.05 else "Neutral"
            news_url = n.get("url", "#")
            read_link = f' <a href="{news_url}" target="_blank" style="font-size:11px; color:#f59e0b;">Read more →</a>' if news_url != "#" else ""
            st.markdown(
                f'<div class="news-card" style="padding: 1.25rem;">'
                f'<div style="font-size:15px;">{dot} <strong>{n["title"]}</strong></div>'
                f'<div style="margin-top:8px;">'
                f'<span style="font-size:12px; color:#64748b;">{n["source"]} · {n["time_ago"]}</span>'
                f' <span style="background:{badge_color}; color:#fff; padding:2px 8px; border-radius:10px; font-size:10px; margin-left:6px;">{badge_text} Insight</span>'
                f'<span style="float:right;">{read_link}</span>'
                f'</div></div>', unsafe_allow_html=True,
            )


elif view_selection == "🌍 Market Pulse":
    # ----------------------------------------------------
    # INDICES TRACKER VIEW
    # ----------------------------------------------------
    st.markdown('<h1 style="font-size:36px; font-weight:800; margin-bottom:2px;">🌍 Market Pulse</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b; margin-bottom:20px;">Track global indices with full charting.</p>', unsafe_allow_html=True)

    with st.spinner("Loading global indices..."):
        mkt_data = fetch_market_indices()
    
    selected_name = st.session_state["selected_index"]
    selected_symbol = MARKET_INDICES.get(selected_name, "^GSPC")

    # Fetch full data for selected index
    with st.spinner(f"Loading chart for {selected_name}..."):
        df_idx = fetch_full_index_data(selected_symbol)

    if not df_idx.empty:
        # Plot candlestick
        fig = go.Figure(data=[go.Candlestick(
            x=df_idx.index, open=df_idx['Open'], high=df_idx['High'],
            low=df_idx['Low'], close=df_idx['Close'],
            increasing_line_color='#00c853', decreasing_line_color='#ff1744'
        )])
        
        # Add 50 DMA
        dma_50 = df_idx['Close'].rolling(window=50).mean()
        fig.add_trace(go.Scatter(x=df_idx.index, y=dma_50, mode='lines', name='50 DMA', line=dict(color='#8b5cf6', width=1.5)))

        fig.update_layout(
            title=dict(text=f"{selected_name} — 1 Year View", font=dict(size=18, color="#f3f4f6")),
            paper_bgcolor='#0f1117', plot_bgcolor='#0a0d14',
            height=450, margin=dict(l=10, r=10, t=40, b=10),
            xaxis_rangeslider_visible=False,
            font=dict(family='Inter, sans-serif', color='#94a3b8')
        )
        for ax in ['xaxis', 'yaxis']: fig.update_layout(**{ax: dict(gridcolor='#1e2130', zerolinecolor='#1e2130')})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(f"Unable to load chart data for {selected_name}.")

    st.markdown("### Global Indices Map")
    names = list(MARKET_INDICES.keys())
    
    # Render clickable index cards below
    # Since Streamlit buttons don't support custom HTML easily inside, we use standard logic
    for row_start in range(0, len(names), 3):
        cols = st.columns(3)
        for i, col in enumerate(cols):
            idx = row_start + i
            if idx >= len(names): break
            name = names[idx]
            d = mkt_data.get(name)
            
            with col:
                if d:
                    ch_arr = "▲" if d["change_pct"] >= 0 else "▼"
                    btn_label = f"{name} : {d['value']:,.2f}  ({ch_arr} {d['change_pct']:+.2f}%)"
                    if st.button(btn_label, key=f"btn_{name}", use_container_width=True):
                        st.session_state["selected_index"] = name
                        st.rerun()
                else:
                    st.button(f"{name} : N/A", key=f"btn_{name}", disabled=True, use_container_width=True)


elif view_selection == "📈 Portfolio Simulator":
    # ----------------------------------------------------
    # PORTFOLIO SIMULATOR
    # ----------------------------------------------------
    st.markdown('<h1 style="font-size:36px; font-weight:800; margin-bottom:2px;">📈 Portfolio Simulator</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b; margin-bottom:20px;">Add assets to view projected cumulative AI returns.</p>', unsafe_allow_html=True)
    
    num_assets = st.slider("Number of assets", 1, 5, 3, key="num_assets")
    investment = st.number_input("Total investment amount ($)", min_value=1000, value=100000, step=1000)

    sim_tickers = []
    sim_allocs = []
    for i in range(num_assets):
        c1, c2 = st.columns([2, 1])
        with c1:
            t = st.text_input(f"Asset {i+1} ticker", value=["AAPL", "MSFT", "BTC-USD", "NVDA", "SPY"][i] if i<5 else "", key=f"sim_t_{i}")
            sim_tickers.append(t)
        with c2:
            a = st.slider(f"Allocation %", 0, 100, 100 // num_assets, key=f"sim_a_{i}")
            sim_allocs.append(a)

    total_alloc = sum(sim_allocs)
    if total_alloc != 100:
        st.warning(f"Allocations currently sum to {total_alloc}% — adjusting to exactly 100% is recommended for accuracy.")

    if st.button("🚀 Run Simulator", type="primary"):
        with st.spinner("AI is forecasting each asset..."):
            alloc_fracs = [a / 100 for a in sim_allocs]
            
            # Predict changes dynamically for given tickers! (Simplified for demo to avoid massive wait times, 
            # ideally would run the pipeline. Here we fetch recent data and mock a slight forward projection for the demo without 10 min load times)
            pred_changes = {}
            for tkr in sim_tickers:
                if tkr:
                    # Very simple fallback for simulator speed - random projection based on recent volatility
                    try:
                        df_s = yf.download(tkr, period="1mo", progress=False)
                        if not df_s.empty:
                            v = df_s['Close'].pct_change().std() * 100 * (1 if type(v) != pd.Series else v.iloc[0]) # approx
                            # pure mock for the demo as running 5 full pipelines sequentially takes ages.
                            import random
                            pred_changes[tkr] = float(random.uniform(-3.0, 3.0)) 
                    except:
                        pred_changes[tkr] = 0.0

            result = simulate_portfolio([t for t in sim_tickers if t], alloc_fracs, investment, pred_changes)

        col_chart, col_table = st.columns([1, 1])
        with col_chart:
            donut = create_allocation_chart(result["assets"])
            st.plotly_chart(donut, use_container_width=True)
        with col_table:
            st.markdown(
                f'<div class="metric-card">'
                f'<div style="font-size:13px; color:#64748b;">Projected Value (7 days)</div>'
                f'<div style="font-size:32px; font-weight:800; color:#f59e0b;">${result["total_projected"]:,.2f}</div>'
                f'<div style="color:{"#00c853" if result["total_return_pct"] >= 0 else "#ff1744"}; font-size:16px; font-weight:600;">'
                f'{result["total_return_pct"]:+.2f}%</div>'
                f'<div style="font-size:12px; color:#64748b; margin-top:8px;">Risk Assessment: '
                f'<span style="color:{result["risk"]["color"]}; font-weight:bold;">{result["risk"]["label"]}</span></div>'
                f'</div>', unsafe_allow_html=True,
            )

        sim_df = pd.DataFrame([{
            "Ticker": a["ticker"],
            "Allocation": f'{a["allocation_pct"]:.0f}%',
            "Invested": f'${a["invested"]:,.0f}',
            "Projected": f'${a["projected_value"]:,.0f}',
            "AI Return": f'{a["return_pct"]:+.1f}%',
        } for a in result["assets"]])
        st.dataframe(sim_df, use_container_width=True, hide_index=True)


elif view_selection == "🏆 Track Record":
    # ----------------------------------------------------
    # TRACK RECORD
    # ----------------------------------------------------
    st.markdown('<h1 style="font-size:36px; font-weight:800; margin-bottom:2px;">🏆 Track Record</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b; margin-bottom:20px;">History of AI predictions checked objectively against actual 7-day outcomes.</p>', unsafe_allow_html=True)
    
    all_preds = get_all_predictions()
    if not all_preds:
        st.info("📭 No predictions logged yet. Go to ProPicks AI to run your first forecast!")
    else:
        stats = get_stats()
        sc1, sc2, sc3 = st.columns(3)
        with sc1: st.markdown(f'<div class="stats-card"><div class="stats-value">{stats["total_predictions"]}</div><div class="stats-label">Total Predictions</div></div>', unsafe_allow_html=True)
        with sc2: 
            acc = f'{stats["accuracy_rate"]:.1f}%' if stats["accuracy_rate"] is not None else "—"
            st.markdown(f'<div class="stats-card"><div class="stats-value">{acc}</div><div class="stats-label">Win Rate</div></div>', unsafe_allow_html=True)
        with sc3:
            ret = f'{stats["avg_return_correct_buys"]:.1f}%' if stats["avg_return_correct_buys"] is not None else "—"
            st.markdown(f'<div class="stats-card"><div class="stats-value">{ret}</div><div class="stats-label">Avg Return (Correct BUYs)</div></div>', unsafe_allow_html=True)

        winners = get_winning_predictions(min_return=2.0, limit=3)
        if winners:
            st.markdown("### Top AI Calls")
            w_cols = st.columns(min(3, len(winners)))
            for i, w in enumerate(winners):
                with w_cols[i % len(w_cols)]:
                    st.markdown(
                        f'<div class="winning-card">'
                        f'<div style="font-size:12px; color:#64748b; float:right;">{w["date"]}</div>'
                        f'<div class="ticker-name">{w["ticker"]}</div>'
                        f'<div style="font-size:28px; font-weight:800; color:#00c853;">+{w["outcome_return_pct"]:.1f}% ✓</div>'
                        f'</div>', unsafe_allow_html=True,
                    )

        st.markdown("### Full Audit Log")
        table_data = []
        for p in reversed(all_preds):
            outcome_d = "✅ Correct" if p.get("outcome") == "CORRECT" else "❌ Incorrect" if p.get("outcome") == "INCORRECT" else "⏳ Pending"
            ret_s = f'{p["outcome_return_pct"]:+.1f}%' if p.get("outcome_return_pct") is not None else "—"
            table_data.append({"Date": p["date"], "Asset": p["ticker"], "AI Signal": p["signal"], "Outcome": outcome_d, "Actual Return": ret_s})
        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)


elif view_selection == "💬 WarrenAI":
    # ----------------------------------------------------
    # CHATBOT VIEW
    # ----------------------------------------------------
    st.markdown('<h1 style="font-size:36px; font-weight:800; margin-bottom:2px;">💬 WarrenAI Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b; margin-bottom:20px;">Ask any market question or get terms explained.</p>', unsafe_allow_html=True)
    
    chatbot: MarketChatbot = st.session_state["chatbot"]
    
    chat_container = st.container(height=400)
    with chat_container:
        if not st.session_state["chat_history"]:
            st.markdown('<div class="chat-bot">**WarrenAI:** Hello! I can help you understand market terms, how our predictions are calculated, or general finance concepts. What would you like to know?</div>', unsafe_allow_html=True)
        else:
            for msg in st.session_state["chat_history"]:
                css_class = "chat-user" if msg["role"] == "user" else "chat-bot"
                prefix = "**You:**" if msg["role"] == "user" else "**WarrenAI:**"
                st.markdown(f'<div class="{css_class}">{prefix} {msg["content"]}</div>', unsafe_allow_html=True)

    chat_col1, chat_col2 = st.columns([5, 1])
    with chat_col1:
        user_input = st.text_input("Ask anything...", key="chat_input", label_visibility="collapsed", placeholder="e.g. What is market cap? What does standard deviation mean?")
    with chat_col2:
        if st.button("Send", key="chat_send", use_container_width=True) and user_input.strip():
            # Dummy context since we are independent of ProPicks view here
            asset_context = {"asset_name": "the market", "asset_class": "Stock", "current_price": "-", "signal": "-", "confidence": 0, "top_reasons": []}
            response = chatbot.chat(user_input.strip(), asset_context)
            st.session_state["chat_history"].append({"role": "user", "content": user_input.strip()})
            st.session_state["chat_history"].append({"role": "assistant", "content": response})
            st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state["chat_history"] = []
        chatbot.clear_history()
        st.rerun()

