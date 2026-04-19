"""
============================================================
STEP 7 — STREAMLIT DASHBOARD
============================================================
Interactive dashboard with:
  Section 1: Price chart + 7-day forecast + confidence band
  Section 2: Signal cards (sentiment, confidence, trend)
  Section 3: SHAP explainability bar chart
  Section 4: Model comparison table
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

from data_pipeline import build_dataset, fetch_news_sentiment
from feature_engineering import prepare_data
from models import LSTMModel, TemporalTransformer, EnsembleMLP
from inference import predict_single, forecast_n_days, mc_dropout_predict
from explainability import compute_shap_values, plot_shap_bar, _mock_shap_values


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Stock Price Prediction System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        color: #e2e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
        border-right: 1px solid #334155;
    }

    /* Signal cards */
    .signal-card {
        background: linear-gradient(135deg, #1e293b, #334155);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        border: 1px solid #475569;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .signal-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    .card-label {
        font-size: 14px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }
    .card-value {
        font-size: 36px;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .card-sub {
        font-size: 13px;
        color: #94a3b8;
    }

    /* Badge styles */
    .badge-buy { background: #22c55e; color: #0f172a; padding: 6px 18px; border-radius: 20px; font-weight: 700; font-size: 18px; display: inline-block; }
    .badge-hold { background: #64748b; color: #f1f5f9; padding: 6px 18px; border-radius: 20px; font-weight: 700; font-size: 18px; display: inline-block; }
    .badge-sell { background: #ef4444; color: #ffffff; padding: 6px 18px; border-radius: 20px; font-weight: 700; font-size: 18px; display: inline-block; }

    /* Section headings */
    .section-heading {
        font-size: 22px;
        font-weight: 700;
        color: #f1f5f9;
        margin-top: 32px;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 2px solid #3b82f6;
    }

    /* Title */
    .main-title {
        font-size: 42px;
        font-weight: 800;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }
    .main-subtitle {
        font-size: 16px;
        color: #94a3b8;
        margin-bottom: 32px;
    }

    /* Hide default Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    ticker = st.text_input(
        "📊 Stock Ticker",
        value="AAPL",
        help="Yahoo Finance ticker symbol (e.g. AAPL, TSLA)",
    )

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input(
            "From",
            value=dt.date.today() - dt.timedelta(days=3*365),
        )
    with col2:
        end_date = st.date_input("To", value=dt.date.today())

    newsapi_key = st.text_input(
        "🔑 NewsAPI Key (optional)",
        type="password",
        help="Get a free key at newsapi.org. Leave blank for mock sentiment.",
    )

    st.markdown("---")
    run_button = st.button("🚀 Run Prediction", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#64748b; font-size:12px;'>"
        "Built with PyTorch • FinBERT • SHAP<br>MC Dropout Uncertainty"
        "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# MAIN PANEL HEADER
# ============================================================

st.markdown('<div class="main-title">📈 Stock Price Prediction System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="main-subtitle">'
    'Multi-signal ensemble forecasting with uncertainty estimation & AI explainability'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# HELPER: load or train models
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "checkpoints"
SEQ_LENGTH = 60


@st.cache_data(show_spinner="Fetching data & computing indicators...")
def load_data(ticker_sym: str):
    """Fetch and prepare the dataset."""
    df = build_dataset(
        ticker=ticker_sym,
        newsapi_key=newsapi_key if newsapi_key else None,
        save_csv=True,
    )
    return df


def load_models(n_features: int):
    """Load model checkpoints if available, otherwise create untrained models."""
    lstm_model = LSTMModel(input_size=n_features).to(DEVICE)
    transformer_model = TemporalTransformer(input_size=n_features).to(DEVICE)
    ensemble_model = EnsembleMLP().to(DEVICE)

    lstm_path = os.path.join(CHECKPOINT_DIR, "LSTM_best.pt")
    tfm_path = os.path.join(CHECKPOINT_DIR, "Transformer_best.pt")
    ens_path = os.path.join(CHECKPOINT_DIR, "ensemble_best.pt")

    models_loaded = True
    if os.path.exists(lstm_path):
        lstm_model.load_state_dict(torch.load(lstm_path, map_location=DEVICE, weights_only=True))
        st.sidebar.success("✓ LSTM checkpoint loaded")
    else:
        models_loaded = False

    if os.path.exists(tfm_path):
        transformer_model.load_state_dict(torch.load(tfm_path, map_location=DEVICE, weights_only=True))
        st.sidebar.success("✓ Transformer checkpoint loaded")
    else:
        models_loaded = False

    if os.path.exists(ens_path):
        ensemble_model.load_state_dict(torch.load(ens_path, map_location=DEVICE, weights_only=True))
        st.sidebar.success("✓ Ensemble checkpoint loaded")
    else:
        models_loaded = False

    return lstm_model, transformer_model, ensemble_model, models_loaded


# ============================================================
# MAIN EXECUTION
# ============================================================

if run_button:

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------
    with st.spinner("📡 Fetching stock data and computing indicators..."):
        try:
            df = load_data(ticker)
        except Exception as e:
            st.error(f"❌ Failed to fetch data: {e}")
            st.stop()

    with st.spinner("⚙️ Preparing features and sequences..."):
        data = prepare_data(df, seq_length=SEQ_LENGTH)

    n_features = data["X_train"].shape[2]

    # --------------------------------------------------------
    # MODELS
    # --------------------------------------------------------
    with st.spinner("🧠 Loading models..."):
        lstm_model, transformer_model, ensemble_model, models_loaded = load_models(n_features)

    if not models_loaded:
        st.warning(
            "⚠️ Model checkpoints not found. Please run `python train.py` first to train the models. "
            "Showing demo predictions with untrained weights."
        )

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------
    with st.spinner("🔮 Running predictions with uncertainty estimation..."):
        # Last test sequence
        last_seq = data["X_test"][-1]  # (seq_len, features)
        target_scaler = data["target_scaler"]

        # Single-step prediction
        single_result = predict_single(
            lstm_model, transformer_model, ensemble_model,
            last_seq, target_scaler, mc_samples=100, device=DEVICE,
        )

        # 7-day forecast
        forecast_result = forecast_n_days(
            lstm_model, transformer_model, ensemble_model,
            last_seq, target_scaler, n_days=7, mc_samples=100, device=DEVICE,
        )

    # --------------------------------------------------------
    # SENTIMENT
    # --------------------------------------------------------
    with st.spinner("💬 Analysing sentiment..."):
        sent_df = fetch_news_sentiment(ticker, api_key=newsapi_key if newsapi_key else None, days_back=7)
        if sent_df is not None and not sent_df.empty:
            latest_sentiment = float(sent_df["Sentiment"].iloc[-1])
        else:
            latest_sentiment = 0.0

    # ========================================================
    # SECTION 1 — PRICE CHART + FORECAST
    # ========================================================

    st.markdown('<div class="section-heading">📊 Price Chart & 7-Day Forecast</div>', unsafe_allow_html=True)

    # Historical prices
    hist_close = df["Close"].values
    hist_dates = df.index

    # Forecast dates (next 7 business days)
    last_date = hist_dates[-1]
    forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=7)

    fig = go.Figure()

    # Historical line
    fig.add_trace(go.Scatter(
        x=hist_dates[-120:],  # show last ~6 months
        y=hist_close[-120:],
        mode="lines",
        name="Historical Close",
        line=dict(color="#3b82f6", width=2),
    ))

    # Forecast line (dashed)
    # Connect forecast to last historical point
    forecast_prices = [float(hist_close[-1])] + forecast_result["predictions"]
    forecast_x = [hist_dates[-1]] + list(forecast_dates)

    fig.add_trace(go.Scatter(
        x=forecast_x,
        y=forecast_prices,
        mode="lines+markers",
        name="Forecast",
        line=dict(color="#8b5cf6", width=2.5, dash="dash"),
        marker=dict(size=6, color="#8b5cf6"),
    ))

    # Confidence band
    upper_band = [float(hist_close[-1])] + forecast_result["upper_bounds"]
    lower_band = [float(hist_close[-1])] + forecast_result["lower_bounds"]

    fig.add_trace(go.Scatter(
        x=list(forecast_x) + list(reversed(forecast_x)),
        y=upper_band + list(reversed(lower_band)),
        fill="toself",
        fillcolor="rgba(139, 92, 246, 0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% Confidence Interval",
        showlegend=True,
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)",
        height=500,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
        yaxis=dict(gridcolor="#334155", zerolinecolor="#334155", title="Price"),
        font=dict(family="Inter, sans-serif", color="#e2e8f0"),
    )

    st.plotly_chart(fig, use_container_width=True)

    # ========================================================
    # SECTION 2 — SIGNAL CARDS
    # ========================================================

    st.markdown('<div class="section-heading">📡 Market Signals</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    # --- Sentiment Card ---
    with col1:
        if latest_sentiment > 0.05:
            sent_color = "#22c55e"
            sent_label = "Positive"
            sent_emoji = "🟢"
        elif latest_sentiment < -0.05:
            sent_color = "#ef4444"
            sent_label = "Negative"
            sent_emoji = "🔴"
        else:
            sent_color = "#64748b"
            sent_label = "Neutral"
            sent_emoji = "⚪"

        st.markdown(f"""
        <div class="signal-card">
            <div class="card-label">Market Sentiment</div>
            <div class="card-value" style="color: {sent_color};">{sent_emoji} {latest_sentiment:+.2f}</div>
            <div class="card-sub">{sent_label} — FinBERT Analysis</div>
        </div>
        """, unsafe_allow_html=True)

    # --- Confidence Card ---
    with col2:
        confidence_pct = single_result["confidence"] * 100
        if confidence_pct > 70:
            conf_color = "#22c55e"
        elif confidence_pct > 40:
            conf_color = "#eab308"
        else:
            conf_color = "#ef4444"

        st.markdown(f"""
        <div class="signal-card">
            <div class="card-label">Model Confidence</div>
            <div class="card-value" style="color: {conf_color};">{confidence_pct:.1f}%</div>
            <div class="card-sub">MC Dropout (100 samples)</div>
        </div>
        """, unsafe_allow_html=True)

    # --- Trend Signal Card ---
    with col3:
        current_price = float(hist_close[-1])
        predicted_price = single_result["ensemble_pred"]
        pct_change = ((predicted_price - current_price) / current_price) * 100

        if pct_change > 2:
            trend_badge = '<span class="badge-buy">▲ BUY</span>'
            trend_detail = f"+{pct_change:.2f}%"
        elif pct_change < -2:
            trend_badge = '<span class="badge-sell">▼ SELL</span>'
            trend_detail = f"{pct_change:.2f}%"
        else:
            trend_badge = '<span class="badge-hold">◼ HOLD</span>'
            trend_detail = f"{pct_change:+.2f}%"

        st.markdown(f"""
        <div class="signal-card">
            <div class="card-label">Trend Signal</div>
            <div class="card-value">{trend_badge}</div>
            <div class="card-sub">{trend_detail} predicted change</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ========================================================
    # SECTION 3 — SHAP EXPLAINABILITY
    # ========================================================

    st.markdown(
        '<div class="section-heading">🧪 Why did the model predict this?</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Computing SHAP explanations..."):
        feature_names = data["feature_names"]

        # Use a subset of training data as background
        bg_size = min(100, data["X_train"].shape[0])
        background = data["X_train"][:bg_size].to(DEVICE)

        shap_dict = compute_shap_values(
            lstm_model, last_seq, background, feature_names, device=DEVICE,
        )

    shap_fig = plot_shap_bar(shap_dict)
    shap_fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)",
        font=dict(color="#e2e8f0"),
        xaxis=dict(gridcolor="#334155"),
    )
    st.plotly_chart(shap_fig, use_container_width=True)

    # ========================================================
    # SECTION 4 — MODEL COMPARISON TABLE
    # ========================================================

    st.markdown(
        '<div class="section-heading">🏆 Model Comparison</div>',
        unsafe_allow_html=True,
    )

    comparison_data = {
        "Model": ["🔵 LSTM (MC Dropout)", "🟣 Temporal Transformer", "🟡 Ensemble"],
        "Predicted Price": [
            f"₹{single_result['lstm_pred']:,.2f}",
            f"₹{single_result['transformer_pred']:,.2f}",
            f"₹{single_result['ensemble_pred']:,.2f}",
        ],
        "Confidence": [
            f"{single_result['confidence'] * 100:.1f}%",
            "—",  # Transformer doesn't use MC dropout
            f"{np.mean(forecast_result['confidences']) * 100:.1f}%",
        ],
        "95% CI Lower": [
            f"₹{single_result['lower_bound']:,.2f}",
            "—",
            f"₹{forecast_result['lower_bounds'][0]:,.2f}",
        ],
        "95% CI Upper": [
            f"₹{single_result['upper_bound']:,.2f}",
            "—",
            f"₹{forecast_result['upper_bounds'][0]:,.2f}",
        ],
    }

    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )

    # Forecast table
    st.markdown(
        '<div class="section-heading">📅 7-Day Forecast Detail</div>',
        unsafe_allow_html=True,
    )

    forecast_table = pd.DataFrame({
        "Date": [d.strftime("%Y-%m-%d") for d in forecast_dates],
        "Predicted Price": [f"₹{p:,.2f}" for p in forecast_result["predictions"]],
        "Lower Bound": [f"₹{l:,.2f}" for l in forecast_result["lower_bounds"]],
        "Upper Bound": [f"₹{u:,.2f}" for u in forecast_result["upper_bounds"]],
        "Confidence": [f"{c*100:.1f}%" for c in forecast_result["confidences"]],
    })
    st.dataframe(forecast_table, use_container_width=True, hide_index=True)


# ============================================================
# DEFAULT STATE (before clicking Run)
# ============================================================

else:
    st.markdown("""
    <div style="
        text-align: center;
        padding: 80px 20px;
        color: #64748b;
    ">
        <div style="font-size: 64px; margin-bottom: 16px;">🚀</div>
        <div style="font-size: 24px; font-weight: 600; color: #94a3b8; margin-bottom: 8px;">
            Ready to Predict
        </div>
        <div style="font-size: 16px; max-width: 500px; margin: 0 auto;">
            Enter a stock ticker in the sidebar and click <strong>Run Prediction</strong> to see
            AI-powered price forecasts with uncertainty estimation and SHAP explainability.
        </div>
        <div style="margin-top: 32px; font-size: 14px; color: #475569;">
            💡 <strong>Tip:</strong> Run <code>python train.py</code> first to train the models
            for accurate predictions.
        </div>
    </div>
    """, unsafe_allow_html=True)
