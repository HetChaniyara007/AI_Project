# 🔮 MarketOracle AI

**Universal Market Intelligence — Predict anything. Understand everything.**

MarketOracle AI is an AI-powered market prediction and education system built with PyTorch, Streamlit, and Plotly. It supports **any tradeable asset** — stocks, crypto, ETFs, commodities, forex, and indices — and provides beginner-friendly explanations alongside expert-level analysis.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Universal Asset Support** | Predict any asset with a Yahoo Finance ticker — Indian/US stocks, BTC, Gold, EUR/USD, NIFTY, SPY... |
| **Ensemble AI Models** | LSTM + Temporal Transformer + Ensemble MLP with MC Dropout uncertainty estimation |
| **Beginner / Expert Mode** | Toggle between plain English explanations and full technical detail |
| **AI Chatbot** | Ask questions about markets, predictions, and 40+ financial terms |
| **Live News Feed** | Scrolling news ticker with real-time sentiment analysis |
| **Asset DNA Radar** | Unique visual fingerprint showing volatility, momentum, trend, fear link, news sensitivity, liquidity |
| **Market Regime Detection** | Automatically classifies Bull / Bear / Sideways conditions |
| **Risk Score Card** | 0-100 risk assessment based on VIX, regime, volatility, and signal |
| **Portfolio Simulator** | What-if tool — add up to 5 assets, set allocations, see projected returns |
| **Prediction History** | Tracks all predictions with 7-day outcome verification |
| **Global Market Pulse** | Live dashboard for 9 major indices (NIFTY, S&P 500, Gold, VIX...) |
| **SHAP Explainability** | See exactly which factors drove each prediction |

---

## 📁 Project Structure

```
AI_project/
├── app.py                  # Main Streamlit dashboard
├── asset_resolver.py       # Universal asset detection & DNA radar
├── regime_detector.py      # Bull/Bear/Sideways classifier & risk score
├── news_fetcher.py         # Live news with sentiment (NewsAPI/RSS/yfinance)
├── chatbot.py              # AI chatbot (rule-based + optional Claude API)
├── market_knowledge.json   # 40+ financial term explanations
├── portfolio_simulator.py  # What-if portfolio analysis tool
├── translations.py         # Plain English translation layer
├── prediction_history.py   # Persistent prediction logging & outcome tracking
├── data_pipeline.py        # Data fetching, indicators, sentiment, MFI
├── feature_engineering.py  # Scaling & sequence generation
├── models.py               # LSTM, Transformer, Ensemble architectures
├── train.py                # Model training script
├── inference.py            # Prediction & uncertainty estimation
├── explainability.py       # SHAP feature attribution
├── requirements.txt        # Python dependencies
└── checkpoints/            # Saved model weights (created after training)
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-repo/AI_project.git
cd AI_project

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download TextBlob corpora (for news sentiment)
python -m textblob.download_corpora
```

### 2. Train Models (First Time Only)

```bash
python train.py
```

This trains the LSTM, Transformer, and Ensemble models on historical data. Checkpoints are saved to `checkpoints/`.

### 3. Run the Dashboard

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔧 Configuration

### API Keys (Optional)

| Key | Purpose | How to Get |
|-----|---------|------------|
| **NewsAPI** | Live news headlines | Free at [newsapi.org](https://newsapi.org) |
| **Anthropic** | AI chatbot (Claude) | [console.anthropic.com](https://console.anthropic.com) |

Enter keys in the sidebar, or set as environment variables:

```bash
set NEWSAPI_KEY=your_key_here
set ANTHROPIC_API_KEY=your_key_here
```

> **Note:** Both keys are optional. The system works fully without them using RSS news feeds and a built-in rule-based chatbot.

---

## 📊 Supported Asset Types

| Type | Example Tickers | Notes |
|------|----------------|-------|
| 🇮🇳 Indian Stocks | `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS` | NSE-listed |
| 🇺🇸 US Stocks | `AAPL`, `TSLA`, `NVDA`, `MSFT`, `GOOGL` | NYSE/NASDAQ |
| 📦 ETFs | `SPY`, `QQQ`, `NIFTYBEES.NS`, `GLD` | Exchange-traded funds |
| ₿ Crypto | `BTC-USD`, `ETH-USD`, `BNB-USD` | 24/7 trading |
| 🪙 Commodities | `GC=F` (Gold), `CL=F` (Oil), `SI=F` (Silver) | Futures contracts |
| 💱 Forex | `USDINR=X`, `EURUSD=X`, `GBPUSD=X` | Currency pairs |
| 📈 Indices | `^NSEI`, `^BSESN`, `^GSPC`, `^IXIC` | Market indices |

---

## 🧠 How It Works

1. **Data Pipeline** — Fetches OHLCV data, computes 10+ technical indicators (RSI, MACD, Bollinger Bands, EMA, ATR, MFI), retrieves news sentiment via FinBERT, and pulls VIX fear index data.

2. **Feature Engineering** — Normalizes features using MinMaxScaler and creates 60-day sliding window sequences for the neural networks.

3. **Ensemble Prediction** — Runs LSTM (with MC Dropout for uncertainty) and Temporal Transformer independently, then combines predictions through an Ensemble MLP.

4. **7-Day Forecast** — Iteratively predicts the next 7 business days with confidence intervals.

5. **Explainability** — SHAP (GradientExplainer) attributes prediction influence to each input feature.

6. **Regime Detection** — Classifies market conditions using EMA crossovers, ADX, VIX, and recent returns.

---

## ⚠️ Disclaimer

**MarketOracle AI is for educational and research purposes only.** This system does not constitute financial advice. Do not make real investment decisions based solely on these predictions. Always consult a qualified financial advisor and do your own research before investing.

---

## 📝 License

This project is for academic use.
