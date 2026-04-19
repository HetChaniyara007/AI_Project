# 📈 Stock Price Prediction System

A **multi-signal, uncertainty-aware stock price forecasting system** built with PyTorch. Combines LSTM (with MC Dropout), Temporal Transformer, and an Ensemble meta-learner — with FinBERT sentiment analysis, SHAP explainability, and an interactive Streamlit dashboard.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    DATA PIPELINE                         │
│  yfinance OHLCV ─► Technical Indicators (RSI, MACD,     │
│  Bollinger, EMA, ATR) ─► FinBERT Sentiment ─► VIX      │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│               FEATURE ENGINEERING                        │
│  MinMaxScaler (train-only fit) ─► 60-day sequences      │
│  ─► 80/10/10 chronological split ─► PyTorch tensors     │
└──────────────────────┬──────────────────────────────────┘
                       │
              ┌────────┴────────┐
              ▼                 ▼
     ┌────────────────┐ ┌──────────────────┐
     │  LSTM Model    │ │  Transformer     │
     │  (MC Dropout)  │ │  (Positional Enc)│
     │  2-layer, h=128│ │  d=64, nhead=4   │
     └───────┬────────┘ └────────┬─────────┘
             │                   │
             └─────────┬─────────┘
                       ▼
              ┌────────────────┐
              │  Ensemble MLP  │
              │  Meta-Learner  │
              └───────┬────────┘
                      │
         ┌────────────┼────────────┐
         ▼            ▼            ▼
   Prediction    Confidence    SHAP Values
   + 95% CI      Score        (Explainability)
```

---

## 🚀 Quick Start

### 1. Clone & Navigate

```bash
cd "Ai project"
```

### 2. Create Virtual Environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Get a Free NewsAPI Key

1. Go to [https://newsapi.org/register](https://newsapi.org/register)
2. Sign up for a **free** account
3. Copy your API key
4. Set it as an environment variable:

```bash
# Windows (PowerShell)
$env:NEWSAPI_KEY = "your_api_key_here"

# macOS/Linux
export NEWSAPI_KEY="your_api_key_here"
```

> **Note:** The system works without a NewsAPI key — it will use mock sentiment scores instead.

### 5. Train the Models

```bash
python train.py
```

This will:
- Fetch 3 years of data for AAPL
- Compute all technical indicators
- Train the LSTM and Transformer models (with early stopping)
- Train the Ensemble meta-learner
- Save checkpoints to `checkpoints/` directory
- Print RMSE and MAE for all models

⏱️ Training takes **5–15 minutes** depending on your hardware (GPU accelerated if available).

### 6. Launch the Dashboard

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501` and:
1. Enter a stock ticker (default: `AAPL`)
2. Click **Run Prediction**
3. View the forecast, confidence intervals, SHAP explanations, and model comparison

---

## 📁 Project Structure

| File | Description |
|------|-------------|
| `data_pipeline.py` | Fetches OHLCV, computes indicators, FinBERT sentiment, VIX |
| `feature_engineering.py` | Scaling, sequencing, train/val/test split |
| `models.py` | LSTM (MC Dropout), Temporal Transformer, Ensemble MLP |
| `train.py` | Training loop with early stopping & checkpointing |
| `inference.py` | MC Dropout uncertainty estimation & multi-step forecasting |
| `explainability.py` | SHAP values computation & Plotly bar chart |
| `app.py` | Streamlit interactive dashboard |
| `requirements.txt` | Pinned Python dependencies |

---

## 🔧 Key Features

### Multi-Signal Input
- **OHLCV** data from Yahoo Finance
- **Technical Indicators**: RSI(14), MACD, Bollinger Bands, EMA(20/50), ATR
- **Sentiment Analysis**: FinBERT (ProsusAI/finbert) on financial news
- **Macro Indicator**: VIX (CBOE Volatility Index)

### Uncertainty Estimation
- **Monte Carlo Dropout**: 100 stochastic forward passes through LSTM
- **95% Confidence Intervals**: mean ± 1.96 × std
- **Confidence Score**: 1 − normalised standard deviation

### Explainability
- **SHAP GradientExplainer** for feature attribution
- Interactive Plotly bar chart showing which features drove the prediction

### Ensemble Architecture
- LSTM and Transformer trained independently
- 2-layer MLP meta-learner combines both predictions
- Early stopping (patience=10) on validation loss

---

## 📊 Dashboard Sections

1. **Price Chart** — Historical close + 7-day dashed forecast line + shaded 95% confidence band
2. **Signal Cards** — Sentiment (green/red/grey), Model Confidence %, Trend Signal (BUY/HOLD/SELL)
3. **SHAP Explanation** — "Why did the model predict this?" with per-feature bar chart
4. **Model Comparison** — Side-by-side table of LSTM, Transformer, and Ensemble predictions

---

## ⚠️ Edge Cases Handled

- **Missing data**: Forward-fill + NaN drop in the pipeline
- **API failures**: Graceful fallback to mock sentiment scores
- **No checkpoints**: Dashboard warns but still runs with untrained weights
- **Empty headlines**: Falls back to neutral sentiment
- **GPU/CPU**: Automatically detects and uses CUDA if available

---

## 🛠️ Customisation

### Change Default Ticker
Edit the `CONFIG` dict in `train.py`:
```python
CONFIG = {
    "ticker": "AAPL",  # Change to any Yahoo Finance ticker
    ...
}
```

### Adjust Hyperparameters
Modify `CONFIG` in `train.py`:
```python
CONFIG = {
    "seq_length": 60,    # Lookback window
    "batch_size": 64,
    "lr": 1e-3,
    "epochs": 100,
    "patience": 10,      # Early stopping patience
}
```

### Use a Different Sentiment Model
Replace the model name in `data_pipeline.py`:
```python
model_name = "ProsusAI/finbert"  # Change to any HuggingFace classifier
```

---

## 📋 Requirements

- Python 3.10+
- PyTorch 2.x
- ~4 GB RAM minimum (8 GB recommended)
- Internet connection for data fetching

---

## ⚖️ Disclaimer

This system is for **educational and research purposes only**. It is NOT financial advice. Stock markets are inherently unpredictable, and no model can guarantee future performance. Always do your own research before making investment decisions.
