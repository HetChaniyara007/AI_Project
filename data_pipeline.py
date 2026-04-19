"""
============================================================
STEP 1 — DATA PIPELINE
============================================================
Fetches OHLCV data, computes technical indicators, retrieves
news sentiment via FinBERT, fetches VIX, and merges everything
into a single clean DataFrame.
============================================================
"""

import os
import warnings
import datetime as dt
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
import requests

# Technical-indicator library
import ta

warnings.filterwarnings("ignore")


# ============================================================
# 1.1  FETCH OHLCV DATA
# ============================================================

def fetch_ohlcv(ticker: str, period: str = "3y") -> pd.DataFrame:
    """
    Download daily OHLCV data from Yahoo Finance.

    Parameters
    ----------
    ticker : str   — Yahoo Finance ticker symbol (e.g. "AAPL")
    period : str   — lookback period, default 3 years

    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume
    """
    print(f"[DATA] Fetching OHLCV for {ticker} (period={period}) ...")
    try:
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No data returned for ticker '{ticker}'.")
        # Flatten multi-level columns if present (yfinance >= 0.2.x)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        # Keep only required columns
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)
        print(f"[DATA] Received {len(df)} rows  ({df.index[0].date()} -> {df.index[-1].date()})")
        return df
    except Exception as e:
        raise RuntimeError(f"[DATA] Failed to fetch OHLCV for '{ticker}': {e}")


# ============================================================
# 1.2  COMPUTE TECHNICAL INDICATORS
# ============================================================

def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add RSI(14), MACD, Bollinger Bands, EMA-20, EMA-50, ATR
    to an OHLCV DataFrame.
    """
    print("[DATA] Computing technical indicators ...")
    out = df.copy()

    # --- RSI (14) ---
    out["RSI_14"] = ta.momentum.RSIIndicator(
        close=out["Close"], window=14
    ).rsi()

    # --- MACD ---
    macd = ta.trend.MACD(close=out["Close"])
    out["MACD"]        = macd.macd()
    out["MACD_Signal"] = macd.macd_signal()
    out["MACD_Hist"]   = macd.macd_diff()

    # --- Bollinger Bands (20, 2) ---
    bb = ta.volatility.BollingerBands(close=out["Close"], window=20, window_dev=2)
    out["BB_Upper"]  = bb.bollinger_hband()
    out["BB_Middle"] = bb.bollinger_mavg()
    out["BB_Lower"]  = bb.bollinger_lband()

    # --- EMA 20 & 50 ---
    out["EMA_20"] = ta.trend.EMAIndicator(close=out["Close"], window=20).ema_indicator()
    out["EMA_50"] = ta.trend.EMAIndicator(close=out["Close"], window=50).ema_indicator()

    # --- ATR (14) ---
    out["ATR"] = ta.volatility.AverageTrueRange(
        high=out["High"], low=out["Low"], close=out["Close"], window=14
    ).average_true_range()

    print(f"[DATA] Added {len(out.columns) - len(df.columns)} indicator columns.")
    return out


# ============================================================
# 1.3  SENTIMENT ANALYSIS  (FinBERT + NewsAPI)
# ============================================================

def _finbert_sentiment(headlines: list[str]) -> list[float]:
    """
    Run ProsusAI/finbert on a list of headlines.
    Returns a sentiment score per headline: +1 (positive), 0 (neutral), -1 (negative).
    """
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch

        model_name = "ProsusAI/finbert"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()

        label_map = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}
        id2label = model.config.id2label  # {0: 'positive', 1: 'negative', 2: 'neutral'}

        scores = []
        # Process in batches of 16
        for i in range(0, len(headlines), 16):
            batch = headlines[i : i + 16]
            tokens = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True, max_length=128)
            with torch.no_grad():
                logits = model(**tokens).logits
            preds = torch.argmax(logits, dim=1).tolist()
            for p in preds:
                label = id2label[p]
                scores.append(label_map.get(label, 0.0))
        return scores
    except Exception as e:
        print(f"[SENTIMENT] FinBERT failed: {e}. Returning neutral scores.")
        return [0.0] * len(headlines)


def fetch_news_sentiment(
    ticker: str,
    api_key: Optional[str] = None,
    days_back: int = 30,
) -> pd.DataFrame:
    """
    Fetch recent headlines via NewsAPI → FinBERT sentiment.
    Falls back to mock sentiment if API key is unavailable.

    Returns
    -------
    pd.DataFrame indexed by date with column 'Sentiment'.
    """
    api_key = api_key or os.getenv("NEWSAPI_KEY")

    if api_key:
        print("[SENTIMENT] Fetching headlines from NewsAPI ...")
        try:
            to_date = dt.date.today()
            from_date = to_date - dt.timedelta(days=days_back)
            # Strip exchange suffix for better search  (AAPL.NS → AAPL)
            query = ticker.split(".")[0]

            url = (
                f"https://newsapi.org/v2/everything?"
                f"q={query}&from={from_date}&to={to_date}"
                f"&language=en&sortBy=publishedAt&pageSize=100"
                f"&apiKey={api_key}"
            )
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            articles = resp.json().get("articles", [])

            if not articles:
                print("[SENTIMENT] No articles found — using mock scores.")
                return _mock_sentiment(days_back)

            # Build date → headlines mapping
            date_headlines: dict[dt.date, list[str]] = {}
            for a in articles:
                try:
                    pub = dt.datetime.fromisoformat(a["publishedAt"][:10]).date()
                    title = a.get("title") or ""
                    if title:
                        date_headlines.setdefault(pub, []).append(title)
                except Exception:
                    continue

            # Run FinBERT on all headlines
            all_headlines = []
            headline_dates = []
            for d, titles in sorted(date_headlines.items()):
                for t in titles:
                    all_headlines.append(t)
                    headline_dates.append(d)

            if not all_headlines:
                return _mock_sentiment(days_back)

            print(f"[SENTIMENT] Analysing {len(all_headlines)} headlines with FinBERT ...")
            raw_scores = _finbert_sentiment(all_headlines)

            # Average scores per day
            tmp = pd.DataFrame({"date": headline_dates, "score": raw_scores})
            daily = tmp.groupby("date")["score"].mean()
            sent_df = pd.DataFrame({"Sentiment": daily})
            sent_df.index = pd.to_datetime(sent_df.index)
            sent_df.sort_index(inplace=True)
            print(f"[SENTIMENT] Got sentiment for {len(sent_df)} days.")
            return sent_df

        except Exception as e:
            print(f"[SENTIMENT] NewsAPI request failed: {e}. Using mock scores.")
            return _mock_sentiment(days_back)
    else:
        print("[SENTIMENT] No NewsAPI key provided — generating mock sentiment scores.")
        return _mock_sentiment(days_back)


def _mock_sentiment(days_back: int = 30) -> pd.DataFrame:
    """Generate realistic-looking mock daily sentiment scores."""
    np.random.seed(42)
    dates = pd.date_range(end=dt.date.today(), periods=days_back, freq="B")
    scores = np.random.uniform(-0.3, 0.3, size=len(dates))
    # Add slight momentum
    for i in range(1, len(scores)):
        scores[i] = 0.7 * scores[i] + 0.3 * scores[i - 1]
    return pd.DataFrame({"Sentiment": scores}, index=dates)


# ============================================================
# 1.4  FETCH VIX (MACRO FEAR INDICATOR)
# ============================================================

def fetch_vix(period: str = "3y") -> pd.DataFrame:
    """
    Download CBOE Volatility Index (^VIX) closing prices.
    """
    print("[DATA] Fetching VIX data ...")
    try:
        vix = yf.download("^VIX", period=period, progress=False, auto_adjust=True)
        if isinstance(vix.columns, pd.MultiIndex):
            vix.columns = vix.columns.get_level_values(0)
        vix = vix[["Close"]].rename(columns={"Close": "VIX"})
        vix.index = pd.to_datetime(vix.index)
        vix.sort_index(inplace=True)
        print(f"[DATA] VIX: {len(vix)} rows.")
        return vix
    except Exception as e:
        print(f"[DATA] VIX fetch failed: {e}. Returning empty DataFrame.")
        return pd.DataFrame(columns=["VIX"])


# ============================================================
# 1.5  BUILD & MERGE FULL DATASET
# ============================================================

def build_dataset(
    ticker: str = "AAPL",
    period: str = "3y",
    newsapi_key: Optional[str] = None,
    save_csv: bool = True,
    csv_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    End-to-end pipeline: fetch OHLCV → indicators → sentiment → VIX → merge.
    """
    # 1. OHLCV
    df = fetch_ohlcv(ticker, period=period)

    # 2. Technical indicators
    df = compute_technical_indicators(df)

    # 3. Sentiment
    sent_df = fetch_news_sentiment(ticker, api_key=newsapi_key)

    # 4. VIX
    vix_df = fetch_vix(period=period)

    # 5. Merge on date index
    print("[DATA] Merging all signals ...")
    df = df.join(sent_df, how="left")
    df = df.join(vix_df, how="left")

    # 6. Forward-fill missing values
    df.ffill(inplace=True)
    # Fill remaining NaNs for Sentiment with 0 (Neutral)
    if "Sentiment" in df.columns:
        df["Sentiment"] = df["Sentiment"].fillna(0.0)
    # Backward fill any remaining indicators that might be NaN at the start
    df.bfill(inplace=True)
    # Drop any rows that still have NaNs
    df.dropna(inplace=True)

    print(f"[DATA] Final dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"[DATA] Columns: {list(df.columns)}")

    # 7. Save to CSV
    if save_csv:
        if csv_path is None:
            safe_ticker = ticker.replace(".", "_").replace("^", "")
            csv_path = f"{safe_ticker}_dataset.csv"
        df.to_csv(csv_path)
        print(f"[DATA] Saved to {csv_path}")

    return df


# ============================================================
# MAIN — standalone test
# ============================================================

if __name__ == "__main__":
    dataset = build_dataset(ticker="AAPL", period="3y")
    print("\n--- Sample (last 5 rows) ---")
    print(dataset.tail())
