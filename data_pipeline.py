"""
============================================================
STEP 1 — DATA PIPELINE
============================================================
Fetches OHLCV data, computes technical indicators, retrieves
news sentiment via FinBERT, fetches VIX, and merges everything
into a single clean DataFrame.
Supports all asset classes: Stocks, ETFs, Crypto, Commodities,
Forex, and Indices.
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

def fetch_ohlcv(ticker: str, period: str = "3y", asset_class: str = "Stock") -> pd.DataFrame:
    """
    Download daily OHLCV data from Yahoo Finance.

    Parameters
    ----------
    ticker      : str   — Yahoo Finance ticker symbol (e.g. "AAPL")
    period      : str   — lookback period, default 3 years
    asset_class : str   — asset class for interval adjustment

    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume
    """
    print(f"[DATA] Fetching OHLCV for {ticker} (period={period}) ...")
    try:
        # Crypto can use daily interval for 3y period
        interval = "1d"

        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No data returned for ticker '{ticker}'.")
        # Flatten multi-level columns if present (yfinance >= 0.2.x)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Keep only required columns — handle missing columns gracefully
        required = ["Open", "High", "Low", "Close", "Volume"]
        available = [c for c in required if c in df.columns]
        df = df[available].copy()

        # Some assets (forex, indices) may have 0 volume — fill with 1
        if "Volume" in df.columns:
            df["Volume"] = df["Volume"].replace(0, 1)
        else:
            df["Volume"] = 1

        # Ensure all OHLC columns exist
        for col in ["Open", "High", "Low", "Close"]:
            if col not in df.columns:
                if "Close" in df.columns:
                    df[col] = df["Close"]
                else:
                    raise ValueError(f"Missing critical column '{col}' for {ticker}.")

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
    asset_class: str = "Stock",
) -> pd.DataFrame:
    """
    Fetch recent headlines via NewsAPI → FinBERT sentiment.
    Falls back to mock sentiment if API key is unavailable.

    For Forex/Indices: skips sentiment, returns neutral.

    Returns
    -------
    pd.DataFrame indexed by date with column 'Sentiment'.
    """
    # Skip sentiment for certain asset classes
    if asset_class in ("Forex", "Index"):
        print(f"[SENTIMENT] Skipping sentiment for {asset_class} — using neutral scores.")
        return _mock_sentiment(days_back)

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
# 1.5  COMPUTE MONEY FLOW INDEX (MFI)
# ============================================================

def compute_money_flow(df: pd.DataFrame) -> pd.Series:
    """
    Calculate the Money Flow Index (MFI) — a volume-weighted RSI.

    MFI above 80 = overbought (institutional selling possible)
    MFI below 20 = oversold (institutional accumulation possible)

    Parameters
    ----------
    df : DataFrame with High, Low, Close, Volume columns

    Returns
    -------
    pd.Series with MFI values
    """
    try:
        mfi = ta.volume.MFIIndicator(
            high=df["High"].astype(float),
            low=df["Low"].astype(float),
            close=df["Close"].astype(float),
            volume=df["Volume"].astype(float),
            window=14,
        )
        return mfi.money_flow_index()
    except Exception as e:
        print(f"[DATA] MFI computation failed: {e}. Returning neutral values.")
        return pd.Series(50.0, index=df.index, name="MFI")


# ============================================================
# 1.6  BUILD & MERGE FULL DATASET
# ============================================================

def build_dataset(
    ticker: str = "AAPL",
    period: str = "3y",
    newsapi_key: Optional[str] = None,
    save_csv: bool = True,
    csv_path: Optional[str] = None,
    asset_class: str = "Stock",
) -> pd.DataFrame:
    """
    End-to-end pipeline: fetch OHLCV → indicators → sentiment → VIX → MFI → merge.
    Adjusts behavior based on asset class.
    """
    # 1. OHLCV
    df = fetch_ohlcv(ticker, period=period, asset_class=asset_class)

    # 2. Technical indicators
    df = compute_technical_indicators(df)

    # 3. Sentiment (skip for forex/indices)
    sent_df = fetch_news_sentiment(
        ticker, api_key=newsapi_key, asset_class=asset_class,
    )

    # 4. VIX
    vix_df = fetch_vix(period=period)

    # 5. Money Flow Index
    df["MFI"] = compute_money_flow(df)

    # 6. Merge on date index
    print("[DATA] Merging all signals ...")
    df = df.join(sent_df, how="left")
    df = df.join(vix_df, how="left")

    # 7. Forward-fill missing values
    df.ffill(inplace=True)
    # Fill remaining NaNs for Sentiment with 0 (Neutral)
    if "Sentiment" in df.columns:
        df["Sentiment"] = df["Sentiment"].fillna(0.0)
    if "MFI" in df.columns:
        df["MFI"] = df["MFI"].fillna(50.0)
    # Backward fill any remaining indicators that might be NaN at the start
    df.bfill(inplace=True)
    # Drop any rows that still have NaNs
    df.dropna(inplace=True)

    print(f"[DATA] Final dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"[DATA] Columns: {list(df.columns)}")

    # 8. Save to CSV
    if save_csv:
        if csv_path is None:
            safe_ticker = ticker.replace(".", "_").replace("^", "").replace("=", "")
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
