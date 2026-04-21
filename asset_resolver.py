"""
============================================================
ASSET RESOLVER — Universal Asset Support
============================================================
Resolves any yfinance ticker into a structured metadata dict.
Detects asset class, computes Asset DNA radar characteristics.
============================================================
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional


# ============================================================
# KNOWN ASSET LISTS
# ============================================================

KNOWN_CRYPTO = {
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD",
    "ADA-USD", "DOGE-USD", "DOT-USD", "AVAX-USD", "MATIC-USD",
    "LTC-USD", "LINK-USD", "UNI-USD", "SHIB-USD", "ATOM-USD",
}

KNOWN_COMMODITIES = {
    "GC=F", "CL=F", "SI=F", "NG=F", "ZC=F", "ZW=F", "HG=F",
    "PL=F", "PA=F", "KC=F", "SB=F", "CT=F", "CC=F",
}

ASSET_CLASS_COLORS = {
    "Stock": "#3b82f6",
    "ETF": "#22c55e",
    "Crypto": "#f59e0b",
    "Commodity": "#eab308",
    "Forex": "#a855f7",
    "Index": "#6b7280",
}

CURRENCY_SYMBOLS = {
    "USD": "$", "INR": "₹", "EUR": "€", "GBP": "£",
    "JPY": "¥", "CAD": "C$", "AUD": "A$", "CHF": "CHF",
    "CNY": "¥", "HKD": "HK$", "SGD": "S$", "KRW": "₩",
}


# ============================================================
# ASSET CLASS DETECTION
# ============================================================

def _detect_asset_class(ticker: str, info: dict) -> str:
    """Detect the asset class from ticker string and yfinance info."""
    ticker_upper = ticker.upper()

    # Crypto detection
    if ticker_upper in KNOWN_CRYPTO:
        return "Crypto"
    if ticker_upper.endswith("-USD") or ticker_upper.endswith("-INR"):
        return "Crypto"

    # Commodity detection
    if ticker_upper in KNOWN_COMMODITIES:
        return "Commodity"

    # Index detection
    if ticker_upper.startswith("^"):
        return "Index"

    # Forex detection
    if ticker_upper.endswith("=X"):
        return "Forex"

    # yfinance quoteType
    quote_type = info.get("quoteType", "").upper()
    if quote_type == "ETF":
        return "ETF"
    if quote_type == "INDEX":
        return "Index"
    if quote_type == "CURRENCY":
        return "Forex"
    if quote_type == "CRYPTOCURRENCY":
        return "Crypto"
    if quote_type == "FUTURE":
        return "Commodity"

    return "Stock"


def _generate_description(asset_class: str, full_name: str, sector: str, exchange: str) -> str:
    """Generate a 1-2 sentence plain English description."""
    if asset_class == "Stock":
        sec = f" in the {sector} sector" if sector else ""
        return f"{full_name} is a publicly traded company{sec}. It trades on {exchange}."
    elif asset_class == "ETF":
        return f"{full_name} is an Exchange-Traded Fund that allows you to invest in a basket of assets through a single ticker."
    elif asset_class == "Crypto":
        return f"{full_name} is a cryptocurrency — a digital asset that operates on blockchain technology."
    elif asset_class == "Commodity":
        return f"{full_name} is a commodity — a raw material or primary product traded on futures exchanges."
    elif asset_class == "Forex":
        return f"{full_name} is a foreign exchange currency pair representing the exchange rate between two currencies."
    elif asset_class == "Index":
        return f"{full_name} is a market index that tracks the performance of a group of stocks or assets."
    return f"{full_name} is a tradeable financial asset."


# ============================================================
# MAIN RESOLVER
# ============================================================

def resolve_asset(ticker: str) -> dict:
    """
    Resolve any ticker into a structured metadata dictionary.

    Parameters
    ----------
    ticker : str — any yfinance-compatible ticker symbol

    Returns
    -------
    dict with keys: asset_class, full_name, currency, exchange,
                    country, sector, description, data_available, color
    """
    result = {
        "ticker": ticker.upper(),
        "asset_class": "Unknown",
        "full_name": ticker.upper(),
        "currency": "USD",
        "currency_symbol": "$",
        "exchange": "Unknown",
        "country": "Unknown",
        "sector": None,
        "description": "",
        "data_available": False,
        "color": "#6b7280",
        "error": None,
    }

    try:
        yf_ticker = yf.Ticker(ticker)
        info = yf_ticker.info or {}

        # Detect asset class
        asset_class = _detect_asset_class(ticker, info)
        result["asset_class"] = asset_class
        result["color"] = ASSET_CLASS_COLORS.get(asset_class, "#6b7280")

        # Full name
        result["full_name"] = (
            info.get("longName")
            or info.get("shortName")
            or info.get("name")
            or ticker.upper()
        )

        # Currency
        currency = info.get("currency", "USD")
        if currency:
            result["currency"] = currency.upper()
            result["currency_symbol"] = CURRENCY_SYMBOLS.get(currency.upper(), currency.upper())

        # Exchange
        result["exchange"] = info.get("exchange", info.get("exchangeName", "Unknown"))

        # Country
        result["country"] = info.get("country", "Unknown")

        # Sector (stocks only)
        if asset_class == "Stock":
            result["sector"] = info.get("sector", None)

        # Description
        result["description"] = _generate_description(
            asset_class, result["full_name"],
            result["sector"], result["exchange"],
        )

        # Check data availability
        try:
            hist = yf_ticker.history(period="6mo")
            result["data_available"] = len(hist) >= 60
        except Exception:
            result["data_available"] = False

    except Exception as e:
        result["error"] = str(e)
        result["description"] = f"Could not resolve ticker '{ticker}'. Please check the symbol."

    return result


# ============================================================
# ASSET DNA — RADAR CHART DATA
# ============================================================

def compute_asset_dna(ticker: str, df: pd.DataFrame) -> dict:
    """
    Compute 6 characteristics of the asset on a 0-100 scale
    for a radar/spider chart.

    Parameters
    ----------
    ticker : str
    df     : DataFrame with OHLCV + indicators

    Returns
    -------
    dict with keys: Volatility, Momentum, Trend Strength,
                    Market Fear Link, News Sensitivity, Liquidity
    """
    dna = {
        "Volatility": 50,
        "Momentum": 50,
        "Trend Strength": 50,
        "Market Fear Link": 50,
        "News Sensitivity": 50,
        "Liquidity": 50,
    }

    try:
        close = df["Close"].values.astype(float)
        n = len(close)

        # --- Volatility (ATR-based, normalized) ---
        if "ATR" in df.columns and n > 30:
            atr_vals = df["ATR"].dropna().values[-30:]
            avg_atr = np.mean(atr_vals)
            avg_price = np.mean(close[-30:])
            if avg_price > 0:
                atr_pct = (avg_atr / avg_price) * 100
                # Map: 0% -> 0, 5% -> 100
                dna["Volatility"] = float(np.clip(atr_pct * 20, 0, 100))

        # --- Momentum (RSI-based) ---
        if "RSI_14" in df.columns:
            rsi = df["RSI_14"].dropna().values
            if len(rsi) > 0:
                dna["Momentum"] = float(np.clip(rsi[-1], 0, 100))

        # --- Trend Strength (EMA spread) ---
        if "EMA_20" in df.columns and "EMA_50" in df.columns and n > 50:
            ema20 = df["EMA_20"].iloc[-1]
            ema50 = df["EMA_50"].iloc[-1]
            if ema50 > 0:
                spread_pct = abs((ema20 - ema50) / ema50) * 100
                # Map: 0% -> 0, 10% -> 100
                dna["Trend Strength"] = float(np.clip(spread_pct * 10, 0, 100))

        # --- Market Fear Link (correlation with VIX) ---
        if "VIX" in df.columns and n > 30:
            close_ret = pd.Series(close).pct_change().dropna().values[-30:]
            vix_vals = df["VIX"].pct_change().dropna().values[-30:]
            min_len = min(len(close_ret), len(vix_vals))
            if min_len > 5:
                corr = np.corrcoef(close_ret[:min_len], vix_vals[:min_len])[0, 1]
                if not np.isnan(corr):
                    # Invert: high negative correlation = high fear link
                    dna["Market Fear Link"] = float(np.clip((1 - corr) * 50, 0, 100))

        # --- News Sensitivity ---
        if "Sentiment" in df.columns and n > 30:
            sent = df["Sentiment"].values[-30:]
            returns = pd.Series(close[-30:]).pct_change().dropna().values
            sent_abs = np.abs(sent[1:len(returns)+1]) if len(sent) > 1 else np.array([0])
            high_sent_mask = sent_abs > np.median(sent_abs) if len(sent_abs) > 0 else np.array([False])
            low_sent_mask = ~high_sent_mask

            if np.sum(high_sent_mask) > 2 and np.sum(low_sent_mask) > 2:
                high_std = np.std(returns[high_sent_mask[:len(returns)]])
                low_std = np.std(returns[low_sent_mask[:len(returns)]])
                if low_std > 0:
                    ratio = high_std / low_std
                    dna["News Sensitivity"] = float(np.clip(ratio * 50, 0, 100))

        # --- Liquidity (volume-based) ---
        if "Volume" in df.columns and n > 30:
            avg_vol = np.mean(df["Volume"].values[-30:])
            # Normalize: <1M = low (20), 1-10M = moderate (50), >50M = high (90)
            if avg_vol > 50e6:
                dna["Liquidity"] = 90
            elif avg_vol > 10e6:
                dna["Liquidity"] = 70
            elif avg_vol > 1e6:
                dna["Liquidity"] = 50
            elif avg_vol > 100e3:
                dna["Liquidity"] = 30
            else:
                dna["Liquidity"] = 15

    except Exception:
        pass  # Return defaults

    return dna


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    test_tickers = ["AAPL", "RELIANCE.NS", "BTC-USD", "GC=F", "USDINR=X", "^NSEI", "SPY"]
    for t in test_tickers:
        result = resolve_asset(t)
        print(f"{t:15s} → {result['asset_class']:10s} | {result['full_name'][:30]:30s} | {result['currency']} | {result['exchange']}")
    print("\nDone.")
