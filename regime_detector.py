"""
============================================================
MARKET REGIME DETECTOR
============================================================
Classifies the current market regime (Bull/Bear/Sideways)
using EMA crossovers, ADX, VIX, and recent returns.
============================================================
"""

import numpy as np
import pandas as pd
import ta


# ============================================================
# REGIME DETECTION
# ============================================================

def detect_regime(df: pd.DataFrame) -> dict:
    """
    Classify the current market regime.

    Uses:
      - 50-day EMA vs 200-day EMA (Golden Cross / Death Cross)
      - ADX value (trending vs sideways)
      - VIX level (fear sentiment)
      - 20-day price return

    Parameters
    ----------
    df : DataFrame with at least 'Close', 'High', 'Low' columns.
         Optionally 'VIX' column.

    Returns
    -------
    dict with keys:
        regime      : "Bull", "Bear", or "Sideways"
        confidence  : float (0-100)
        description : plain English one-liner
        details     : dict with individual signal values
    """
    result = {
        "regime": "Sideways",
        "confidence": 50.0,
        "description": "Market conditions are unclear — no strong trend detected.",
        "details": {},
    }

    try:
        close = df["Close"].astype(float)
        n = len(close)

        if n < 50:
            result["description"] = "Not enough data to detect market regime (need 50+ days)."
            return result

        # --- Signal 1: EMA Crossover ---
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema_cross_signal = 0  # -1, 0, +1

        if n >= 200:
            ema200 = close.ewm(span=200, adjust=False).mean()
            if ema50.iloc[-1] > ema200.iloc[-1]:
                ema_cross_signal = 1  # Golden Cross territory
            else:
                ema_cross_signal = -1  # Death Cross territory
            result["details"]["ema_cross"] = "Golden Cross" if ema_cross_signal > 0 else "Death Cross"
        else:
            # Use EMA20 vs EMA50 as fallback
            ema20 = close.ewm(span=20, adjust=False).mean()
            if ema20.iloc[-1] > ema50.iloc[-1]:
                ema_cross_signal = 1
            else:
                ema_cross_signal = -1
            result["details"]["ema_cross"] = "Short EMA > Long EMA" if ema_cross_signal > 0 else "Short EMA < Long EMA"

        # --- Signal 2: ADX (Average Directional Index) ---
        adx_value = 20.0
        try:
            adx_indicator = ta.trend.ADXIndicator(
                high=df["High"].astype(float),
                low=df["Low"].astype(float),
                close=close,
                window=14,
            )
            adx_series = adx_indicator.adx().dropna()
            if len(adx_series) > 0:
                adx_value = float(adx_series.iloc[-1])
        except Exception:
            pass

        is_trending = adx_value > 25
        result["details"]["adx"] = round(adx_value, 1)
        result["details"]["trending"] = is_trending

        # --- Signal 3: VIX Level ---
        vix_level = 18.0  # default moderate
        vix_signal = 0
        if "VIX" in df.columns:
            vix_vals = df["VIX"].dropna()
            if len(vix_vals) > 0:
                vix_level = float(vix_vals.iloc[-1])

        if vix_level > 25:
            vix_signal = -1  # Fearful / bearish
        elif vix_level < 15:
            vix_signal = 1   # Calm / bullish
        else:
            vix_signal = 0

        result["details"]["vix"] = round(vix_level, 1)

        # --- Signal 4: 20-day Return ---
        if n >= 20:
            ret_20d = ((close.iloc[-1] - close.iloc[-20]) / close.iloc[-20]) * 100
        else:
            ret_20d = 0.0

        ret_signal = 0
        if ret_20d > 3:
            ret_signal = 1
        elif ret_20d < -3:
            ret_signal = -1

        result["details"]["return_20d"] = round(ret_20d, 2)

        # --- Combine Signals ---
        total_score = ema_cross_signal + ret_signal + vix_signal
        # ADX modifies confidence, not direction

        if total_score >= 2:
            regime = "Bull"
        elif total_score <= -2:
            regime = "Bear"
        elif total_score == 1:
            regime = "Bull" if is_trending else "Sideways"
        elif total_score == -1:
            regime = "Bear" if is_trending else "Sideways"
        else:
            regime = "Sideways"

        # Confidence: stronger signals = higher confidence
        base_conf = 40 + abs(total_score) * 15
        if is_trending:
            base_conf += 10
        base_conf = min(95, base_conf)

        result["regime"] = regime
        result["confidence"] = round(base_conf, 1)

        # --- Generate Description ---
        if regime == "Bull":
            if vix_level < 15:
                result["description"] = (
                    "Strong upward trend with low market fear — "
                    "historically favourable for growth assets."
                )
            elif is_trending:
                result["description"] = (
                    "The market is trending upward with clear momentum. "
                    "Price is above key moving averages."
                )
            else:
                result["description"] = (
                    "Mild bullish conditions — prices are rising but the trend is not yet strong."
                )
        elif regime == "Bear":
            if vix_level > 25:
                result["description"] = (
                    "Bearish conditions with elevated fear — "
                    "the market is under selling pressure. Caution advised."
                )
            elif is_trending:
                result["description"] = (
                    "The market is trending downward with clear momentum. "
                    "Price is below key moving averages."
                )
            else:
                result["description"] = (
                    "Mild bearish conditions — prices are drifting lower but without strong conviction."
                )
        else:
            if adx_value < 15:
                result["description"] = (
                    "The market is moving sideways with very low momentum — "
                    "no clear direction. Waiting for a breakout."
                )
            else:
                result["description"] = (
                    "Mixed signals — the market is choppy with no dominant trend. "
                    "Both bulls and bears are competing."
                )

    except Exception as e:
        result["description"] = f"Regime detection error: {e}"

    return result


# ============================================================
# COMPUTE RISK SCORE
# ============================================================

def compute_risk_score(
    regime: dict,
    signal: str,
    confidence: float,
    sentiment: float,
    df: pd.DataFrame,
) -> dict:
    """
    Compute a 0-100 risk score for the current prediction.

    Parameters
    ----------
    regime     : output of detect_regime()
    signal     : "BUY", "SELL", or "HOLD"
    confidence : model confidence (0-100)
    sentiment  : latest sentiment score (-1 to +1)
    df         : DataFrame with indicators

    Returns
    -------
    dict with keys:
        score       : int (0-100)
        label       : "Low Risk", "Moderate Risk", or "High Risk"
        color       : hex color
        breakdown   : list of (factor, points) tuples
        description : plain English sentence
    """
    score = 50
    breakdown = []

    # VIX
    vix = regime.get("details", {}).get("vix", 18)
    if vix > 25:
        score += 15
        breakdown.append(("High market fear (VIX)", +15))
    elif vix < 15:
        score -= 5
        breakdown.append(("Low market fear (VIX)", -5))

    # EMA cross
    ema_cross = regime.get("details", {}).get("ema_cross", "")
    if "Death" in ema_cross:
        score += 10
        breakdown.append(("Death Cross pattern", +10))
    elif "Golden" in ema_cross:
        score -= 10
        breakdown.append(("Golden Cross pattern", -10))

    # Regime
    reg = regime.get("regime", "Sideways")
    if reg == "Bear":
        score += 10
        breakdown.append(("Bearish regime", +10))
    elif reg == "Bull":
        score -= 10
        breakdown.append(("Bullish regime", -10))

    # Volatility (ATR-based)
    if "ATR" in df.columns:
        atr_vals = df["ATR"].dropna()
        if len(atr_vals) > 0:
            avg_price = df["Close"].iloc[-1] if df["Close"].iloc[-1] > 0 else 1
            atr_pct = (atr_vals.iloc[-1] / avg_price) * 100
            if atr_pct > 3:
                score += 10
                breakdown.append(("High volatility", +10))

    # Sentiment
    if sentiment < -0.1:
        score += 5
        breakdown.append(("Negative news sentiment", +5))
    elif sentiment > 0.1:
        score -= 5
        breakdown.append(("Positive news sentiment", -5))

    # Signal
    if signal == "SELL":
        score += 10
        breakdown.append(("SELL signal", +10))

    # Confidence
    if confidence > 70:
        score -= 5
        breakdown.append(("High AI confidence", -5))

    # Clamp
    score = max(0, min(100, score))

    # Label and color
    if score <= 30:
        label = "Low Risk"
        color = "#22c55e"
        desc = "Current conditions suggest relatively low risk for this asset."
    elif score <= 60:
        label = "Moderate Risk"
        color = "#eab308"
        desc = "This investment carries moderate risk right now — some caution is advised."
    else:
        label = "High Risk"
        color = "#ef4444"
        desc = "Risk is elevated — market conditions and signals suggest being very careful."

    return {
        "score": score,
        "label": label,
        "color": color,
        "breakdown": breakdown,
        "description": desc,
    }


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    print("Regime detector module loaded.")
    print("Use detect_regime(df) with a DataFrame containing Close, High, Low columns.")
    print("Use compute_risk_score(regime, signal, confidence, sentiment, df) for risk assessment.")
