"""
============================================================
TRANSLATION LAYER — Plain English for Technical Terms
============================================================
Maps every technical indicator and model term to a
beginner-friendly label and explanation. Provides helper
functions used by the MarketOracle dashboard.
============================================================
"""


# ============================================================
# TRANSLATIONS DICTIONARY
# ============================================================

TRANSLATIONS = {
    # --- Technical Indicators ---
    "RSI_14": {
        "label": "Momentum Meter",
        "technical": "RSI (14)",
        "description": "Is the stock overbought or oversold?",
        "interpret": lambda v: (
            "heavily overbought — may drop soon" if v and v > 80
            else "slightly overbought" if v and v > 70
            else "heavily oversold — may rise soon" if v and v < 20
            else "slightly oversold" if v and v < 30
            else "neutral momentum"
        ),
    },
    "MACD": {
        "label": "Trend Direction",
        "technical": "MACD",
        "description": "Is momentum increasing or decreasing?",
        "interpret": lambda v: (
            "momentum is increasing" if v and v > 0
            else "momentum is decreasing" if v and v < 0
            else "momentum is flat"
        ),
    },
    "MACD_Signal": {
        "label": "Trend Confirmation",
        "technical": "MACD Signal Line",
        "description": "Confirms the direction of the trend signal.",
        "interpret": lambda v: (
            "confirming upward trend" if v and v > 0
            else "confirming downward trend" if v and v < 0
            else "no clear confirmation"
        ),
    },
    "MACD_Hist": {
        "label": "Trend Strength",
        "technical": "MACD Histogram",
        "description": "How strong is the current trend?",
        "interpret": lambda v: (
            "strong upward momentum" if v and v > 0.5
            else "mild upward momentum" if v and v > 0
            else "strong downward momentum" if v and v < -0.5
            else "mild downward momentum" if v and v < 0
            else "no clear momentum"
        ),
    },
    "BB_Upper": {
        "label": "Upper Price Boundary",
        "technical": "Bollinger Band (Upper)",
        "description": "The upper limit of expected price swings.",
        "interpret": lambda v: f"upper boundary at {v:.2f}" if v else "—",
    },
    "BB_Middle": {
        "label": "Average Price Level",
        "technical": "Bollinger Band (Middle)",
        "description": "The average price over 20 days.",
        "interpret": lambda v: f"20-day average at {v:.2f}" if v else "—",
    },
    "BB_Lower": {
        "label": "Lower Price Boundary",
        "technical": "Bollinger Band (Lower)",
        "description": "The lower limit of expected price swings.",
        "interpret": lambda v: f"lower boundary at {v:.2f}" if v else "—",
    },
    "EMA_20": {
        "label": "Short-Term Price Average",
        "technical": "EMA 20",
        "description": "Recent 20-day price trend direction.",
        "interpret": lambda v: f"short-term average at {v:.2f}" if v else "—",
    },
    "EMA_50": {
        "label": "Long-Term Price Average",
        "technical": "EMA 50",
        "description": "Broader 50-day price trend direction.",
        "interpret": lambda v: f"long-term average at {v:.2f}" if v else "—",
    },
    "ATR": {
        "label": "Daily Price Swing Size",
        "technical": "ATR (14)",
        "description": "How volatile is this stock day-to-day?",
        "interpret": lambda v: (
            "very high volatility" if v and v > 5
            else "moderate volatility" if v and v > 2
            else "low volatility"
        ) if v else "—",
    },
    "VIX": {
        "label": "Market Fear Level",
        "technical": "VIX Index",
        "description": "Higher = more uncertainty in the overall market.",
        "interpret": lambda v: (
            "extreme fear — very high uncertainty" if v and v > 30
            else "elevated fear — above normal" if v and v > 20
            else "calm market — low fear" if v and v > 10
            else "very calm market"
        ) if v else "—",
    },
    "Sentiment": {
        "label": "News Mood",
        "technical": "FinBERT Sentiment",
        "description": "What is the overall mood of recent news about this stock?",
        "interpret": lambda v: (
            "very positive news" if v and v > 0.15
            else "slightly positive news" if v and v > 0.05
            else "very negative news" if v and v < -0.15
            else "slightly negative news" if v and v < -0.05
            else "neutral news"
        ) if v is not None else "—",
    },
    "MFI": {
        "label": "Smart Money Activity",
        "technical": "Money Flow Index",
        "description": "Are institutional investors buying or selling?",
        "interpret": lambda v: (
            "institutions may be selling (overbought)" if v and v > 80
            else "institutions may be accumulating (oversold)" if v and v < 20
            else "balanced flow"
        ) if v else "—",
    },

    # --- Price columns ---
    "Open": {
        "label": "Opening Price",
        "technical": "Open",
        "description": "The price when the market opened today.",
        "interpret": lambda v: f"opened at {v:.2f}" if v else "—",
    },
    "High": {
        "label": "Highest Price Today",
        "technical": "High",
        "description": "The highest price the stock reached today.",
        "interpret": lambda v: f"high of {v:.2f}" if v else "—",
    },
    "Low": {
        "label": "Lowest Price Today",
        "technical": "Low",
        "description": "The lowest price the stock reached today.",
        "interpret": lambda v: f"low of {v:.2f}" if v else "—",
    },
    "Close": {
        "label": "Closing Price",
        "technical": "Close",
        "description": "The price when the market closed (most important price).",
        "interpret": lambda v: f"closed at {v:.2f}" if v else "—",
    },
    "Volume": {
        "label": "Trading Activity",
        "technical": "Volume",
        "description": "How many shares were traded — higher means more interest.",
        "interpret": lambda v: (
            f"very high activity ({v/1e6:.1f}M shares)" if v and v > 50e6
            else f"moderate activity ({v/1e6:.1f}M shares)" if v and v > 10e6
            else f"low activity ({v/1e6:.1f}M shares)" if v
            else "—"
        ),
    },

    # --- Model terms ---
    "MC_Dropout": {
        "label": "AI Certainty Level",
        "technical": "MC Dropout",
        "description": "How sure the AI is about its prediction (runs 100 simulations).",
    },
    "SHAP": {
        "label": "Prediction Reasons",
        "technical": "SHAP Values",
        "description": "Which factors most influenced this prediction.",
    },
    "Confidence_Interval": {
        "label": "Expected Price Range",
        "technical": "95% Confidence Interval",
        "description": "The price range we expect with 95% certainty.",
    },

    # --- Regime terms ---
    "Bull": {
        "label": "Rising Market Phase",
        "technical": "Bull Regime",
        "description": "The market is trending upward.",
    },
    "Bear": {
        "label": "Falling Market Phase",
        "technical": "Bear Regime",
        "description": "The market is trending downward.",
    },
    "Sideways": {
        "label": "Flat Market Phase",
        "technical": "Sideways Regime",
        "description": "The market has no clear direction.",
    },
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def explain(term: str, value=None) -> str:
    """
    Return a formatted HTML string explaining a technical term.
    """
    entry = TRANSLATIONS.get(term)
    if entry is None:
        return f"<span>{term}</span>"

    label = entry["label"]
    technical = entry.get("technical", term)

    interp_str = ""
    if value is not None and "interpret" in entry:
        try:
            interp_str = entry["interpret"](value)
        except Exception:
            interp_str = ""

    html = f'<span style="font-weight:600; color:#f1f5f9;">{label}</span>'
    if interp_str:
        html += f'<br><span style="font-size:13px; color:#94a3b8;">{technical} · {interp_str}</span>'
    else:
        html += f'<br><span style="font-size:12px; color:#64748b;">{technical}</span>'

    return html


def translate_shap_feature(feature_name: str) -> str:
    """Convert a technical feature name to its plain English label."""
    entry = TRANSLATIONS.get(feature_name)
    if entry:
        return entry["label"]
    return feature_name


def get_top_reasons(shap_dict: dict, signal: str, top_n: int = 3) -> list[str]:
    """Convert top SHAP features into plain English reason strings."""
    sorted_items = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)

    reasons = []
    for fname, val in sorted_items[:top_n]:
        entry = TRANSLATIONS.get(fname)
        if entry:
            label = entry["label"]
            if val > 0:
                reasons.append(f"{label} is pushing the price up")
            else:
                reasons.append(f"{label} is pulling the price down")
        else:
            direction = "up" if val > 0 else "down"
            reasons.append(f"{fname} is pushing the price {direction}")

    return reasons


def generate_plain_summary(
    ticker: str,
    signal: str,
    confidence_pct: float,
    pct_change: float,
    current_price: float,
    predicted_price: float,
    top_reasons: list[str],
    currency_symbol: str = "₹",
) -> str:
    """
    Generate a 3-4 sentence plain English paragraph summarising the prediction.
    No external LLM call — pure f-string logic.
    """
    if signal == "BUY":
        direction = "rise"
        emoji = "📈"
    elif signal == "SELL":
        direction = "fall"
        emoji = "📉"
    else:
        direction = "stay roughly the same"
        emoji = "➡️"

    if top_reasons:
        if len(top_reasons) == 1:
            reasons_str = top_reasons[0]
        elif len(top_reasons) == 2:
            reasons_str = f"{top_reasons[0]} and {top_reasons[1]}"
        else:
            reasons_str = ", ".join(top_reasons[:-1]) + f", and {top_reasons[-1]}"
    else:
        reasons_str = "overall market patterns"

    summary = (
        f"{emoji} MarketOracle analysed <strong>{ticker}</strong> using price history, "
        f"recent news, and multiple market indicators. "
        f"It predicts the price is likely to <strong>{direction}</strong> by approximately "
        f"<strong>{abs(pct_change):.1f}%</strong> over the next 7 days, "
        f"from <strong>{currency_symbol}{current_price:,.2f}</strong> to around "
        f"<strong>{currency_symbol}{predicted_price:,.2f}</strong>. "
        f"The model is <strong>{confidence_pct:.0f}% confident</strong> in this direction. "
        f"The biggest factors: {reasons_str}."
    )

    return summary


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    print("=== explain() demo ===")
    print(explain("RSI_14", 72))
    print(explain("MFI", 85))
    print()
    print("=== translate_shap_feature() demo ===")
    print(translate_shap_feature("RSI_14"))
    print(translate_shap_feature("MFI"))
