"""
============================================================
PORTFOLIO SIMULATOR
============================================================
What-if portfolio analysis tool. Users add up to 5 assets,
set allocations, and see projected returns based on AI
forecasts.
============================================================
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Optional

import yfinance as yf


# ============================================================
# FETCH CURRENT PRICE
# ============================================================

def fetch_current_price(ticker: str) -> Optional[float]:
    """Fetch the latest closing price for a ticker."""
    try:
        df = yf.download(ticker, period="5d", progress=False, auto_adjust=True)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return float(df["Close"].iloc[-1])
    except Exception:
        return None


def fetch_volatility(ticker: str) -> Optional[float]:
    """Fetch 30-day annualised volatility for a ticker."""
    try:
        df = yf.download(ticker, period="3mo", progress=False, auto_adjust=True)
        if df.empty or len(df) < 20:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        returns = df["Close"].pct_change().dropna()
        return float(returns.std() * np.sqrt(252) * 100)  # annualised vol %
    except Exception:
        return None


# ============================================================
# RISK ASSESSMENT
# ============================================================

def assess_portfolio_risk(volatilities: list[float], allocations: list[float]) -> dict:
    """
    Assess overall portfolio risk.

    Parameters
    ----------
    volatilities : list of annualised volatilities (%) for each asset
    allocations  : list of allocation fractions (0-1) for each asset

    Returns
    -------
    dict with keys: level, label, color, description
    """
    if not volatilities or not allocations:
        return {
            "level": 50,
            "label": "Unknown",
            "color": "#64748b",
            "description": "Not enough data to assess risk.",
        }

    # Weighted average volatility (simplified — ignores correlation)
    weighted_vol = sum(v * a for v, a in zip(volatilities, allocations))

    if weighted_vol < 15:
        return {
            "level": 25,
            "label": "Low Risk",
            "color": "#22c55e",
            "description": "This portfolio has low expected volatility — suitable for conservative investors.",
        }
    elif weighted_vol < 30:
        return {
            "level": 50,
            "label": "Moderate Risk",
            "color": "#eab308",
            "description": "This portfolio has moderate volatility — a balanced risk-return profile.",
        }
    elif weighted_vol < 50:
        return {
            "level": 75,
            "label": "High Risk",
            "color": "#f97316",
            "description": "This portfolio has high expected volatility — be prepared for big swings.",
        }
    else:
        return {
            "level": 90,
            "label": "Very High Risk",
            "color": "#ef4444",
            "description": "This portfolio is very volatile — significant gains OR losses are possible.",
        }


# ============================================================
# SIMULATE PORTFOLIO
# ============================================================

def simulate_portfolio(
    tickers: list[str],
    allocations: list[float],
    investment: float,
    predicted_changes: dict[str, Optional[float]],
) -> dict:
    """
    Run a portfolio simulation.

    Parameters
    ----------
    tickers            : list of ticker symbols
    allocations        : list of allocation fractions (0-1), must sum to 1
    investment         : total investment amount
    predicted_changes  : dict mapping ticker -> predicted 7-day % change (or None)

    Returns
    -------
    dict with keys:
        assets          : list of per-asset results
        total_current   : float
        total_projected : float
        total_return_pct: float
        risk            : dict from assess_portfolio_risk()
    """
    assets = []
    volatilities = []

    for i, ticker in enumerate(tickers):
        alloc = allocations[i]
        amount = investment * alloc
        current_price = fetch_current_price(ticker)
        vol = fetch_volatility(ticker)

        if vol is not None:
            volatilities.append(vol)
        else:
            volatilities.append(25.0)  # default moderate

        pct_change = predicted_changes.get(ticker)

        if current_price is not None and pct_change is not None:
            projected_value = amount * (1 + pct_change / 100)
            asset_return = pct_change
            status = "predicted"
        elif current_price is not None:
            projected_value = amount
            asset_return = 0.0
            status = "no_prediction"
        else:
            projected_value = amount
            asset_return = 0.0
            status = "unavailable"

        assets.append({
            "ticker": ticker,
            "allocation_pct": alloc * 100,
            "invested": amount,
            "current_price": current_price,
            "predicted_change_pct": pct_change,
            "projected_value": projected_value,
            "return_pct": asset_return,
            "volatility": vol,
            "status": status,
        })

    total_current = investment
    total_projected = sum(a["projected_value"] for a in assets)
    total_return_pct = ((total_projected - total_current) / total_current) * 100

    risk = assess_portfolio_risk(volatilities, allocations)

    return {
        "assets": assets,
        "total_current": total_current,
        "total_projected": total_projected,
        "total_return_pct": total_return_pct,
        "risk": risk,
    }


# ============================================================
# DONUT CHART
# ============================================================

def create_allocation_chart(assets: list[dict]) -> go.Figure:
    """Create a Plotly donut chart showing portfolio allocation."""
    labels = [a["ticker"] for a in assets]
    values = [a["allocation_pct"] for a in assets]
    colors = ["#3b82f6", "#8b5cf6", "#22c55e", "#f59e0b", "#ef4444"]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors[:len(labels)]),
        textinfo="label+percent",
        textfont=dict(size=13, color="#e2e8f0"),
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    )])

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0", family="Inter, sans-serif"),
        height=300,
        margin=dict(l=20, r=20, t=20, b=20),
        showlegend=False,
        annotations=[dict(
            text="Portfolio",
            x=0.5, y=0.5,
            font_size=16, font_color="#94a3b8",
            showarrow=False,
        )],
    )

    return fig


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    print("=== Portfolio Simulator Test ===")

    result = simulate_portfolio(
        tickers=["AAPL", "MSFT", "BTC-USD"],
        allocations=[0.4, 0.35, 0.25],
        investment=100000,
        predicted_changes={"AAPL": 2.5, "MSFT": 1.8, "BTC-USD": -3.2},
    )

    print(f"Total invested: {result['total_current']:,.2f}")
    print(f"Projected value: {result['total_projected']:,.2f}")
    print(f"Portfolio return: {result['total_return_pct']:+.2f}%")
    print(f"Risk: {result['risk']['label']}")

    for a in result["assets"]:
        print(f"  {a['ticker']}: {a['allocation_pct']:.0f}% → {a['return_pct']:+.1f}%")
