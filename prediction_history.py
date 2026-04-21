"""
============================================================
PREDICTION HISTORY TRACKER
============================================================
Manages a persistent JSON log of every prediction the model
makes. Tracks outcomes by checking actual prices after 7 days.
============================================================
"""

import os
import json
import uuid
import datetime as dt
from typing import Optional

import yfinance as yf


# ============================================================
# CONFIG
# ============================================================

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prediction_log.json")
OUTCOME_DAYS = 7        # days to wait before checking outcome
CORRECT_THRESHOLD = 2.0  # % change needed to count as CORRECT


# ============================================================
# INTERNAL HELPERS
# ============================================================

def _load_log() -> list[dict]:
    """Load the prediction log from disk."""
    if not os.path.exists(LOG_FILE):
        return []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return []
    except (json.JSONDecodeError, IOError):
        return []


def _save_log(entries: list[dict]) -> None:
    """Save the prediction log to disk."""
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False, default=str)


def _fetch_current_price(ticker: str) -> Optional[float]:
    """Fetch the most recent closing price for a ticker via yfinance."""
    try:
        df = yf.download(ticker, period="5d", progress=False, auto_adjust=True)
        if df.empty:
            return None
        if hasattr(df.columns, 'get_level_values'):
            try:
                df.columns = df.columns.get_level_values(0)
            except Exception:
                pass
        return float(df["Close"].iloc[-1])
    except Exception:
        return None


# ============================================================
# PUBLIC API
# ============================================================

def log_prediction(
    ticker: str,
    signal: str,
    predicted_price: float,
    actual_price_at_time: float,
    confidence: float,
    top_reasons: list[str],
) -> dict:
    """
    Log a new prediction entry.

    Parameters
    ----------
    ticker              : Yahoo Finance ticker symbol
    signal              : "BUY", "SELL", or "HOLD"
    predicted_price     : model's predicted price (7-day ahead)
    actual_price_at_time: current price at prediction time
    confidence          : model confidence (0-100 scale)
    top_reasons         : list of plain English reason strings

    Returns
    -------
    The created entry dict.
    """
    entries = _load_log()

    entry = {
        "id": str(uuid.uuid4()),
        "date": dt.date.today().isoformat(),
        "ticker": ticker,
        "signal": signal,
        "predicted_price": round(float(predicted_price), 2),
        "actual_price_at_time": round(float(actual_price_at_time), 2),
        "confidence": round(float(confidence), 1),
        "top_reasons": top_reasons,
        "outcome": None,
        "outcome_date": None,
        "outcome_return_pct": None,
    }

    entries.append(entry)
    _save_log(entries)

    return entry


def update_outcomes() -> int:
    """
    Check all unresolved predictions. If 7+ days have passed,
    fetch the current price and determine outcome.

    Returns
    -------
    Number of outcomes updated.
    """
    entries = _load_log()
    if not entries:
        return 0

    today = dt.date.today()
    updated = 0

    for entry in entries:
        if entry.get("outcome") is not None:
            continue

        try:
            pred_date = dt.date.fromisoformat(entry["date"])
        except (ValueError, KeyError):
            continue

        days_elapsed = (today - pred_date).days
        if days_elapsed < OUTCOME_DAYS:
            continue

        # Fetch current price
        current_price = _fetch_current_price(entry["ticker"])
        if current_price is None:
            continue

        # Calculate return
        price_at_time = entry.get("actual_price_at_time", 0)
        if price_at_time <= 0:
            continue

        return_pct = ((current_price - price_at_time) / price_at_time) * 100

        # Determine outcome
        signal = entry.get("signal", "HOLD")
        if signal == "BUY" and return_pct > CORRECT_THRESHOLD:
            outcome = "CORRECT"
        elif signal == "SELL" and return_pct < -CORRECT_THRESHOLD:
            outcome = "CORRECT"
        elif signal == "HOLD" and abs(return_pct) <= CORRECT_THRESHOLD:
            outcome = "CORRECT"
        else:
            outcome = "INCORRECT"

        entry["outcome"] = outcome
        entry["outcome_date"] = today.isoformat()
        entry["outcome_return_pct"] = round(return_pct, 2)
        updated += 1

    if updated > 0:
        _save_log(entries)

    return updated


def get_all_predictions() -> list[dict]:
    """Return all prediction entries (newest first)."""
    entries = _load_log()
    return list(reversed(entries))


def get_stats() -> dict:
    """
    Compute summary statistics from the prediction log.

    Returns
    -------
    dict with keys:
        total_predictions : int
        resolved          : int
        accuracy_rate     : float (0-100) or None if no resolved
        avg_return_correct_buys : float or None
    """
    entries = _load_log()

    total = len(entries)
    resolved = [e for e in entries if e.get("outcome") is not None]
    correct = [e for e in resolved if e["outcome"] == "CORRECT"]

    correct_buys = [
        e for e in correct
        if e.get("signal") == "BUY" and e.get("outcome_return_pct") is not None
    ]

    accuracy = (len(correct) / len(resolved) * 100) if resolved else None
    avg_return = (
        sum(e["outcome_return_pct"] for e in correct_buys) / len(correct_buys)
        if correct_buys else None
    )

    return {
        "total_predictions": total,
        "resolved": len(resolved),
        "accuracy_rate": round(accuracy, 1) if accuracy is not None else None,
        "avg_return_correct_buys": round(avg_return, 2) if avg_return is not None else None,
    }


def get_winning_predictions(min_return: float = 5.0, limit: int = 6) -> list[dict]:
    """
    Return the top winning predictions (CORRECT with return > min_return%).

    Parameters
    ----------
    min_return : minimum return % to qualify as a "winner"
    limit      : maximum number of entries to return

    Returns
    -------
    List of entry dicts, sorted by return % descending.
    """
    entries = _load_log()

    winners = [
        e for e in entries
        if e.get("outcome") == "CORRECT"
        and e.get("outcome_return_pct") is not None
        and e["outcome_return_pct"] > min_return
    ]

    winners.sort(key=lambda x: x["outcome_return_pct"], reverse=True)
    return winners[:limit]


def get_pending_predictions() -> list[dict]:
    """Return predictions that haven't been resolved yet."""
    entries = _load_log()
    today = dt.date.today()

    pending = []
    for e in entries:
        if e.get("outcome") is not None:
            continue
        try:
            pred_date = dt.date.fromisoformat(e["date"])
            days_left = OUTCOME_DAYS - (today - pred_date).days
            e["_days_until_check"] = max(0, days_left)
        except (ValueError, KeyError):
            e["_days_until_check"] = "?"
        pending.append(e)

    return list(reversed(pending))


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    print("=== Prediction History Module ===")
    print(f"Log file: {LOG_FILE}")
    print(f"Current entries: {len(_load_log())}")

    stats = get_stats()
    print(f"Stats: {stats}")

    pending = get_pending_predictions()
    print(f"Pending: {len(pending)}")

    winners = get_winning_predictions()
    print(f"Winners: {len(winners)}")
