"""
============================================================
LIVE NEWS FETCHER
============================================================
Fetches headlines from multiple sources with sentiment scoring.
Fallback chain: NewsAPI → RSS feeds → yfinance .news
============================================================
"""

import os
import datetime as dt
from typing import Optional

import streamlit as st


# ============================================================
# SENTIMENT SCORING (TextBlob — fast)
# ============================================================

def _compute_sentiment(text: str) -> float:
    """Compute sentiment polarity using TextBlob. Returns -1 to +1."""
    try:
        from textblob import TextBlob
        blob = TextBlob(text)
        return round(blob.sentiment.polarity, 3)
    except Exception:
        return 0.0


def _time_ago(published: str) -> str:
    """Convert a datetime string to human-readable time ago."""
    try:
        if isinstance(published, dt.datetime):
            pub_dt = published
        else:
            # Try multiple formats
            for fmt in ["%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z",
                        "%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S GMT",
                        "%Y-%m-%d %H:%M:%S"]:
                try:
                    pub_dt = dt.datetime.strptime(published[:30], fmt)
                    break
                except ValueError:
                    continue
            else:
                return "recently"

        # Make timezone-naive for comparison
        if pub_dt.tzinfo is not None:
            pub_dt = pub_dt.replace(tzinfo=None)

        now = dt.datetime.utcnow()
        diff = now - pub_dt

        if diff.total_seconds() < 60:
            return "just now"
        elif diff.total_seconds() < 3600:
            mins = int(diff.total_seconds() / 60)
            return f"{mins} min ago"
        elif diff.total_seconds() < 86400:
            hrs = int(diff.total_seconds() / 3600)
            return f"{hrs} hr{'s' if hrs > 1 else ''} ago"
        elif diff.days == 1:
            return "Yesterday"
        elif diff.days < 7:
            return f"{diff.days} days ago"
        else:
            return f"{diff.days // 7}w ago"

    except Exception:
        return "recently"


# ============================================================
# SOURCE 1: NewsAPI
# ============================================================

def _fetch_newsapi(query: str, api_key: str, max_results: int = 20) -> list[dict]:
    """Fetch headlines from NewsAPI."""
    import requests

    try:
        to_date = dt.date.today()
        from_date = to_date - dt.timedelta(days=3)

        url = (
            f"https://newsapi.org/v2/everything?"
            f"q={query}&from={from_date}&to={to_date}"
            f"&language=en&sortBy=publishedAt&pageSize={max_results}"
            f"&apiKey={api_key}"
        )
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])

        results = []
        for a in articles:
            title = a.get("title", "")
            if not title or title == "[Removed]":
                continue
            results.append({
                "title": title,
                "source": a.get("source", {}).get("name", "Unknown"),
                "time_ago": _time_ago(a.get("publishedAt", "")),
                "url": a.get("url", "#"),
                "sentiment": _compute_sentiment(title),
            })
        return results

    except Exception:
        return []


# ============================================================
# SOURCE 2: RSS FEEDS
# ============================================================

def _fetch_rss(query: str, asset_class: str) -> list[dict]:
    """Fetch headlines from RSS feeds using feedparser."""
    try:
        import feedparser
    except ImportError:
        return []

    rss_urls = []

    # Choose RSS feeds based on asset class
    if asset_class in ("Stock",) and query:
        # Yahoo Finance RSS
        rss_urls.append(f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={query}&region=US&lang=en-US")
    elif asset_class == "Crypto":
        rss_urls.append("https://www.coindesk.com/arc/outboundfeeds/rss/")
    else:
        rss_urls.append(f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={query}&region=US&lang=en-US")

    results = []
    for url in rss_urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:15]:
                title = entry.get("title", "")
                if not title:
                    continue
                published = entry.get("published", entry.get("updated", ""))
                results.append({
                    "title": title,
                    "source": feed.feed.get("title", "RSS Feed"),
                    "time_ago": _time_ago(published),
                    "url": entry.get("link", "#"),
                    "sentiment": _compute_sentiment(title),
                })
        except Exception:
            continue

    return results


# ============================================================
# SOURCE 3: yfinance .news
# ============================================================

def _fetch_yfinance_news(ticker: str) -> list[dict]:
    """Fetch headlines from yfinance ticker.news."""
    try:
        import yfinance as yf
        yf_ticker = yf.Ticker(ticker)
        news = yf_ticker.news or []

        results = []
        for item in news[:15]:
            title = item.get("title", "")
            if not title:
                continue

            # Handle publisher info
            publisher = "Unknown"
            if "publisher" in item:
                publisher = item["publisher"]
            elif "source" in item:
                publisher = item["source"]

            # Handle time
            pub_time = ""
            if "providerPublishTime" in item:
                try:
                    pub_time = dt.datetime.fromtimestamp(item["providerPublishTime"]).isoformat()
                except Exception:
                    pub_time = ""

            results.append({
                "title": title,
                "source": publisher,
                "time_ago": _time_ago(pub_time) if pub_time else "recently",
                "url": item.get("link", "#"),
                "sentiment": _compute_sentiment(title),
            })
        return results

    except Exception:
        return []


# ============================================================
# MAIN FETCHER — CASCADING FALLBACK
# ============================================================

def fetch_headlines(
    ticker: str,
    asset_name: str,
    asset_class: str,
    api_key: Optional[str] = None,
) -> list[dict]:
    """
    Fetch news headlines with cascading fallback.
    Priority: NewsAPI → RSS → yfinance .news

    Parameters
    ----------
    ticker      : yfinance ticker symbol
    asset_name  : human-readable asset name
    asset_class : "Stock", "Crypto", "Commodity", etc.
    api_key     : optional NewsAPI key

    Returns
    -------
    list of dicts with keys: title, source, time_ago, url, sentiment
    """
    # Build search query
    class_word = {
        "Stock": "stock", "ETF": "ETF", "Crypto": "cryptocurrency",
        "Commodity": "commodity", "Forex": "forex", "Index": "index",
    }.get(asset_class, "")

    # Clean asset name for search
    search_name = asset_name.split(" Ltd")[0].split(" Inc")[0].split(" Corp")[0]
    query = f"{search_name} {class_word}".strip()

    headlines = []

    # Try NewsAPI first
    newsapi_key = api_key or os.getenv("NEWSAPI_KEY")
    if newsapi_key:
        headlines = _fetch_newsapi(query, newsapi_key)
        if headlines:
            return headlines

    # Try RSS feeds
    ticker_clean = ticker.split(".")[0].replace("=", "").replace("^", "")
    headlines = _fetch_rss(ticker_clean, asset_class)
    if headlines:
        return headlines

    # Fall back to yfinance
    headlines = _fetch_yfinance_news(ticker)
    if headlines:
        return headlines

    # No news available
    return [{
        "title": f"No recent news found for {asset_name}",
        "source": "MarketOracle",
        "time_ago": "—",
        "url": "#",
        "sentiment": 0.0,
    }]


# ============================================================
# CACHED WRAPPER FOR STREAMLIT
# ============================================================

@st.cache_data(ttl=300, show_spinner=False)
def get_news_with_cache(
    ticker: str,
    asset_name: str,
    asset_class: str,
    api_key: Optional[str] = None,
) -> list[dict]:
    """Cached version of fetch_headlines — refreshes every 5 minutes."""
    return fetch_headlines(ticker, asset_name, asset_class, api_key)


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    print("=== News Fetcher Test ===")
    news = fetch_headlines("AAPL", "Apple Inc", "Stock")
    for item in news[:5]:
        s = item["sentiment"]
        dot = "🟢" if s > 0.05 else "🔴" if s < -0.05 else "⚪"
        print(f"  {dot} [{item['time_ago']}] {item['title'][:60]}... — {item['source']}")
    print(f"\nTotal headlines: {len(news)}")
