"""Interface-independent core: analyze(ticker) -> report string.

CLI, Streamlit and Telegram are thin wrappers around this function.
"""
from __future__ import annotations

from src.data.market import get_market_data
from src.data.news import get_news
from src.llm.client import generate_report
from src.ml.risk import compute_risk_metrics
from src.ml.anomaly import detect_anomalies
from src.ml.sentiment import score_headlines

_ALLOWED_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")


def analyze(ticker: str) -> str:
    """Run the full analysis pipeline for one ticker."""
    ticker = ticker.strip().upper()
    if not ticker or len(ticker) > 10 or not set(ticker) <= _ALLOWED_CHARS:
        return f"'{ticker}' doesn't look like a valid ticker symbol."

    data = get_market_data(ticker)
    if data is None:
        return (
            f"Couldn't find market data for '{ticker}'. "
            "Check the ticker symbol (US-listed stocks work best)."
        )

    news = get_news(data["ticker"], data.get("company_name"))
    news_block = "\n".join(
        f"- {n['title']}: {n['snippet'][:200]}" for n in news
    ) or "No recent news found."

    risk = compute_risk_metrics(data["price_history"])
    anomalies = detect_anomalies(data["price_history"])
    sentiment = score_headlines([n["title"] for n in news])

    extra = f"""
RECENT NEWS (7 days):
{news_block}

NEWS SENTIMENT (FinBERT): {sentiment['overall']} (score {sentiment['score']})

RISK METRICS (1y daily): {risk}

ANOMALOUS TRADING DAYS: {anomalies or 'none detected'}
"""

    return generate_report(data, extra_context=extra)