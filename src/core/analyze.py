"""Interface-independent core: analyze(ticker) -> report string.

CLI, Streamlit and Telegram are thin wrappers around this function.
"""
from __future__ import annotations

from src.data.market import get_market_data
from src.llm.client import generate_report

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

    # EXTENSION POINT (Fri): news = get_news(...)  -> pass into extra_context
    # EXTENSION POINT (Sat): risk / anomalies / sentiment -> extra_context
    # EXTENSION POINT (Sun): replace generate_report with bull/bear debate
    return generate_report(data)
