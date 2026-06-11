"""Market data collection via yfinance."""
from __future__ import annotations

import yfinance as yf


def get_market_data(ticker: str, period: str = "1y") -> dict | None:
    """Fetch price history and key fundamentals for a ticker.

    Returns a dict with fundamentals and a `price_history` DataFrame,
    or None if the ticker is invalid / has no price history.
    Missing individual fields are returned as None.
    """
    try:
        t = yf.Ticker(ticker)
        history = t.history(period=period)
        if history is None or history.empty:
            return None

        try:
            info = t.info or {}
        except Exception:
            info = {}

        current_price = info.get("currentPrice")
        if current_price is None:
            current_price = float(history["Close"].iloc[-1])

        return {
            "ticker": ticker.upper(),
            "company_name": info.get("longName") or ticker.upper(),
            "sector": info.get("sector"),
            "current_price": current_price,
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "pb_ratio": info.get("priceToBook"),
            "eps": info.get("trailingEps"),
            "revenue_ttm": info.get("totalRevenue"),
            "debt_to_equity": info.get("debtToEquity"),
            "market_cap": info.get("marketCap"),
            "dividend_yield": info.get("dividendYield"),
            "week52_high": info.get("fiftyTwoWeekHigh"),
            "week52_low": info.get("fiftyTwoWeekLow"),
            "price_history": history,
        }
    except Exception:
        return None
