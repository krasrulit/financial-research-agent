"""Interface-independent core, FINAL Sunday version (file: src/core/analyze.py).

Replaces the skeleton analyze.py once news/risk/anomaly/sentiment/bullbear exist.
If a module isn't added yet, comment out its block — everything degrades gracefully.
"""
from __future__ import annotations

from src.data.market import get_market_data
from src.data.news import get_news
from src.llm.bullbear import run_debate
from src.llm.client import _format_market_data  # reuse the formatter
from src.ml.anomaly import detect_anomalies
from src.ml.risk import compute_risk_metrics
from src.ml.sentiment import score_headlines

_ALLOWED_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")


def _build_context(data: dict) -> str:
    """Assemble everything the LLM sees: fundamentals + news + ML signals."""
    sections = [f"FUNDAMENTALS:\n{_format_market_data(data)}"]

    news = get_news(data["ticker"], data.get("company_name"))
    if news:
        headlines = "\n".join(f"- {n['title']}" for n in news)
        sections.append(f"RECENT NEWS (7 days):\n{headlines}")
        sentiment = score_headlines([n["title"] for n in news])
        sections.append(
            f"NEWS SENTIMENT (FinBERT): {sentiment['overall']} (score {sentiment['score']})"
        )
    else:
        sections.append("RECENT NEWS: none found in the last 7 days.")

    risk = compute_risk_metrics(data["price_history"])
    sections.append(
        "RISK METRICS (1y daily): "
        f"Sharpe {risk['sharpe_ratio']}, "
        f"annualized vol {risk['annualized_volatility_pct']}%, "
        f"max drawdown {risk['max_drawdown_pct']}%, "
        f"1-day VaR(95%) {risk['daily_var_95_pct']}%, "
        f"beta vs SPY {risk['beta_vs_spy']}"
    )

    anomalies = detect_anomalies(data["price_history"])
    sections.append(
        f"ANOMALOUS TRADING DAYS (Isolation Forest): {', '.join(anomalies) if anomalies else 'none detected'}"
    )
    return "\n\n".join(sections)


def analyze(ticker: str) -> str:
    """Full pipeline: data -> signals -> bull/bear debate -> formatted report."""
    ticker = ticker.strip().upper()
    if not ticker or len(ticker) > 10 or not set(ticker) <= _ALLOWED_CHARS:
        return f"'{ticker}' doesn't look like a valid ticker symbol."

    data = get_market_data(ticker)
    if data is None:
        return (
            f"Couldn't find market data for '{ticker}'. "
            "Check the ticker symbol (US-listed stocks work best)."
        )

    context = _build_context(data)
    try:
        debate = run_debate(ticker, context)
    except Exception as exc:  # noqa: BLE001
        return f"[Analysis failed at the LLM stage: {exc}]"

    name = data.get("company_name", ticker)
    return (
        f"# {name} ({ticker}) — Research Report\n\n"
        f"## 🐂 Bull case\n{debate['bull']}\n\n"
        f"## 🐻 Bear case\n{debate['bear']}\n\n"
        f"## ⚖️ Verdict\n{debate['verdict']}\n"
    )