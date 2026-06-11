"""Claude API client for report generation."""
from __future__ import annotations

import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")

_MONEY_FIELDS = {"revenue_ttm", "market_cap"}
_SKIP_FIELDS = {"price_history", "ticker", "company_name"}


def _fmt_value(key: str, value: object) -> str:
    if key in _MONEY_FIELDS and isinstance(value, (int, float)):
        return f"{value / 1e9:.1f}B USD"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _format_market_data(data: dict) -> str:
    lines = []
    for key, value in data.items():
        if key in _SKIP_FIELDS or value is None:
            continue
        lines.append(f"- {key}: {_fmt_value(key, value)}")

    history = data.get("price_history")
    if history is not None and len(history) > 1:
        change = (history["Close"].iloc[-1] / history["Close"].iloc[0] - 1) * 100
        lines.append(f"- price_change_over_period_pct: {change:.1f}")
    return "\n".join(lines)


def ask_claude(prompt: str, max_tokens: int = 1024) -> str:
    """Generic single-turn call to Claude. Returns text or raises."""
    client = Anthropic()  # reads ANTHROPIC_API_KEY from environment
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def generate_report(market_data: dict, extra_context: str = "") -> str:
    """Generate a plain-English analyst summary. Returns text, or an error string."""
    prompt = f"""You are a financial analyst writing for a retail investor.

Market data for {market_data.get('company_name')} ({market_data.get('ticker')}):
{_format_market_data(market_data)}
{extra_context}

Write a concise 2-paragraph summary of this stock's current situation:
valuation, financial health, and what the numbers suggest. Use the actual
numbers from the data. Be direct and balanced — mention both strengths
and concerns. Do not give buy/sell advice."""
    try:
        return ask_claude(prompt)
    except Exception as exc:  # noqa: BLE001 - surface any API failure to the user
        return f"[Report generation failed: {exc}]"
