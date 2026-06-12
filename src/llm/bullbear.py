"""Bull vs Bear debate — the killer feature (file: src/llm/bullbear.py).

v1 prompt templates. Expect to iterate after the first real runs:
tighten wording, force more numbers, calibrate verdict confidence.
"""
from __future__ import annotations

from src.llm.client import ask_claude

BULL_PROMPT = """You are a sharp buy-side analyst. Make the STRONGEST honest bull case
for {ticker} using ONLY the data below. Do not invent facts.

Rules:
- Output plain paragraphs only. No markdown headers (no # or ##), no horizontal rules,
  no ticker or title at the top. Bold only the lead-in sentence of each paragraph.
- Lead with the single most compelling argument.
- Use specific numbers from the data in every paragraph.
- Acknowledge nothing about the bear side; that's another analyst's job.
- 3 short paragraphs maximum.
- Anomalous trading days (Isolation Forest) are statistically unusual days by volume,
  intraday range, or return only. You may flag them as elevated-volatility events, but do
  NOT imply institutional accumulation, distribution, informed trading, or foreknowledge
  of future events.

DATA:
{context}"""

BEAR_PROMPT = """You are a sceptical risk-focused analyst. Make the STRONGEST honest bear case
for {ticker} using ONLY the data below. Do not invent facts.

Rules:
- Output plain paragraphs only. No markdown headers (no # or ##), no horizontal rules,
  no ticker or title at the top. Bold only the lead-in sentence of each paragraph.
- Lead with the single biggest risk.
- Use specific numbers from the data (risk metrics, valuation, anomalies, negative news).
- Acknowledge nothing about the bull side; that's another analyst's job.
- 3 short paragraphs maximum.
- Anomalous trading days (Isolation Forest) are statistically unusual days by volume,
  intraday range, or return only. You may flag them as elevated-volatility events, but do
  NOT imply institutional accumulation, distribution, informed trading, or foreknowledge
  of future events.

DATA:
{context}"""

SYNTHESIS_PROMPT = """You are the head of research. Two analysts debated {ticker}.

BULL CASE:
{bull}

BEAR CASE:
{bear}

UNDERLYING DATA:
{context}

Write the final verdict following these rules exactly:

FORMAT:
- Output plain paragraphs only. No markdown headers (no # or ##), no horizontal rules,
  no ticker or title at the top.
- First line must be exactly: "TL;DR: <stance>, conviction <N>/10 — <one short sentence>."
- Then one sentence naming the core disagreement between the bull and the bear.
- Then the verdict body: maximum 2 short paragraphs weighing the strongest points of each
  side with specific numbers.
- Then "What would change my mind:" followed by exactly 3 concrete, observable triggers.

STANCE: one of [Bullish / Cautiously bullish / Neutral / Cautiously bearish / Bearish].
Stance must be logically consistent with conviction — do not write "Cautiously bullish"
with conviction 3, for example.

CONVICTION (use the full 1–10 scale — 6 is NOT a default):
- Bull evidence clearly dominates → 7–8
- Bear evidence clearly dominates → 3–4
- Genuinely mixed data → 5–6, and explicitly state which side has the marginal edge and why
- Reserve 9–10 for overwhelming one-sided evidence; 1–2 for near-certain deterioration.

Be decisive. If the data is mixed, say so explicitly and name the deciding factor."""


def run_debate(ticker: str, context: str) -> dict:
    """Run bull -> bear -> synthesis. Returns {'bull', 'bear', 'verdict'}."""
    bull = ask_claude(BULL_PROMPT.format(ticker=ticker, context=context))
    bear = ask_claude(BEAR_PROMPT.format(ticker=ticker, context=context))
    verdict = ask_claude(
        SYNTHESIS_PROMPT.format(ticker=ticker, bull=bull, bear=bear, context=context),
        max_tokens=1500,
    )
    return {"bull": bull, "bear": bear, "verdict": verdict}