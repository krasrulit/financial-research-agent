# CLAUDE.md — project context for AI coding agents

> The same content works as `AGENTS.md` for Codex and `.cursorrules` for Cursor.
> Keep copies in sync if you create them.

## What this project is

Financial Research AI Agent: ticker in → balanced analyst report out
(bull case vs bear case + verdict). Built on yfinance data, Tavily news,
FinBERT sentiment, quant risk metrics and Isolation Forest anomaly detection,
orchestrated around one interface-independent core function:
`analyze(ticker) -> str` in `src/core/analyze.py`.

Deadline-driven MVP (July 1). Working > pretty. Vertical slices: every change
must leave `python main.py AAPL` producing a report.

## Architecture rules

- `src/core/analyze.py` is the only orchestration point. UI layers (CLI now;
  Streamlit and Telegram later) are thin wrappers and must not contain logic.
- Data fetchers live in `src/data/`, ML signals in `src/ml/`, LLM code in `src/llm/`.
- Every external call (yfinance, Tavily, Anthropic API) degrades gracefully:
  return `None` / `[]` / an error string. Never crash the pipeline.
- Secrets come only from `.env` via python-dotenv. Never hardcode keys,
  never print or log them, never commit `.env`.

## Code style

- Python 3.10+, type hints on all functions, concise English docstrings.
- `from __future__ import annotations` at the top of every module.
- Small single-purpose functions. Readable beats clever.
- No new dependencies without need; when one is added, add it to
  `requirements.txt` in the same change.

## ML integrity rules (critical — portfolio and competition project)

- NO lookahead bias: features at time `t` may use only data ≤ `t`.
  Chronological train/test splits only. Never random-shuffle time series.
- Never overclaim: directional outputs are "probabilistic signals with
  reported out-of-sample accuracy", not price predictions.
- Every reported metric must be out-of-sample and reproducible.

## Testing and verification

- After any change, run `python main.py AAPL` — it must produce a report.
- Tests live in `tests/`, run with `pytest`. Offline by default;
  mark network-dependent tests explicitly.

## What NOT to do

- Do not refactor beyond the task that was asked.
- Do not add features outside the current day's scope.
- Do not replace error-string returns in `analyze()` with raised exceptions.
- Do not commit `models/*.pkl`, `.env`, or notebook outputs.
