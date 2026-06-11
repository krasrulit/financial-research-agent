# Financial Research AI Agent

AI agent that automates equity research: enter a ticker, get a balanced
analyst-style report (bull case vs bear case + verdict) built on market data,
news sentiment, risk metrics and anomaly detection.

## Status
Walking skeleton: ticker -> market data (yfinance) -> Claude report (CLI).
New signals land daily. See roadmap in repo issues.

## Quickstart
1. `python -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. `cp .env.example .env` and add your `ANTHROPIC_API_KEY`
4. `python main.py AAPL`

## Architecture (target)

```mermaid
flowchart LR
    U[CLI / Streamlit / Telegram] --> A["analyze(ticker)"]
    A --> D1[yfinance: prices and fundamentals]
    A --> D2[Tavily: news]
    D1 --> M[ML signals: risk metrics, FinBERT sentiment, anomaly detection]
    D2 --> M
    M --> B[Claude: bull case]
    M --> C[Claude: bear case]
    B --> S[Claude: synthesis verdict]
    C --> S
    S --> R[Research report]
```
