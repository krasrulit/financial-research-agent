"""News retrieval via Tavily (file: src/data/news.py)."""
from __future__ import annotations

import os

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


def get_news(ticker: str, company_name: str | None = None, max_results: int = 5) -> list[dict]:
    """Fetch recent news for a company.

    Returns a list of {"title", "url", "snippet"} dicts; empty list on any failure
    so the pipeline degrades gracefully when news is unavailable.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []
    try:
        client = TavilyClient(api_key=api_key)
        query = f"{company_name or ticker} stock news"
        response = client.search(query=query, topic="news", days=7, max_results=max_results)
        results = response.get("results", []) if isinstance(response, dict) else []
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": (r.get("content") or "")[:300],
            }
            for r in results
        ]
    except Exception:
        return []