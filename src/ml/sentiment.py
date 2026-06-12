"""News sentiment via FinBERT (file: src/ml/sentiment.py).

Heavy deps (transformers + torch) are imported lazily so the rest of the
pipeline works even before they are installed. First call downloads the
ProsusAI/finbert model (~400MB) — expected, one-time.
"""
from __future__ import annotations

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline  # lazy import

        _pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")
    return _pipeline


def score_headlines(headlines: list[str]) -> dict:
    """Score news headlines with FinBERT.

    Returns {"overall": str, "score": float in [-1, 1], "per_headline": list}.
    Degrades to neutral/unavailable instead of raising.
    """
    headlines = [h for h in headlines if h]
    if not headlines:
        return {"overall": "neutral", "score": 0.0, "per_headline": []}

    try:
        results = _get_pipeline()(headlines)
    except Exception as exc:  # model not installed / download failed
        return {"overall": "unavailable", "score": 0.0, "per_headline": [], "error": str(exc)}

    signed_scores: list[float] = []
    per_headline: list[dict] = []
    for headline, result in zip(headlines, results):
        label = result["label"].lower()
        confidence = float(result["score"])
        value = confidence if label == "positive" else -confidence if label == "negative" else 0.0
        signed_scores.append(value)
        per_headline.append(
            {"headline": headline, "label": label, "confidence": round(confidence, 2)}
        )

    avg = sum(signed_scores) / len(signed_scores)
    overall = "positive" if avg > 0.15 else "negative" if avg < -0.15 else "neutral"
    return {"overall": overall, "score": round(avg, 2), "per_headline": per_headline}