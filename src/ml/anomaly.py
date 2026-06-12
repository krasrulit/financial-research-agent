"""Anomaly detection on price/volume behaviour (file: src/ml/anomaly.py)."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(price_history: pd.DataFrame, contamination: float = 0.02) -> list[str]:
    """Detect anomalous trading days via Isolation Forest.

    Features per day: daily return, intraday range, volume vs 20-day average.
    Returns up to 5 most recent anomalous dates as 'YYYY-MM-DD' strings.
    """
    df = price_history.copy()
    df["return"] = df["Close"].pct_change()
    df["range_pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    features = df[["return", "range_pct", "volume_ratio"]].dropna()
    if len(features) < 60:
        return []

    model = IsolationForest(contamination=contamination, random_state=42)
    labels = model.fit_predict(features)
    anomalous_dates = features.index[labels == -1]
    return [d.strftime("%Y-%m-%d") for d in anomalous_dates[-5:]]