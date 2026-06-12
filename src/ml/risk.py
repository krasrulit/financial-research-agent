"""Quant risk metrics (file: src/ml/risk.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS = 252


def _daily_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


def _strip_tz(series: pd.Series) -> pd.Series:
    if isinstance(series.index, pd.DatetimeIndex) and series.index.tz is not None:
        series = series.copy()
        series.index = series.index.tz_localize(None)
    return series


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free_annual: float = 0.05) -> float:
    excess = returns - risk_free_annual / TRADING_DAYS
    std = excess.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def max_drawdown(prices: pd.Series) -> float:
    """Largest peak-to-trough decline. Returned as a negative fraction, e.g. -0.23."""
    running_max = prices.cummax()
    drawdown = (prices - running_max) / running_max
    return float(drawdown.min())


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical 1-day VaR as a (negative) fraction at the given confidence."""
    return float(np.percentile(returns, (1 - confidence) * 100))


def beta_vs_market(returns: pd.Series, market_returns: pd.Series) -> float | None:
    joined = pd.concat([_strip_tz(returns), _strip_tz(market_returns)], axis=1).dropna()
    if len(joined) < 30:
        return None
    cov = np.cov(joined.iloc[:, 0], joined.iloc[:, 1])
    if cov[1, 1] == 0:
        return None
    return float(cov[0, 1] / cov[1, 1])


def compute_risk_metrics(price_history: pd.DataFrame) -> dict:
    """All risk metrics for a price history DataFrame (needs a 'Close' column)."""
    close = price_history["Close"]
    returns = _daily_returns(close)

    metrics = {
        "sharpe_ratio": round(sharpe_ratio(returns), 2),
        "annualized_volatility_pct": round(annualized_volatility(returns) * 100, 1),
        "max_drawdown_pct": round(max_drawdown(close) * 100, 1),
        "daily_var_95_pct": round(value_at_risk(returns) * 100, 2),
        "beta_vs_spy": None,
    }
    try:
        spy_close = yf.Ticker("SPY").history(period="1y")["Close"]
        beta = beta_vs_market(returns, _daily_returns(spy_close))
        metrics["beta_vs_spy"] = round(beta, 2) if beta is not None else None
    except Exception:
        pass
    return metrics