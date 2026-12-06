"""
Performance statistics. Returns are computed on daily-resampled equity so
Sharpe/Sortino are comparable across bar sizes (crypto trades 365 days a year).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def daily_returns(equity: pd.Series) -> pd.Series:
    daily = equity.resample("1D").last().dropna()
    return daily.pct_change().dropna()


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def summarize(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    out: dict = {}
    if equity.empty or len(equity) < 2:
        return {"trades": 0}
    rets = daily_returns(equity)
    years = (equity.index[-1] - equity.index[0]).total_seconds() / (365.25 * 86400)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    out["start"] = str(equity.index[0].date())
    out["end"] = str(equity.index[-1].date())
    out["final_equity"] = round(float(equity.iloc[-1]), 2)
    out["total_return"] = float(total)
    out["cagr"] = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else float("nan")
    sd = rets.std()
    out["sharpe"] = float(rets.mean() / sd * math.sqrt(365)) if sd > 0 else float("nan")
    downside = rets[rets < 0].std()
    out["sortino"] = float(rets.mean() / downside * math.sqrt(365)) if downside and downside > 0 else float("nan")
    out["max_drawdown"] = max_drawdown(equity)
    out["calmar"] = out["cagr"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else float("nan")
    if trades is not None and not trades.empty:
        wins = trades[trades["net"] > 0]
        losses = trades[trades["net"] <= 0]
        out["trades"] = len(trades)
        out["win_rate"] = len(wins) / len(trades)
        out["avg_win"] = float(wins["net"].mean()) if len(wins) else 0.0
        out["avg_loss"] = float(losses["net"].mean()) if len(losses) else 0.0
        gross_loss = -losses["net"].sum()
        out["profit_factor"] = float(wins["net"].sum() / gross_loss) if gross_loss > 0 else float("inf")
        out["expectancy_usd"] = float(trades["net"].mean())
        out["avg_r"] = float(trades["r_multiple"].mean())
        out["worst_trade_pct_equity"] = float(trades["pct_of_equity"].min())
        out["fees_paid"] = float(trades["fees"].sum())
        out["funding_paid"] = float(trades["funding"].sum())
        out["avg_hold_days"] = float(
            ((trades["exit_time"] - trades["entry_time"]).dt.total_seconds() / 86400).mean(),
        )
    else:
        out["trades"] = 0
    return out


def bootstrap_mean_ci(values: np.ndarray, n: int = 5000, alpha: float = 0.05, seed: int = 7) -> tuple[float, float]:
    """
    Percentile bootstrap CI for the mean of per-trade results.
    """
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def prob_sharpe_positive(rets: pd.Series) -> float:
    """
    Probabilistic Sharpe ratio vs a 0 benchmark (Bailey & Lopez de Prado),
    on daily returns, adjusting for skew and kurtosis.
    """
    from statistics import NormalDist

    n = len(rets)
    if n < 30 or rets.std() == 0:
        return float("nan")
    sr = rets.mean() / rets.std()
    skew = float(rets.skew())
    kurt = float(rets.kurt()) + 3.0
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    z = sr * math.sqrt(n - 1) / denom
    return NormalDist().cdf(z)
