"""
Indicators. Every function only uses data up to and including the current bar,
and the breakout channels are shifted by one bar so a bar is never compared to
itself (no lookahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(df: pd.DataFrame, length: int) -> pd.Series:
    """
    Wilder's ATR.
    """
    return true_range(df).ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def donchian_prior(df: pd.DataFrame, length: int) -> tuple[pd.Series, pd.Series]:
    """
    Highest high and lowest low of the ``length`` bars BEFORE the current bar.
    """
    upper = df["high"].rolling(length, min_periods=length).max().shift(1)
    lower = df["low"].rolling(length, min_periods=length).min().shift(1)
    return upper, lower


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    """
    Percentile rank (0..1) of each value within its trailing window.
    """

    def _rank(x: np.ndarray) -> float:
        return float((x[:-1] < x[-1]).mean()) if len(x) > 1 else np.nan

    min_periods = max(20, window // 4)
    return series.rolling(window, min_periods=min_periods).apply(_rank, raw=True)
