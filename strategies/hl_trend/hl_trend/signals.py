"""
Signal logic, shared by the backtester and the paper runner so both trade the
exact same rules.

Rules (evaluated on a CLOSED bar, acted on at the next bar's open):
  * Long entry:  close > highest high of the prior ``entry_lookback`` bars
                 AND close > EMA(``trend_ema``).
  * Short entry: close < lowest low of the prior ``entry_lookback`` bars
                 AND close < EMA(``trend_ema``)  (if ``allow_short``).
  * Exit long:   close < lowest low of the prior ``exit_lookback`` bars,
                 or the trailing stop is hit intrabar.
  * Exit short:  mirror image.
  * Stop:        entry -/+ ``stop_atr`` x ATR, then trails at
                 extreme-since-entry -/+ ``stop_atr`` x ATR (chandelier), never loosens.
"""

from __future__ import annotations

import pandas as pd

from hl_trend.config import StrategyParams
from hl_trend.indicators import atr
from hl_trend.indicators import donchian_prior
from hl_trend.indicators import ema
from hl_trend.indicators import rolling_percentile


BARS_PER_DAY = {"1h": 24, "2h": 12, "4h": 6, "8h": 3, "12h": 2, "1d": 1}


def compute_features(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    out = df.copy()
    out["entry_hi"], out["entry_lo"] = donchian_prior(df, p.entry_lookback)
    out["exit_hi"], out["exit_lo"] = donchian_prior(df, p.exit_lookback)
    out["ema"] = ema(df["close"], p.trend_ema)
    out["atr"] = atr(df, p.atr_len)
    out["atr_pct"] = out["atr"] / df["close"]
    year = 365 * BARS_PER_DAY.get(p.bar_interval, 6)
    out["vol_pctile"] = rolling_percentile(out["atr_pct"], year)
    long_sig = (out["close"] > out["entry_hi"]) & (out["close"] > out["ema"])
    short_sig = (out["close"] < out["entry_lo"]) & (out["close"] < out["ema"])
    if not p.allow_short:
        short_sig[:] = False
    out["signal"] = 0
    out.loc[long_sig, "signal"] = 1
    out.loc[short_sig, "signal"] = -1
    out["exit_long"] = out["close"] < out["exit_lo"]
    out["exit_short"] = out["close"] > out["exit_hi"]
    # Warmup: no signals until every indicator is defined.
    ready = out[["entry_hi", "exit_lo", "ema", "atr"]].notna().all(axis=1)
    out.loc[~ready, "signal"] = 0
    return out


def trail_stop(side: int, current_stop: float, extreme: float, atr_value: float, stop_atr: float) -> float:
    """
    Chandelier stop that only ever tightens.

    ``extreme`` is the highest high (long) or lowest low (short) since entry.
    """
    if side > 0:
        return max(current_stop, extreme - stop_atr * atr_value)
    return min(current_stop, extreme + stop_atr * atr_value)
