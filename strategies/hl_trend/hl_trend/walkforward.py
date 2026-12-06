"""
Walk-forward validation.

For each fold: pick the parameter set with the best Sharpe on the TRAIN
window, then trade it untouched on the following TEST window. The stitched
test windows form the only equity curve we treat as evidence. Train results
are reported too, so the in-sample vs out-of-sample gap (overfitting) is
visible.

The grid is deliberately small (24 combinations) to limit selection bias.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from dataclasses import replace

import pandas as pd

from hl_trend.backtest import prepare
from hl_trend.backtest import run_backtest
from hl_trend.config import RunConfig
from hl_trend.config import StrategyParams
from hl_trend.metrics import summarize


log = logging.getLogger(__name__)

GRID = {
    "entry_lookback": [20, 40, 60, 90],
    "stop_atr": [2.5, 3.5, 4.5],
    "trend_ema": [100, 200],
}


def param_grid(base: StrategyParams) -> list[StrategyParams]:
    keys = list(GRID)
    out = []
    for values in itertools.product(*(GRID[k] for k in keys)):
        kw = dict(zip(keys, values))
        kw["exit_lookback"] = max(10, kw["entry_lookback"] // 2)
        out.append(replace(base, **kw))
    return out


@dataclass
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_end: pd.Timestamp
    params: StrategyParams
    train_stats: dict
    test_stats: dict


def walk_forward(
    data: dict[str, pd.DataFrame],
    cfg: RunConfig,
    train_months: int = 24,
    test_months: int = 6,
) -> tuple[list[Fold], pd.Series, pd.DataFrame]:
    grid = param_grid(cfg.params)
    # Precompute features once per parameter set over the full history.
    feats = {}
    for prm in grid:
        feats[prm] = prepare(data, replace(cfg, params=prm))

    first = max(df.index[0] for df in data.values())  # start once every coin has data
    last = min(df.index[-1] for df in data.values())
    warm = pd.DateOffset(days=int(max(p.warmup_bars() for p in grid) / 6) + 1)
    t0 = first + warm

    folds: list[Fold] = []
    pieces: list[pd.Series] = []
    trade_frames: list[pd.DataFrame] = []
    equity_carry = cfg.risk.starting_equity
    train_start = t0
    while True:
        train_end = train_start + pd.DateOffset(months=train_months)
        test_end = min(train_end + pd.DateOffset(months=test_months), last)
        if train_end >= last:
            break
        best, best_sr, best_stats = None, -1e9, {}
        for prm in grid:
            res = run_backtest(feats[prm], replace(cfg, params=prm), train_start, train_end)
            st = summarize(res.equity, res.trades_frame())
            sr = st.get("sharpe", float("nan"))
            if sr == sr and sr > best_sr:  # NaN-safe
                best, best_sr, best_stats = prm, sr, st
        if best is None:
            best = cfg.params
        # Test starts with the equity carried over from the previous test window.
        test_cfg = replace(cfg, params=best, risk=replace(cfg.risk, starting_equity=equity_carry))
        res = run_backtest(feats[best], test_cfg, train_end, test_end)
        tf = res.trades_frame()
        st = summarize(res.equity, tf)
        folds.append(Fold(train_start, train_end, test_end, best, best_stats, st))
        if not res.equity.empty:
            pieces.append(res.equity)
            equity_carry = float(res.equity.iloc[-1])
        if not tf.empty:
            trade_frames.append(tf)
        log.info(
            "fold %s..%s test->%s  params N=%d k=%.1f ema=%d  train SR %.2f  test SR %.2f  test ret %.1f%%",
            train_start.date(), train_end.date(), test_end.date(), best.entry_lookback, best.stop_atr,
            best.trend_ema, best_stats.get("sharpe", float("nan")), st.get("sharpe", float("nan")),
            100 * st.get("total_return", 0.0),
        )
        train_start = train_start + pd.DateOffset(months=test_months)
        if test_end >= last:
            break

    oos = pd.concat(pieces) if pieces else pd.Series(dtype=float)
    oos = oos[~oos.index.duplicated(keep="last")]
    trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    return folds, oos, trades


def sensitivity(data: dict[str, pd.DataFrame], cfg: RunConfig, start=None, end=None) -> pd.DataFrame:
    """
    Full-period result for every grid point. A real edge shows up as a broad
    plateau of decent results, not one lucky cell.
    """
    rows = []
    for prm in param_grid(cfg.params):
        c = replace(cfg, params=prm)
        res = run_backtest(prepare(data, c), c, start, end)
        st = summarize(res.equity, res.trades_frame())
        rows.append({
            "entry_lookback": prm.entry_lookback,
            "stop_atr": prm.stop_atr,
            "trend_ema": prm.trend_ema,
            **{k: st.get(k) for k in ("sharpe", "cagr", "max_drawdown", "trades", "profit_factor")},
        })
    return pd.DataFrame(rows)
