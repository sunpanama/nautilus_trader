"""
Builds the walk-forward report (markdown + CSVs) that the verdict is based on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hl_trend.backtest import buy_and_hold
from hl_trend.backtest import prepare
from hl_trend.config import RunConfig
from hl_trend.metrics import bootstrap_mean_ci
from hl_trend.metrics import daily_returns
from hl_trend.metrics import prob_sharpe_positive
from hl_trend.metrics import summarize
from hl_trend.walkforward import sensitivity
from hl_trend.walkforward import walk_forward


def _fmt(v, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{100 * v:.1f}%" if pct else f"{v:.2f}"


def write_report(data: dict[str, pd.DataFrame], cfg: RunConfig, out: Path, train_m: int, test_m: int) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    folds, oos, trades = walk_forward(data, cfg, train_m, test_m)
    stats = summarize(oos, trades)
    feats = prepare(data, cfg)
    bh = buy_and_hold(feats, cfg, oos.index[0], oos.index[-1]) if not oos.empty else pd.Series(dtype=float)
    bh_stats = summarize(bh)
    psr = prob_sharpe_positive(daily_returns(oos)) if not oos.empty else float("nan")
    ci = bootstrap_mean_ci(trades["net"].to_numpy()) if not trades.empty else (float("nan"), float("nan"))
    sens = sensitivity(data, cfg, oos.index[0] if not oos.empty else None)

    oos.to_csv(out / "wf_oos_equity.csv")
    trades.to_csv(out / "wf_oos_trades.csv", index=False)
    sens.to_csv(out / "sensitivity.csv", index=False)
    fold_rows = [
        {
            "train": f"{f.train_start.date()}..{f.train_end.date()}",
            "test_to": str(f.test_end.date()),
            "entry_lookback": f.params.entry_lookback,
            "stop_atr": f.params.stop_atr,
            "trend_ema": f.params.trend_ema,
            "train_sharpe": f.train_stats.get("sharpe"),
            "test_sharpe": f.test_stats.get("sharpe"),
            "test_return": f.test_stats.get("total_return"),
            "test_trades": f.test_stats.get("trades"),
        }
        for f in folds
    ]
    pd.DataFrame(fold_rows).to_csv(out / "wf_folds.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps({"oos": stats, "buy_and_hold": bh_stats, "psr": psr, "trade_mean_ci95": ci}, indent=2, default=str),
    )

    per_coin = ""
    if not trades.empty:
        g = trades.groupby("coin").agg(trades=("net", "size"), net=("net", "sum"), win_rate=("net", lambda s: (s > 0).mean()))
        per_coin = g.to_string()
        side = trades.groupby("side").agg(trades=("net", "size"), net=("net", "sum"))
        per_coin += "\n\nBy side (1 = long, -1 = short):\n\n" + side.to_string()

    lines = [
        "# Walk-forward report: HL trend (Donchian breakout + EMA filter + ATR chandelier stop)",
        "",
        f"Out-of-sample period: {stats.get('start')} to {stats.get('end')}, {len(folds)} folds "
        f"(train {train_m} months, test {test_m} months). Starting equity ${cfg.risk.starting_equity:,.0f}.",
        "",
        "| Metric | Strategy (OOS) | Buy & hold 1x equal weight |",
        "|---|---|---|",
        f"| Total return | {_fmt(stats.get('total_return'), True)} | {_fmt(bh_stats.get('total_return'), True)} |",
        f"| CAGR | {_fmt(stats.get('cagr'), True)} | {_fmt(bh_stats.get('cagr'), True)} |",
        f"| Sharpe (daily, 365) | {_fmt(stats.get('sharpe'))} | {_fmt(bh_stats.get('sharpe'))} |",
        f"| Sortino | {_fmt(stats.get('sortino'))} | {_fmt(bh_stats.get('sortino'))} |",
        f"| Max drawdown | {_fmt(stats.get('max_drawdown'), True)} | {_fmt(bh_stats.get('max_drawdown'), True)} |",
        f"| Trades | {stats.get('trades', 0)} | |",
        f"| Win rate | {_fmt(stats.get('win_rate'), True)} | |",
        f"| Profit factor | {_fmt(stats.get('profit_factor'))} | |",
        f"| Avg trade (USD) | {_fmt(stats.get('expectancy_usd'))} | |",
        f"| Avg R multiple | {_fmt(stats.get('avg_r'))} | |",
        f"| Worst trade (% equity) | {_fmt(stats.get('worst_trade_pct_equity'), True)} | |",
        f"| Fees paid (USD) | {_fmt(stats.get('fees_paid'))} | |",
        f"| Funding paid (USD) | {_fmt(stats.get('funding_paid'))} | |",
        f"| Avg hold (days) | {_fmt(stats.get('avg_hold_days'))} | |",
        "",
        f"Probabilistic Sharpe (P[true Sharpe > 0]): {_fmt(psr, True)}. "
        f"95% bootstrap CI of mean trade P&L: ${_fmt(ci[0])} to ${_fmt(ci[1])}.",
        "",
        "## Folds",
        "",
        pd.DataFrame(fold_rows).to_string(index=False),
        "",
        "## Per coin",
        "",
        per_coin,
        "",
        "## Parameter sensitivity (full OOS period, every grid point)",
        "",
        sens.sort_values("sharpe", ascending=False).to_string(index=False),
        "",
    ]
    path = out / "walkforward_report.md"
    path.write_text("\n".join(lines))
    return path
