"""
Command line entry point.

    python -m hl_trend.cli fetch        # download/cache candles + funding
    python -m hl_trend.cli backtest     # full-period backtest with default params
    python -m hl_trend.cli walkforward  # walk-forward validation + report
    python -m hl_trend.cli verify-ledger PATH
    python -m hl_trend.cli paper --mode dry|testnet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from hl_trend.config import RunConfig


HERE = Path(__file__).resolve().parent.parent
DEFAULT_DATA = HERE / "data"
DEFAULT_REPORTS = HERE / "reports"


def _load(args: argparse.Namespace, cfg: RunConfig, refresh: bool = False) -> dict[str, pd.DataFrame]:
    from hl_trend.data import load_or_fetch

    return {
        coin: load_or_fetch(
            coin,
            cfg.params.bar_interval,
            args.start,
            args.end,
            Path(args.data_dir),
            long_history=not args.hl_only,
            refresh=refresh,
        )
        for coin in cfg.coins
    }


def cmd_fetch(args: argparse.Namespace) -> int:
    cfg = RunConfig()
    data = _load(args, cfg, refresh=True)
    for coin, df in data.items():
        by_src = df["source"].value_counts().to_dict()
        print(f"{coin}: {len(df)} bars {df.index[0]} -> {df.index[-1]} {by_src}; funding known {df['funding'].notna().mean():.0%}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from hl_trend.backtest import buy_and_hold
    from hl_trend.backtest import prepare
    from hl_trend.backtest import run_backtest
    from hl_trend.metrics import summarize

    cfg = RunConfig()
    data = _load(args, cfg)
    feats = prepare(data, cfg)
    res = run_backtest(feats, cfg)
    tf = res.trades_frame()
    stats = summarize(res.equity, tf)
    bh = summarize(buy_and_hold(feats, cfg, res.equity.index[0]))
    out = Path(args.reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    tf.to_csv(out / "backtest_trades.csv", index=False)
    res.equity.to_csv(out / "backtest_equity.csv")
    print(json.dumps({"strategy": stats, "buy_and_hold": bh, "halted": res.halted, "rejected": res.rejected}, indent=2, default=str))
    return 0


def cmd_walkforward(args: argparse.Namespace) -> int:
    from hl_trend.report import write_report

    cfg = RunConfig()
    data = _load(args, cfg)
    path = write_report(data, cfg, Path(args.reports_dir), args.train_months, args.test_months)
    print(f"report written to {path}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from hl_trend.ledger import verify_chain

    ok, n, msg = verify_chain(Path(args.path))
    print(msg)
    return 0 if ok else 1


def cmd_paper(args: argparse.Namespace) -> int:
    from hl_trend.paper import run_paper

    return run_paper(args.mode, Path(args.state_dir), once=args.once)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="hl_trend")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--start", default="2020-01-01")
        p.add_argument("--end", default=None)
        p.add_argument("--data-dir", default=str(DEFAULT_DATA))
        p.add_argument("--reports-dir", default=str(DEFAULT_REPORTS))
        p.add_argument("--hl-only", action="store_true", help="skip the Binance long-history archive")

    p = sub.add_parser("fetch")
    data_args(p)
    p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("backtest")
    data_args(p)
    p.set_defaults(fn=cmd_backtest)
    p = sub.add_parser("walkforward")
    data_args(p)
    p.add_argument("--train-months", type=int, default=24)
    p.add_argument("--test-months", type=int, default=6)
    p.set_defaults(fn=cmd_walkforward)
    p = sub.add_parser("verify-ledger")
    p.add_argument("path")
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("paper")
    p.add_argument("--mode", choices=["dry", "testnet"], default="dry")
    p.add_argument("--state-dir", default=str(HERE / "paper_state"))
    p.add_argument("--once", action="store_true", help="process one bar and exit (for cron/tests)")
    p.set_defaults(fn=cmd_paper)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
