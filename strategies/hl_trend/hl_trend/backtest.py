"""
Bar-by-bar portfolio backtester for several coins sharing one cross-margin account.

Timing (no lookahead):
  * Signals and sizing use bar t's CLOSE; orders fill at bar t+1's OPEN.
  * Stops are resting orders: checked against bar t+1's high/low. A gap
    through the stop fills at the open (worse), not at the stop.
  * If a stop and an exit signal both apply, the stop (intrabar) wins.
Costs: taker fee + per-coin slippage on every fill, extra slippage on stops,
funding accrued every bar from the data (pessimistic fallback when missing).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from dataclasses import field

import numpy as np
import pandas as pd

from hl_trend.config import RunConfig
from hl_trend.risk import KillSwitch
from hl_trend.risk import size_position
from hl_trend.signals import compute_features
from hl_trend.signals import trail_stop


log = logging.getLogger(__name__)


@dataclass
class Position:
    coin: str
    side: int
    qty: float
    entry_px: float
    entry_time: pd.Timestamp
    stop: float
    extreme: float
    risk_usd: float
    equity_at_entry: float
    leverage: float
    margin: float
    regime: str
    fees: float = 0.0
    funding: float = 0.0

    def unrealized(self, px: float) -> float:
        return self.side * self.qty * (px - self.entry_px)


@dataclass
class Trade:
    coin: str
    side: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_px: float
    exit_px: float
    qty: float
    gross: float
    fees: float
    funding: float
    net: float
    r_multiple: float
    reason: str
    leverage: float
    margin: float
    regime: str
    pct_of_equity: float


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: list[Trade]
    halted: str = ""
    rejected: dict[str, int] = field(default_factory=dict)

    def trades_frame(self) -> pd.DataFrame:
        return pd.DataFrame([t.__dict__ for t in self.trades])


@dataclass
class _Pending:
    action: str  # "open" | "close"
    side: int = 0
    stop: float = 0.0
    reason: str = ""
    atr: float = 0.0
    vol_pctile: float = float("nan")


def prepare(data: dict[str, pd.DataFrame], cfg: RunConfig) -> dict[str, pd.DataFrame]:
    return {coin: compute_features(df, cfg.params) for coin, df in data.items()}


def run_backtest(
    features: dict[str, pd.DataFrame],
    cfg: RunConfig,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> BacktestResult:
    """
    ``features`` must come from :func:`prepare` over the FULL history so
    indicators are warm at ``start``; trading happens only inside [start, end).
    """
    p, costs, limits = cfg.params, cfg.costs, cfg.risk
    index = sorted(set().union(*[f.index for f in features.values()]))
    index = pd.DatetimeIndex(index)
    if start is not None:
        index = index[index >= start]
    if end is not None:
        index = index[index < end]

    frames = {c: f.reindex(index) for c, f in features.items()}
    hours_per_bar = (index[1] - index[0]).total_seconds() / 3600 if len(index) > 1 else 4.0

    cash = limits.starting_equity
    positions: dict[str, Position] = {}
    pending: dict[str, _Pending] = {}
    trades: list[Trade] = []
    equity_curve = np.empty(len(index))
    kill = KillSwitch(limits)
    rejected: dict[str, int] = {}
    last_close: dict[str, float] = {}

    def fill_price(coin: str, side: int, ref: float, is_stop: bool) -> float:
        slip = costs.slippage(coin) + (costs.stop_extra_slippage_bps / 10_000 if is_stop else 0.0)
        return ref * (1 + side * slip)  # buys pay up, sells receive less

    def close_position(pos: Position, px_ref: float, ts: pd.Timestamp, reason: str, is_stop: bool) -> None:
        nonlocal cash
        px = fill_price(pos.coin, -pos.side, px_ref, is_stop)
        fee = costs.taker_fee * pos.qty * px
        gross = pos.unrealized(px)
        pos.fees += fee
        cash += gross - fee
        net = gross - pos.fees - pos.funding
        trades.append(
            Trade(
                coin=pos.coin,
                side=pos.side,
                entry_time=pos.entry_time,
                exit_time=ts,
                entry_px=pos.entry_px,
                exit_px=px,
                qty=pos.qty,
                gross=gross,
                fees=pos.fees,
                funding=pos.funding,
                net=net,
                r_multiple=net / pos.risk_usd if pos.risk_usd else 0.0,
                reason=reason,
                leverage=pos.leverage,
                margin=pos.margin,
                regime=pos.regime,
                pct_of_equity=net / pos.equity_at_entry,
            ),
        )
        del positions[pos.coin]

    def equity_at(prices: dict[str, float]) -> float:
        return cash + sum(pos.unrealized(prices.get(c, pos.entry_px)) for c, pos in positions.items())

    for i, ts in enumerate(index):
        bars = {c: f.iloc[i] for c, f in frames.items()}

        # 1) Fills at the open from orders decided on the previous close.
        for coin, order in list(pending.items()):
            bar = bars[coin]
            if math.isnan(bar["open"]):
                continue  # no bar (gap): order waits for the next real bar
            del pending[coin]
            if order.action == "close" and coin in positions:
                close_position(positions[coin], bar["open"], ts, order.reason, is_stop=False)
            elif order.action == "open" and coin not in positions:
                eq = equity_at(last_close | {c: b["open"] for c, b in bars.items() if not math.isnan(b["open"])})
                ok, why = kill.can_open(eq)
                if not ok:
                    rejected[why] = rejected.get(why, 0) + 1
                    continue
                px = fill_price(coin, order.side, bar["open"], is_stop=False)
                stop = px - order.side * p.stop_atr * order.atr
                open_notional = sum(pp.qty * last_close.get(c, pp.entry_px) for c, pp in positions.items())
                open_risk = sum(pp.risk_usd for pp in positions.values())
                dec = size_position(
                    coin, order.side, px, stop, order.atr, order.vol_pctile, eq,
                    open_notional, open_risk, len(positions), limits,
                )
                if not dec.ok:
                    rejected[dec.reason] = rejected.get(dec.reason, 0) + 1
                    continue
                fee = costs.taker_fee * dec.notional
                cash -= fee
                positions[coin] = Position(
                    coin=coin, side=order.side, qty=dec.qty, entry_px=px, entry_time=ts, stop=stop,
                    extreme=px, risk_usd=dec.risk_usd, equity_at_entry=eq, leverage=dec.leverage,
                    margin=dec.margin, regime=dec.regime, fees=fee,
                )

        # 2) Intrabar: stops, then funding.
        for coin, pos in list(positions.items()):
            bar = bars[coin]
            if math.isnan(bar["open"]):
                continue
            hit = (pos.side > 0 and bar["low"] <= pos.stop) or (pos.side < 0 and bar["high"] >= pos.stop)
            if hit:
                gapped = (pos.side > 0 and bar["open"] <= pos.stop) or (pos.side < 0 and bar["open"] >= pos.stop)
                ref = bar["open"] if gapped else pos.stop
                close_position(pos, ref, ts, "stop_gap" if gapped else "stop", is_stop=True)
                continue
            rate = bar["funding"]
            if rate is None or math.isnan(rate):
                rate = costs.fallback_funding_per_hour * hours_per_bar if pos.side > 0 else 0.0
            pay = pos.side * pos.qty * bar["open"] * rate
            pos.funding += pay
            cash -= pay

        # 3) Close: mark to market, kill switch, trail stops, new signals.
        for coin, bar in bars.items():
            if not math.isnan(bar["close"]):
                last_close[coin] = bar["close"]
        eq = equity_at(last_close)
        equity_curve[i] = eq
        kill.update(ts.date(), eq)

        if kill.tripped:
            for coin in positions:
                pending[coin] = _Pending("close", reason="kill_switch")
            continue

        for coin, bar in bars.items():
            if math.isnan(bar["close"]) or coin in pending:
                continue
            pos = positions.get(coin)
            if pos is not None:
                # Per-trade hard cap (normally the stop fires first; this catches gaps/slippage drift).
                if kill.must_force_close(-pos.unrealized(bar["close"]) + pos.fees + pos.funding, pos.equity_at_entry):
                    pending[coin] = _Pending("close", reason="max_loss_per_trade")
                    continue
                if pos.side > 0 and bar["exit_long"]:
                    pending[coin] = _Pending("close", reason="exit_channel")
                    continue
                if pos.side < 0 and bar["exit_short"]:
                    pending[coin] = _Pending("close", reason="exit_channel")
                    continue
                pos.extreme = max(pos.extreme, bar["high"]) if pos.side > 0 else min(pos.extreme, bar["low"])
                pos.stop = trail_stop(pos.side, pos.stop, pos.extreme, bar["atr"], p.stop_atr)
            elif bar["signal"] != 0 and not math.isnan(bar["atr"]):
                pending[coin] = _Pending(
                    "open", side=int(bar["signal"]), atr=float(bar["atr"]), vol_pctile=float(bar["vol_pctile"]),
                )

    # Mark open positions to the last close and record them as closed at end of test.
    if len(index):
        for coin, pos in list(positions.items()):
            close_position(pos, last_close.get(coin, pos.entry_px), index[-1], "end_of_test", is_stop=False)
        equity_curve[-1] = cash

    return BacktestResult(
        equity=pd.Series(equity_curve, index=index, name="equity"),
        trades=trades,
        halted=kill.trip_reason,
        rejected=rejected,
    )


def buy_and_hold(features: dict[str, pd.DataFrame], cfg: RunConfig, start=None, end=None) -> pd.Series:
    """
    Equal-weight 1x long benchmark with the same funding and one round trip of costs.
    """
    curves = []
    for coin, f in features.items():
        f = f.loc[(f.index >= start) if start is not None else slice(None)]
        if end is not None:
            f = f.loc[f.index < end]
        if f.empty:
            continue
        rets = f["close"].pct_change().fillna(0.0)
        hours = (f.index[1] - f.index[0]).total_seconds() / 3600 if len(f) > 1 else 4.0
        fund = f["funding"].fillna(cfg.costs.fallback_funding_per_hour * hours)
        rets = rets - fund
        curve = (1 + rets).cumprod()
        curve *= 1 - 2 * (cfg.costs.taker_fee + cfg.costs.slippage(coin))
        curves.append(curve.rename(coin))
    if not curves:
        return pd.Series(dtype=float)
    combined = pd.concat(curves, axis=1).ffill().mean(axis=1)
    return combined * cfg.risk.starting_equity
