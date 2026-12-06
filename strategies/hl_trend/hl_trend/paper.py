"""
Paper-trading runner. Runs the SAME signal, sizing and kill-switch code as the
backtest, one closed bar at a time, and writes every decision, order, fill and
funding estimate to the hash-chained ledger.

Modes
-----
dry      Read-only Hyperliquid MAINNET market data, simulated fills at the
         live mid plus the backtest's slippage + fees. No keys, no orders.
         This is the closest thing to "what would really have happened".
testnet  Real orders on Hyperliquid TESTNET via hyperliquid-python-sdk.
         Needs env vars HL_TESTNET_PRIVATE_KEY (an API/agent wallet key) and
         HL_TESTNET_ACCOUNT_ADDRESS. Stops rest on the exchange as reduce-only
         stop-market trigger orders.

There is NO mainnet execution mode. Going live is a separate, deliberate change
after a paper track record exists (see README, "Go-live ladder").

Safety
------
* Kill switch: daily loss halt, max-drawdown halt (sticky), per-trade max loss,
  and a manual KILL file in the state directory.
* Testnet: positions are reconciled with the exchange every cycle; any mismatch
  trips the kill switch rather than guessing.
* State is persisted after every change so a crash/restart resumes cleanly.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import asdict
from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
from pathlib import Path

import pandas as pd

from hl_trend.config import RunConfig
from hl_trend.data import HL_INFO_URL
from hl_trend.data import INTERVAL_MS
from hl_trend.data import _request
from hl_trend.ledger import Ledger
from hl_trend.risk import KillSwitch
from hl_trend.risk import size_position
from hl_trend.signals import compute_features
from hl_trend.signals import trail_stop


log = logging.getLogger(__name__)

TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"
TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"
POLL_SECONDS = 30
HISTORY_BARS = 2600  # >= 1 year of 4h bars for the volatility regime, plus warmup


@dataclass
class PaperPosition:
    coin: str
    side: int
    qty: float
    entry_px: float
    entry_time: str
    stop: float
    extreme: float
    risk_usd: float
    equity_at_entry: float
    leverage: float
    stop_oid: int | None = None


# --------------------------------------------------------------------------- market data


def fetch_recent(coin: str, interval: str, info_url: str) -> pd.DataFrame:
    step = INTERVAL_MS[interval]
    end = int(time.time() * 1000)
    start = end - HISTORY_BARS * step
    body = _request(
        info_url,
        {"type": "candleSnapshot", "req": {"coin": coin, "interval": interval, "startTime": start, "endTime": end}},
    )
    rows = json.loads(body or b"[]")
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"no candles for {coin}")
    df["ts"] = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df = df.set_index("ts")[["open", "high", "low", "close", "volume"]].astype(float)
    # Drop the bar that is still forming: only closed bars may drive decisions.
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index + pd.Timedelta(milliseconds=step) <= now]
    df["funding"] = float("nan")
    return df


def fetch_mids(info_url: str) -> dict[str, float]:
    body = _request(info_url, {"type": "allMids"})
    return {k: float(v) for k, v in json.loads(body or b"{}").items()}


# --------------------------------------------------------------------------- brokers


class SimBroker:
    """
    Simulated fills at the live mid with the backtest cost model.
    """

    def __init__(self, cfg: RunConfig, cash: float) -> None:
        self.cfg = cfg
        self.cash = cash
        self.info_url = HL_INFO_URL  # mainnet market data, read-only

    def _px(self, coin: str, side: int, mid: float, is_stop: bool) -> float:
        slip = self.cfg.costs.slippage(coin) + (self.cfg.costs.stop_extra_slippage_bps / 10_000 if is_stop else 0)
        return mid * (1 + side * slip)

    def open(
        self, coin: str, side: int, qty: float, mid: float, stop: float, leverage: float = 1.0,
    ) -> tuple[float, float, int | None]:
        px = self._px(coin, side, mid, False)
        fee = self.cfg.costs.taker_fee * qty * px
        self.cash -= fee
        return px, fee, None

    def close(self, pos: PaperPosition, mid: float, is_stop: bool) -> tuple[float, float]:
        px = self._px(pos.coin, -pos.side, mid, is_stop)
        fee = self.cfg.costs.taker_fee * pos.qty * px
        self.cash += pos.side * pos.qty * (px - pos.entry_px) - fee
        return px, fee

    def move_stop(self, pos: PaperPosition, stop: float) -> int | None:
        return None

    def equity(self, positions: dict[str, PaperPosition], mids: dict[str, float]) -> float:
        return self.cash + sum(p.side * p.qty * (mids.get(c, p.entry_px) - p.entry_px) for c, p in positions.items())

    def exchange_positions(self) -> dict[str, float] | None:
        return None


class TestnetBroker:
    """
    Real orders on Hyperliquid testnet. Refuses to construct for any other URL.
    """

    def __init__(self, cfg: RunConfig) -> None:
        try:
            import eth_account
            from hyperliquid.exchange import Exchange
            from hyperliquid.info import Info
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise SystemExit("testnet mode needs: pip install hyperliquid-python-sdk") from exc
        key = os.environ.get("HL_TESTNET_PRIVATE_KEY")
        self.address = os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS")
        if not key or not self.address:
            raise SystemExit("set HL_TESTNET_PRIVATE_KEY and HL_TESTNET_ACCOUNT_ADDRESS")
        self.cfg = cfg
        self.info_url = TESTNET_INFO_URL
        assert "testnet" in TESTNET_API_URL, "refusing to trade anywhere but testnet"
        self.info = Info(TESTNET_API_URL, skip_ws=True)
        self.exchange = Exchange(eth_account.Account.from_key(key), TESTNET_API_URL, account_address=self.address)
        meta = self.info.meta()
        self.sz_decimals = {a["name"]: int(a["szDecimals"]) for a in meta["universe"]}

    def _round_sz(self, coin: str, qty: float) -> float:
        d = self.sz_decimals[coin]
        return math.floor(qty * 10**d) / 10**d

    def _round_px(self, coin: str, px: float) -> float:
        # Perps: at most 5 significant figures and (6 - szDecimals) decimals.
        decimals = max(0, 6 - self.sz_decimals[coin])
        sig = float(f"{px:.5g}")
        return round(sig, decimals)

    @staticmethod
    def _check(resp: dict, what: str) -> dict:
        if not isinstance(resp, dict) or resp.get("status") != "ok":
            raise RuntimeError(f"{what} failed: {resp}")
        statuses = resp["response"]["data"].get("statuses", [])
        for st in statuses:
            if isinstance(st, dict) and "error" in st:
                raise RuntimeError(f"{what} rejected: {st['error']}")
        return resp

    def open(
        self, coin: str, side: int, qty: float, mid: float, stop: float, leverage: float = 1.0,
    ) -> tuple[float, float, int | None]:
        sz = self._round_sz(coin, qty)
        if sz <= 0:
            raise RuntimeError("size rounds to zero")
        self._check(self.exchange.update_leverage(max(1, int(leverage)), coin, is_cross=True), "update_leverage")
        resp = self._check(self.exchange.market_open(coin, side > 0, sz, None, 0.01), "market_open")
        filled = resp["response"]["data"]["statuses"][0].get("filled", {})
        px = float(filled.get("avgPx", mid))
        oid = self._place_stop(coin, side, sz, stop)
        return px, self.cfg.costs.taker_fee * sz * px, oid

    def _place_stop(self, coin: str, side: int, sz: float, stop: float) -> int | None:
        trig = self._round_px(coin, stop)
        resp = self._check(
            self.exchange.order(
                coin, side < 0, sz, trig,
                {"trigger": {"triggerPx": trig, "isMarket": True, "tpsl": "sl"}},
                reduce_only=True,
            ),
            "stop order",
        )
        st = resp["response"]["data"]["statuses"][0]
        return int(st["resting"]["oid"]) if isinstance(st, dict) and "resting" in st else None

    def move_stop(self, pos: PaperPosition, stop: float) -> int | None:
        if pos.stop_oid is not None:
            self.exchange.cancel(pos.coin, pos.stop_oid)
        return self._place_stop(pos.coin, pos.side, pos.qty, stop)

    def close(self, pos: PaperPosition, mid: float, is_stop: bool) -> tuple[float, float]:
        if pos.stop_oid is not None:
            self.exchange.cancel(pos.coin, pos.stop_oid)
        resp = self._check(self.exchange.market_close(pos.coin, None, None, 0.01), "market_close")
        filled = resp["response"]["data"]["statuses"][0].get("filled", {})
        px = float(filled.get("avgPx", mid))
        return px, self.cfg.costs.taker_fee * pos.qty * px

    def equity(self, positions: dict[str, PaperPosition], mids: dict[str, float]) -> float:
        return float(self.info.user_state(self.address)["marginSummary"]["accountValue"])

    def exchange_positions(self) -> dict[str, float]:
        state = self.info.user_state(self.address)
        return {p["position"]["coin"]: float(p["position"]["szi"]) for p in state.get("assetPositions", [])}


# --------------------------------------------------------------------------- runner


class PaperRunner:
    def __init__(self, mode: str, state_dir: Path, cfg: RunConfig | None = None) -> None:
        self.cfg = cfg or RunConfig()
        self.mode = mode
        self.state_dir = state_dir
        state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = state_dir / f"state_{mode}.json"
        self.kill_file = state_dir / "KILL"
        self.ledger = Ledger(state_dir / f"ledger_{mode}.jsonl")
        self.kill = KillSwitch(self.cfg.risk, self.kill_file)
        self.positions: dict[str, PaperPosition] = {}
        self.last_bar: dict[str, str] = {}
        cash = self.cfg.risk.starting_equity
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text())
            cash = st["cash"]
            self.positions = {c: PaperPosition(**p) for c, p in st["positions"].items()}
            self.last_bar = st["last_bar"]
            self.kill.peak = st["peak"]
            self.kill.tripped = st["tripped"]
            self.kill.trip_reason = st["trip_reason"]
        self.broker = SimBroker(self.cfg, cash) if mode == "dry" else TestnetBroker(self.cfg)
        if not self.state_path.exists():
            self.ledger.append("session_start", {"mode": mode, "config": self.cfg.to_dict()})
        else:
            self.ledger.append("session_resume", {"mode": mode, "positions": list(self.positions)})

    def save(self) -> None:
        st = {
            "cash": getattr(self.broker, "cash", 0.0),
            "positions": {c: asdict(p) for c, p in self.positions.items()},
            "last_bar": self.last_bar,
            "peak": self.kill.peak,
            "tripped": self.kill.tripped,
            "trip_reason": self.kill.trip_reason,
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2))
        tmp.replace(self.state_path)

    # -- helpers

    def _close(self, pos: PaperPosition, mid: float, reason: str, is_stop: bool = False) -> None:
        px, fee = self.broker.close(pos, mid, is_stop)
        pnl = pos.side * pos.qty * (px - pos.entry_px)
        self.ledger.append("fill", {
            "coin": pos.coin, "action": "close", "side": -pos.side, "qty": pos.qty, "px": px,
            "fee": fee, "pnl_gross": pnl, "r_multiple": (pnl - fee) / pos.risk_usd if pos.risk_usd else 0, "reason": reason,
        })
        del self.positions[pos.coin]
        self.save()

    def _reconcile(self) -> None:
        ex = self.broker.exchange_positions()
        if ex is None:
            return
        mine = {c: p.side * p.qty for c, p in self.positions.items()}
        coins = set(ex) | set(mine)
        bad = {c: (mine.get(c, 0.0), ex.get(c, 0.0)) for c in coins if abs(mine.get(c, 0.0) - ex.get(c, 0.0)) > 1e-9}
        if bad:
            # Positions closed by the exchange-side stop are expected: drop them from our book.
            for c, (m, e) in list(bad.items()):
                if e == 0.0 and c in self.positions:
                    self.ledger.append("fill", {"coin": c, "action": "close", "reason": "exchange_stop", "qty": abs(m)})
                    del self.positions[c]
                    bad.pop(c)
            if bad:
                self.ledger.append("reconcile_mismatch", {"diff": bad})
                self.kill._trip(f"position mismatch with exchange: {bad}")
            self.save()

    # -- one polling cycle

    def cycle(self) -> None:
        info_url = self.broker.info_url
        mids = fetch_mids(info_url)
        self._reconcile()

        # Intrabar stop checks (sim only; testnet stops rest on the exchange).
        if isinstance(self.broker, SimBroker):
            for coin, pos in list(self.positions.items()):
                mid = mids.get(coin)
                if mid is None:
                    continue
                if (pos.side > 0 and mid <= pos.stop) or (pos.side < 0 and mid >= pos.stop):
                    self._close(pos, mid, "stop", is_stop=True)

        equity = self.broker.equity(self.positions, mids)
        self.kill.update(datetime.now(UTC).date(), equity)
        if self.kill.tripped:
            for pos in list(self.positions.values()):
                self._close(pos, mids.get(pos.coin, pos.entry_px), "kill_switch")
            self.save()
            return

        p = self.cfg.params
        for coin in self.cfg.coins:
            df = fetch_recent(coin, p.bar_interval, info_url)
            last_ts = str(df.index[-1])
            if self.last_bar.get(coin) == last_ts:
                continue
            feats = compute_features(df, p)
            bar = feats.iloc[-1]
            self.last_bar[coin] = last_ts
            mid = mids.get(coin, float(bar["close"]))
            pos = self.positions.get(coin)
            self.ledger.append("bar", {
                "coin": coin, "ts": last_ts, "close": float(bar["close"]), "signal": int(bar["signal"]),
                "atr": float(bar["atr"]), "vol_pctile": float(bar["vol_pctile"]), "equity": equity,
            })
            if pos is not None:
                loss = -pos.side * pos.qty * (mid - pos.entry_px)
                if self.kill.must_force_close(loss, pos.equity_at_entry):
                    self._close(pos, mid, "max_loss_per_trade")
                    continue
                if (pos.side > 0 and bar["exit_long"]) or (pos.side < 0 and bar["exit_short"]):
                    self._close(pos, mid, "exit_channel")
                    continue
                pos.extreme = max(pos.extreme, bar["high"]) if pos.side > 0 else min(pos.extreme, bar["low"])
                new_stop = trail_stop(pos.side, pos.stop, pos.extreme, float(bar["atr"]), p.stop_atr)
                if new_stop != pos.stop:
                    pos.stop_oid = self.broker.move_stop(pos, new_stop)
                    self.ledger.append("stop_moved", {"coin": coin, "from": pos.stop, "to": new_stop})
                    pos.stop = new_stop
                self.save()
                continue
            side = int(bar["signal"])
            if side == 0:
                self.save()
                continue
            ok, why = self.kill.can_open(equity)
            if not ok:
                self.ledger.append("entry_blocked", {"coin": coin, "side": side, "reason": why})
                continue
            stop = mid - side * p.stop_atr * float(bar["atr"])
            open_notional = sum(pp.qty * mids.get(c, pp.entry_px) for c, pp in self.positions.items())
            open_risk = sum(pp.risk_usd for pp in self.positions.values())
            dec = size_position(
                coin, side, mid, stop, float(bar["atr"]), float(bar["vol_pctile"]), equity,
                open_notional, open_risk, len(self.positions), self.cfg.risk,
            )
            self.ledger.append("decision", {"coin": coin, "side": side, "mid": mid, "stop": stop, **asdict(dec)})
            if not dec.ok:
                continue
            px, fee, oid = self.broker.open(coin, side, dec.qty, mid, stop, dec.leverage)
            self.positions[coin] = PaperPosition(
                coin=coin, side=side, qty=dec.qty, entry_px=px, entry_time=datetime.now(UTC).isoformat(),
                stop=stop, extreme=px, risk_usd=dec.risk_usd, equity_at_entry=equity, leverage=dec.leverage,
                stop_oid=oid,
            )
            self.ledger.append("fill", {
                "coin": coin, "action": "open", "side": side, "qty": dec.qty, "px": px, "fee": fee,
                "stop": stop, "leverage": dec.leverage, "margin": dec.margin, "liq_price": dec.liq_price,
            })
            self.save()
        self.save()


def run_paper(mode: str, state_dir: Path, once: bool = False) -> int:
    runner = PaperRunner(mode, state_dir)
    log.info("paper runner started in %s mode; touch %s to stop trading", mode, runner.kill_file)
    while True:
        try:
            runner.cycle()
        except Exception as exc:  # keep running; every error is logged and recorded
            log.exception("cycle failed")
            try:
                runner.ledger.append("error", {"error": repr(exc)})
            except Exception:
                log.exception("ledger write failed")
        if once:
            return 0
        time.sleep(POLL_SECONDS)
