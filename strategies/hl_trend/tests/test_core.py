from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_trend.backtest import prepare
from hl_trend.backtest import run_backtest
from hl_trend.config import CostModel
from hl_trend.config import RiskLimits
from hl_trend.config import RunConfig
from hl_trend.config import StrategyParams
from hl_trend.data import attach_funding
from hl_trend.data import validate
from hl_trend.indicators import donchian_prior
from hl_trend.ledger import Ledger
from hl_trend.ledger import LedgerError
from hl_trend.ledger import verify_chain
from hl_trend.metrics import max_drawdown
from hl_trend.risk import KillSwitch
from hl_trend.risk import isolated_liq_price
from hl_trend.risk import size_position
from hl_trend.risk import vol_regime
from hl_trend.signals import trail_stop


SMALL = StrategyParams(entry_lookback=10, exit_lookback=5, trend_ema=20, atr_len=5, stop_atr=2.0)


def make_bars(closes: list[float] | np.ndarray, start: str = "2024-01-01", spread: float = 0.002, funding: float = 0.0) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    idx = pd.date_range(start, periods=len(closes), freq="4h", tz="UTC")
    opens = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) * (1 + spread),
            "low": np.minimum(opens, closes) * (1 - spread),
            "close": closes,
            "volume": 1.0,
            "funding": funding,
            "source": "test",
        },
        index=idx,
    )


def random_walk(n: int, seed: int, drift: float = 0.0, p0: float = 100.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return p0 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))


# --------------------------------------------------------------------------- indicators / signals


def test_donchian_excludes_current_bar():
    df = make_bars([1, 2, 3, 4, 10])
    upper, _ = donchian_prior(df, 3)
    # Upper at the last bar = max high of the three bars before it, not including the 10.
    assert upper.iloc[-1] == pytest.approx(df["high"].iloc[1:4].max())
    assert upper.iloc[-1] < df["high"].iloc[-1]


def test_trailing_stop_never_loosens():
    assert trail_stop(1, 95.0, 100.0, 10.0, 2.0) == 95.0  # 100-20=80 would loosen
    assert trail_stop(1, 95.0, 120.0, 5.0, 2.0) == 110.0
    assert trail_stop(-1, 105.0, 100.0, 10.0, 2.0) == 105.0
    assert trail_stop(-1, 105.0, 80.0, 5.0, 2.0) == 90.0


def test_no_lookahead_future_data_does_not_change_past_trades():
    closes = random_walk(1500, seed=3, drift=0.0005)
    cfg = RunConfig(coins=("BTC",), params=SMALL)
    full = make_bars(closes)
    cut = 1000
    altered = full.copy()
    altered.iloc[cut:, :4] *= 3.0  # wildly different future
    end = full.index[cut - 50]
    a = run_backtest(prepare({"BTC": full}, cfg), cfg, end=end).trades_frame()
    b = run_backtest(prepare({"BTC": altered}, cfg), cfg, end=end).trades_frame()
    pd.testing.assert_frame_equal(a, b)


# --------------------------------------------------------------------------- backtest mechanics


def test_trend_up_makes_money_and_costs_reduce_it():
    closes = np.r_[np.full(60, 100.0), np.linspace(100, 200, 300)]
    cfg = RunConfig(coins=("BTC",), params=SMALL)
    free = replace(cfg, costs=CostModel(taker_fee=0.0, slippage_bps={}, default_slippage_bps=0.0, stop_extra_slippage_bps=0.0))
    paid = run_backtest(prepare({"BTC": make_bars(closes)}, cfg), cfg)
    nofee = run_backtest(prepare({"BTC": make_bars(closes)}, free), free)
    assert paid.equity.iloc[-1] > cfg.risk.starting_equity
    assert nofee.equity.iloc[-1] > paid.equity.iloc[-1]
    assert paid.trades_frame()["fees"].sum() > 0


def test_gap_through_stop_fills_at_open_not_stop():
    closes = list(np.r_[np.full(40, 100.0), np.linspace(100, 130, 40)])
    df = make_bars(closes + [130.0])
    # Next bar gaps far below any stop.
    gap = df.index[-1] + pd.Timedelta(hours=4)
    df.loc[gap] = {"open": 80.0, "high": 81.0, "low": 79.0, "close": 80.0, "volume": 1.0, "funding": 0.0, "source": "test"}
    cfg = RunConfig(coins=("BTC",), params=replace(SMALL, allow_short=False))
    tf = run_backtest(prepare({"BTC": df}, cfg), cfg).trades_frame()
    last = tf.iloc[-1]
    assert last["reason"] == "stop_gap"
    assert last["exit_px"] < 80.0  # open price minus stop slippage
    # A gap is the one way to lose more than planned: the loss is bounded by notional x gap, not by the stop.
    assert last["pct_of_equity"] < -cfg.risk.risk_per_trade
    notional_frac = last["qty"] * last["entry_px"] / (cfg.risk.starting_equity * 1.5)
    assert notional_frac < cfg.risk.max_gross_leverage


def test_funding_charged_to_longs():
    closes = np.r_[np.full(60, 100.0), np.linspace(100, 160, 300)]
    cfg = RunConfig(coins=("BTC",), params=replace(SMALL, allow_short=False))
    pos_f = run_backtest(prepare({"BTC": make_bars(closes, funding=0.0004)}, cfg), cfg).trades_frame()
    no_f = run_backtest(prepare({"BTC": make_bars(closes, funding=0.0)}, cfg), cfg).trades_frame()
    assert pos_f["funding"].sum() > 0
    assert pos_f["net"].sum() < no_f["net"].sum()


def test_missing_funding_uses_pessimistic_fallback():
    closes = np.r_[np.full(60, 100.0), np.linspace(100, 160, 300)]
    cfg = RunConfig(coins=("BTC",), params=replace(SMALL, allow_short=False))
    tf = run_backtest(prepare({"BTC": make_bars(closes, funding=float("nan"))}, cfg), cfg).trades_frame()
    assert tf["funding"].sum() > 0


def test_random_walk_has_no_free_lunch():
    """
    On driftless random walks, after costs, the strategy should not show a big edge.
    """
    results = []
    for seed in range(5):
        cfg = RunConfig(coins=("BTC",), params=SMALL)
        res = run_backtest(prepare({"BTC": make_bars(random_walk(3000, seed))}, cfg), cfg)
        results.append(res.equity.iloc[-1] / cfg.risk.starting_equity - 1)
    assert np.mean(results) < 0.15


def test_worst_trade_respects_risk_budget_without_gaps():
    cfg = RunConfig(coins=("BTC", "ETH"), params=SMALL)
    data = {"BTC": make_bars(random_walk(3000, 11)), "ETH": make_bars(random_walk(3000, 12))}
    tf = run_backtest(prepare(data, cfg), cfg).trades_frame()
    assert len(tf) > 20
    assert tf["pct_of_equity"].min() > -cfg.risk.max_loss_per_trade
    assert (tf["leverage"] <= 15.0).all()


# --------------------------------------------------------------------------- risk


def test_sizing_risk_and_caps():
    lim = RiskLimits()
    d = size_position("BTC", 1, 100_000, 97_000, 1_000, 0.5, 6_000, 0, 0, 0, lim)
    assert d.ok
    assert d.risk_usd == pytest.approx(lim.risk_per_trade * 6_000, rel=1e-6)
    assert d.notional <= lim.max_margin * lim.leverage_by_regime["medium"] + 1e-6
    assert d.liq_price < 97_000 - lim.min_liq_buffer_atr * 1_000


def test_sizing_rejects_bad_inputs_and_limits():
    lim = RiskLimits()
    assert not size_position("BTC", 1, 100, 101, 1, 0.5, 6_000, 0, 0, 0, lim).ok  # stop above long entry
    assert not size_position("BTC", 1, 100, 97, 1, 0.5, 6_000, 0, 0, lim.max_positions, lim).ok
    assert not size_position("BTC", 1, 100, 97, 1, 0.5, 6_000, 0, lim.max_portfolio_heat * 6_000, 0, lim).ok
    full_gross = lim.max_gross_leverage * 6_000
    assert not size_position("BTC", 1, 100, 97, 1, 0.5, 6_000, full_gross, 0, 0, lim).ok


def test_tight_stop_gets_capped_by_margin_band():
    lim = RiskLimits()
    # 0.1% stop would imply 15x equity notional; the cap must bite.
    d = size_position("SOL", -1, 100, 100.1, 0.05, 0.1, 6_000, 0, 0, 0, lim)
    assert d.ok
    assert d.notional <= min(lim.max_margin * 15, lim.max_gross_leverage * 6_000) + 1e-6
    assert d.risk_usd < lim.risk_per_trade * 6_000


def test_vol_regime_unknown_is_high():
    lim = RiskLimits()
    assert vol_regime(float("nan"), lim) == "high"
    assert vol_regime(0.1, lim) == "low"
    assert vol_regime(0.95, lim) == "extreme"


def test_liq_price_math():
    # 10x isolated long, 1.25% maintenance: liquidates 8.75% below entry.
    assert isolated_liq_price(100.0, 1, 10, 0.0125) == pytest.approx(91.25)
    assert isolated_liq_price(100.0, -1, 10, 0.0125) == pytest.approx(108.75)


def test_kill_switch(tmp_path: Path):
    lim = RiskLimits()
    ks = KillSwitch(lim, tmp_path / "KILL")
    ks.update(date(2025, 1, 1), 6_000)
    assert ks.can_open(6_000)[0]
    assert not ks.can_open(6_000 * (1 - lim.daily_loss_halt))[0]  # daily halt
    ks.update(date(2025, 1, 2), 5_000)
    assert ks.can_open(5_000)[0]  # new day resets the daily halt
    ks.update(date(2025, 1, 3), 6_000 * (1 - lim.max_drawdown_halt))
    assert ks.tripped and not ks.can_open(10_000)[0]
    ks2 = KillSwitch(lim, tmp_path / "KILL")
    (tmp_path / "KILL").touch()
    ks2.update(date(2025, 1, 1), 6_000)
    assert ks2.tripped
    assert ks2.must_force_close(0.061 * 6_000, 6_000)


# --------------------------------------------------------------------------- ledger


def test_ledger_chain_and_tamper_detection(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path)
    for i in range(5):
        led.append("fill", {"i": i, "px": 100.0 + i})
    ok, n, _ = verify_chain(path)
    assert ok and n == 5

    # Reopen and continue the chain.
    Ledger(path).append("fill", {"i": 5})
    assert verify_chain(path)[:2] == (True, 6)

    lines = path.read_text().splitlines()
    rec = json.loads(lines[2])
    rec["data"]["px"] = 999.0
    lines[2] = json.dumps(rec, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")
    ok, n, msg = verify_chain(path)
    assert not ok and n == 3 and "edited" in msg
    with pytest.raises(LedgerError):
        Ledger(path)


def test_ledger_detects_deleted_line(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path)
    for i in range(4):
        led.append("x", {"i": i})
    lines = path.read_text().splitlines()
    del lines[1]
    path.write_text("\n".join(lines) + "\n")
    assert not verify_chain(path)[0]


# --------------------------------------------------------------------------- data


def test_attach_funding_sums_hourly_into_bars():
    bars = make_bars([100.0] * 3)
    hourly = pd.Series(0.0001, index=pd.date_range(bars.index[0], periods=12, freq="1h"))
    out = attach_funding(bars.drop(columns="funding"), hourly, "4h")
    assert out["funding"].tolist() == pytest.approx([0.0004] * 3)
    sparse = attach_funding(bars.drop(columns="funding"), hourly.iloc[:1], "4h")
    assert np.isnan(sparse["funding"].iloc[0])  # 1 of 4 hours known -> unknown


def test_validate_drops_malformed_bars():
    df = make_bars([100.0, 101.0, 102.0])
    df.iloc[1, df.columns.get_loc("high")] = 50.0
    assert len(validate(df, "4h")) == 2


def test_max_drawdown():
    eq = pd.Series([100, 120, 90, 130], index=pd.date_range("2024", periods=4, freq="D", tz="UTC"))
    assert max_drawdown(eq) == pytest.approx(-0.25)
