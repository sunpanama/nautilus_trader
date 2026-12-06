"""
Position sizing, leverage selection, liquidation math and the kill switch.

Sizing philosophy: the dollar loss at the stop is fixed first
(``risk_per_trade`` x equity), and the position size follows from the stop
distance. Leverage does NOT change that loss; on cross margin it only decides
how much margin is locked up and where liquidation sits. So we pick the lowest
leverage that fits the margin band, cap it by the volatility regime, and then
check that liquidation is comfortably beyond the stop.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from hl_trend.config import RiskLimits


log = logging.getLogger(__name__)

# Hyperliquid maintenance margin is half the initial margin at max leverage.
# Max leverage per asset (Dec 2026 tiers, first tier): BTC 40x, ETH 25x, SOL 20x.
MAX_EXCHANGE_LEVERAGE = {"BTC": 40.0, "ETH": 25.0, "SOL": 20.0}
DEFAULT_MAX_EXCHANGE_LEVERAGE = 10.0


def maintenance_margin_rate(coin: str) -> float:
    return 0.5 / MAX_EXCHANGE_LEVERAGE.get(coin, DEFAULT_MAX_EXCHANGE_LEVERAGE)


def vol_regime(vol_percentile: float, limits: RiskLimits) -> str:
    if vol_percentile is None or math.isnan(vol_percentile):
        return "high"  # unknown volatility is treated as high, never low
    lo, mid, hi = limits.regime_percentiles
    if vol_percentile < lo:
        return "low"
    if vol_percentile < mid:
        return "medium"
    if vol_percentile < hi:
        return "high"
    return "extreme"


def isolated_liq_price(entry: float, side: int, leverage: float, mmr: float) -> float:
    """
    Liquidation price if this position were isolated at ``leverage``.

    Margin = notional / leverage; liquidation when equity in the position falls
    to maintenance margin (mmr x notional). For cross margin the real price is
    further away (the rest of the account backs it), so this is conservative.
    """
    move = 1.0 / leverage - mmr
    if move <= 0:
        return entry  # immediately liquidatable
    return entry * (1 - move) if side > 0 else entry * (1 + move)


@dataclass(frozen=True)
class SizeDecision:
    ok: bool
    reason: str
    qty: float = 0.0
    notional: float = 0.0
    leverage: float = 0.0
    margin: float = 0.0
    risk_usd: float = 0.0
    liq_price: float = 0.0
    regime: str = ""


def size_position(
    coin: str,
    side: int,
    price: float,
    stop_price: float,
    atr_value: float,
    vol_percentile: float,
    equity: float,
    open_notional: float,
    open_risk: float,
    open_positions: int,
    limits: RiskLimits,
) -> SizeDecision:
    if equity <= 0:
        return SizeDecision(False, "no equity")
    if open_positions >= limits.max_positions:
        return SizeDecision(False, "max positions")
    stop_dist = abs(price - stop_price)
    if stop_dist <= 0 or not math.isfinite(stop_dist):
        return SizeDecision(False, "invalid stop")
    if (side > 0 and stop_price >= price) or (side < 0 and stop_price <= price):
        return SizeDecision(False, "stop on wrong side")

    regime = vol_regime(vol_percentile, limits)
    lev_cap = min(limits.leverage_by_regime[regime], MAX_EXCHANGE_LEVERAGE.get(coin, DEFAULT_MAX_EXCHANGE_LEVERAGE))

    # Scale the margin band with equity so the rules still make sense as the account grows or shrinks.
    scale = equity / limits.starting_equity
    max_margin = limits.max_margin * scale

    risk_budget = min(limits.risk_per_trade, limits.max_portfolio_heat - open_risk / equity) * equity
    if risk_budget <= 0:
        return SizeDecision(False, "portfolio heat limit", regime=regime)
    qty = risk_budget / stop_dist
    notional = qty * price

    caps = {
        "margin band": max_margin * lev_cap,
        "gross leverage": limits.max_gross_leverage * equity - open_notional,
    }
    cap_name, cap_value = min(caps.items(), key=lambda kv: kv[1])
    if notional > cap_value:
        notional = max(cap_value, 0.0)
        qty = notional / price
    if notional <= 0:
        return SizeDecision(False, f"{cap_name} cap", regime=regime)

    # Lowest leverage that keeps margin at or under the band's top, at least 1x.
    leverage = min(lev_cap, max(1.0, notional / max_margin))
    margin = notional / leverage
    # Positions smaller than min_margin are allowed (they just lock less margin);
    # only dust below the exchange minimum is rejected.
    if notional < 10.0:
        return SizeDecision(False, "below exchange minimum notional", regime=regime)

    mmr = maintenance_margin_rate(coin)
    liq = isolated_liq_price(price, side, leverage, mmr)
    buffer = limits.min_liq_buffer_atr * atr_value
    while (side > 0 and liq > stop_price - buffer) or (side < 0 and liq < stop_price + buffer):
        if leverage <= 1.0:
            return SizeDecision(False, "stop too close to liquidation", regime=regime)
        leverage = max(1.0, leverage - 1.0)
        liq = isolated_liq_price(price, side, leverage, mmr)
        margin = notional / leverage

    risk_usd = qty * stop_dist
    if risk_usd > limits.max_loss_per_trade * equity:
        return SizeDecision(False, "risk above max loss per trade", regime=regime)
    return SizeDecision(True, "ok", qty, notional, leverage, margin, risk_usd, liq, regime)


class KillSwitch:
    """
    Stateful guard checked before every new order and on every bar.

    * Halts new entries for the rest of the UTC day after ``daily_loss_halt``.
    * Trips permanently (flatten + stop) at ``max_drawdown_halt`` from peak.
    * Trips permanently if the file ``kill_file`` exists (manual big red button).
    Tripping is sticky: only a human deleting state and restarting clears it.
    """

    def __init__(self, limits: RiskLimits, kill_file: Path | None = None) -> None:
        self.limits = limits
        self.kill_file = kill_file
        self.peak = limits.starting_equity
        self.day: date | None = None
        self.day_start_equity = limits.starting_equity
        self.tripped = False
        self.trip_reason = ""

    def update(self, today: date, equity: float) -> None:
        if self.day != today:
            self.day = today
            self.day_start_equity = equity
        self.peak = max(self.peak, equity)
        if self.kill_file is not None and self.kill_file.exists():
            self._trip("kill file present")
        if equity <= self.peak * (1 - self.limits.max_drawdown_halt):
            self._trip(f"max drawdown {self.limits.max_drawdown_halt:.0%} from peak {self.peak:,.2f}")

    def _trip(self, reason: str) -> None:
        if not self.tripped:
            self.tripped = True
            self.trip_reason = reason
            log.error("KILL SWITCH TRIPPED: %s", reason)

    def daily_halt(self, equity: float) -> bool:
        return equity <= self.day_start_equity * (1 - self.limits.daily_loss_halt)

    def can_open(self, equity: float) -> tuple[bool, str]:
        if self.tripped:
            return False, f"kill switch: {self.trip_reason}"
        if self.daily_halt(equity):
            return False, "daily loss halt"
        return True, "ok"

    def must_force_close(self, position_loss: float, equity_at_entry: float) -> bool:
        """
        Per-trade hard stop: close if the open loss reaches max_loss_per_trade.
        """
        return position_loss >= self.limits.max_loss_per_trade * equity_at_entry
