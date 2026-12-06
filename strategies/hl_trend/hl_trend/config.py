"""
Configuration for the HL trend strategy.

Every number that affects money lives here, in one place, so a review of the
risk rules is a review of this file. Values are plain dataclasses so they can
be loaded from JSON/env and logged verbatim into the ledger.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field


@dataclass(frozen=True)
class StrategyParams:
    """
    Donchian breakout with an EMA trend filter and an ATR chandelier stop.

    All lengths are in bars of ``bar_interval``.
    """

    bar_interval: str = "4h"
    entry_lookback: int = 40  # break of the prior N-bar high/low opens a trade
    exit_lookback: int = 20  # break of the prior M-bar low/high closes it
    trend_ema: int = 200  # only trade in the direction of this EMA
    atr_len: int = 20
    stop_atr: float = 3.0  # initial and trailing stop distance in ATRs
    allow_short: bool = True

    def warmup_bars(self) -> int:
        return max(self.entry_lookback, self.exit_lookback, self.trend_ema, self.atr_len) + 2


@dataclass(frozen=True)
class CostModel:
    """
    Hyperliquid perp costs.

    Fees: base tier (0-volume) is 0.045% taker / 0.015% maker as of Dec 2026.
    We assume every fill is a taker fill (market/stop orders), which is the
    conservative choice. Slippage is per side, in basis points, on top of fees.
    Funding is taken from the data (hourly rate summed per bar); when a bar has
    no funding data we charge ``fallback_funding_per_hour`` to longs and give
    shorts nothing, which is deliberately pessimistic.
    """

    taker_fee: float = 0.00045
    slippage_bps: dict[str, float] = field(
        default_factory=lambda: {"BTC": 2.0, "ETH": 3.0, "SOL": 5.0},
    )
    default_slippage_bps: float = 5.0
    fallback_funding_per_hour: float = 0.0000125  # 0.01% per 8h, Hyperliquid's baseline
    stop_extra_slippage_bps: float = 5.0  # stops fill worse than limit-style exits

    def slippage(self, coin: str) -> float:
        return self.slippage_bps.get(coin, self.default_slippage_bps) / 10_000


@dataclass(frozen=True)
class RiskLimits:
    """
    Hard risk rules. The kill switch and the sizer both read these.

    Rick's rules: $6,000 capital, max 6-8% loss per trade, positions of
    $800-$2,500 margin, leverage 3-20x scaled down as volatility rises.
    """

    starting_equity: float = 6_000.0
    risk_per_trade: float = 0.015  # planned loss at the stop, fraction of equity
    max_loss_per_trade: float = 0.06  # hard cap incl. gaps: kill switch closes the position here
    min_margin: float = 800.0
    max_margin: float = 2_500.0
    max_positions: int = 3
    max_portfolio_heat: float = 0.06  # sum of open stop-risk across positions
    max_gross_leverage: float = 5.0  # total notional / equity across all positions
    daily_loss_halt: float = 0.08  # no new entries for the rest of the UTC day
    max_drawdown_halt: float = 0.25  # flatten and stop trading until a human resets
    # Volatility regime -> max leverage per position. Regime comes from the
    # percentile of ATR% versus its own trailing year.
    leverage_by_regime: dict[str, float] = field(
        default_factory=lambda: {"low": 15.0, "medium": 10.0, "high": 6.0, "extreme": 3.0},
    )
    regime_percentiles: tuple[float, float, float] = (0.35, 0.70, 0.90)
    min_liq_buffer_atr: float = 2.0  # stop must sit at least this many ATRs inside liquidation


@dataclass(frozen=True)
class RunConfig:
    coins: tuple[str, ...] = ("BTC", "ETH", "SOL")
    params: StrategyParams = field(default_factory=StrategyParams)
    costs: CostModel = field(default_factory=CostModel)
    risk: RiskLimits = field(default_factory=RiskLimits)

    def to_dict(self) -> dict:
        return asdict(self)
