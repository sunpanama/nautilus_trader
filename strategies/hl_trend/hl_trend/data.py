"""
Historical data: Hyperliquid candles + funding, with Binance USD-M archives as
an optional long-history source for walk-forward tests that need more than the
~5,000 most recent candles Hyperliquid serves.

Output frame (UTC DatetimeIndex, one row per bar):
    open, high, low, close, volume, funding, source

``funding`` is the SUM of hourly funding rates inside the bar (fraction, e.g.
0.0001 = 0.01%). Positive means longs pay shorts. NaN means "unknown"; the
backtester then applies the pessimistic fallback from ``CostModel``.

Network calls use only the standard library, retry with exponential backoff,
and respect a small fixed delay between requests to stay well inside the
Hyperliquid info-endpoint weight limits.
"""

from __future__ import annotations

import io
import json
import logging
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd


log = logging.getLogger(__name__)

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
BINANCE_VISION = "https://data.binance.vision/data/futures/um/monthly"
USER_AGENT = "hl-trend-backtester/0.1"

INTERVAL_MS = {
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

COLUMNS = ["open", "high", "low", "close", "volume", "funding", "source"]


class DataError(RuntimeError):
    pass


def _request(
    url: str,
    payload: dict | None = None,
    retries: int = 5,
    timeout: float = 30.0,
    pause: float = 0.25,
) -> bytes | None:
    """
    POST JSON (or GET when payload is None). Returns None on HTTP 404.
    """
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"User-Agent": USER_AGENT}
    if data is not None:
        headers["Content-Type"] = "application/json"
    delay = 1.0
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
            time.sleep(pause)
            return body
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            retryable = exc.code == 429 or exc.code >= 500
            if not retryable or attempt == retries:
                raise DataError(f"HTTP {exc.code} for {url}") from exc
            log.warning("HTTP %s from %s, retry %d/%d in %.1fs", exc.code, url, attempt, retries, delay)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == retries:
                raise DataError(f"network error for {url}: {exc}") from exc
            log.warning("network error %s, retry %d/%d in %.1fs", exc, attempt, retries, delay)
        time.sleep(delay)
        delay = min(delay * 2, 30.0)
    raise DataError(f"exhausted retries for {url}")


# --------------------------------------------------------------------------- Hyperliquid


def fetch_hl_candles(coin: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """
    Page forward through candleSnapshot (max 5,000 candles per response; the
    API only keeps the most recent 5,000 candles per interval).
    """
    step = INTERVAL_MS[interval]
    rows: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        body = _request(
            HL_INFO_URL,
            {
                "type": "candleSnapshot",
                "req": {"coin": coin, "interval": interval, "startTime": cursor, "endTime": end_ms},
            },
        )
        batch = json.loads(body or b"[]")
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1]["t"])
        if last_open + step <= cursor:
            break
        cursor = last_open + step
        if len(batch) < 2:
            break
    if not rows:
        return pd.DataFrame(columns=COLUMNS[:-2])
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df = df.set_index("ts")[["open", "high", "low", "close", "volume"]].astype(float)
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_hl_funding(coin: str, start_ms: int, end_ms: int) -> pd.Series:
    """
    Hourly funding history (fundingHistory returns at most 500 rows per call).
    """
    out: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        body = _request(
            HL_INFO_URL,
            {"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end_ms},
        )
        batch = json.loads(body or b"[]")
        if not batch:
            break
        out.extend(batch)
        nxt = int(batch[-1]["time"]) + 1
        if nxt <= cursor:
            break
        cursor = nxt
        if len(batch) < 500:
            break
    if not out:
        return pd.Series(dtype=float, name="funding")
    s = pd.Series(
        [float(r["fundingRate"]) for r in out],
        index=pd.to_datetime([int(r["time"]) for r in out], unit="ms", utc=True),
        name="funding",
    )
    return s[~s.index.duplicated(keep="last")].sort_index()


# --------------------------------------------------------------------------- Binance archive


def _binance_symbol(coin: str) -> str:
    return f"{coin}USDT"


def _month_range(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    months = pd.period_range(start.tz_localize(None).to_period("M"), end.tz_localize(None).to_period("M"), freq="M")
    return [str(m) for m in months]


def _read_zip_csv(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = zf.namelist()[0]
        raw = zf.read(name).decode()
    first = raw.split("\n", 1)[0]
    has_header = not first.split(",")[0].strip().isdigit()
    return pd.read_csv(io.StringIO(raw), header=0 if has_header else None)


def fetch_binance_candles(coin: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    sym = _binance_symbol(coin)
    frames = []
    for month in _month_range(start, end):
        url = f"{BINANCE_VISION}/klines/{sym}/{interval}/{sym}-{interval}-{month}.zip"
        blob = _request(url, pause=0.05)
        if blob is None:
            log.info("no Binance archive for %s %s", sym, month)
            continue
        raw = _read_zip_csv(blob)
        raw = raw.iloc[:, :6]
        raw.columns = ["open_time", "open", "high", "low", "close", "volume"]
        frames.append(raw)
    if not frames:
        return pd.DataFrame(columns=COLUMNS[:-2])
    df = pd.concat(frames)
    df["ts"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df = df.set_index("ts")[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.loc[(df.index >= start) & (df.index < end)]


def fetch_binance_funding(coin: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """
    Binance funding is paid every 8h. We spread each 8h rate evenly over its
    8 hours so it aggregates into bars the same way as Hyperliquid's hourly data.
    """
    sym = _binance_symbol(coin)
    parts = []
    for month in _month_range(start, end):
        url = f"{BINANCE_VISION}/fundingRate/{sym}/{sym}-fundingRate-{month}.zip"
        blob = _request(url, pause=0.05)
        if blob is None:
            continue
        raw = _read_zip_csv(blob)
        raw.columns = [str(c).strip() for c in raw.columns]
        time_col = "calc_time" if "calc_time" in raw.columns else raw.columns[0]
        rate_col = "last_funding_rate" if "last_funding_rate" in raw.columns else raw.columns[-1]
        parts.append(
            pd.Series(
                raw[rate_col].astype(float).to_numpy(),
                index=pd.to_datetime(raw[time_col].astype("int64"), unit="ms", utc=True),
            ),
        )
    if not parts:
        return pd.Series(dtype=float, name="funding")
    s8 = pd.concat(parts).sort_index()
    s8 = s8[~s8.index.duplicated(keep="last")]
    # Payment at time T covers (T-8h, T]: spread backwards into 8 hourly slices.
    hourly = []
    for k in range(8):
        hourly.append(pd.Series(s8.to_numpy() / 8.0, index=s8.index.floor("h") - pd.Timedelta(hours=k)))
    out = pd.concat(hourly).sort_index()
    out = out.groupby(level=0).sum()
    out.name = "funding"
    return out.loc[(out.index >= start) & (out.index < end)]


# --------------------------------------------------------------------------- assembly


def attach_funding(candles: pd.DataFrame, hourly_funding: pd.Series, interval: str) -> pd.DataFrame:
    """
    Sum hourly funding into each bar [open, open+interval). Bars with fewer
    than half their hourly prints get NaN (unknown) rather than a partial sum.
    """
    df = candles.copy()
    if hourly_funding.empty:
        df["funding"] = float("nan")
        return df
    bar = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    keys = hourly_funding.index.floor(bar)
    grouped = hourly_funding.groupby(keys)
    sums = grouped.sum()
    counts = grouped.count()
    hours_per_bar = bar / pd.Timedelta(hours=1)
    sums[counts < hours_per_bar / 2] = float("nan")
    df["funding"] = sums.reindex(df.index)
    return df


def load_or_fetch(
    coin: str,
    interval: str,
    start: str,
    end: str | None,
    cache_dir: Path,
    long_history: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Build one frame per coin: Binance archive before Hyperliquid's coverage
    starts (if ``long_history``), Hyperliquid from then on. Cached to CSV.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{coin}_{interval}.csv"
    if path.exists() and not refresh:
        return read_cache(path)

    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC").floor("h")
    start_ms, end_ms = int(start_ts.timestamp() * 1000), int(end_ts.timestamp() * 1000)

    hl = fetch_hl_candles(coin, interval, start_ms, end_ms)
    if not hl.empty:
        hl_f = fetch_hl_funding(coin, int(hl.index[0].timestamp() * 1000), end_ms)
        hl = attach_funding(hl, hl_f, interval)
        hl["source"] = "hyperliquid"
        log.info("%s: %d Hyperliquid bars from %s", coin, len(hl), hl.index[0])

    parts = []
    hl_start = hl.index[0] if not hl.empty else end_ts
    if long_history and start_ts < hl_start:
        bn = fetch_binance_candles(coin, interval, start_ts, hl_start)
        if not bn.empty:
            bn_f = fetch_binance_funding(coin, start_ts, hl_start)
            bn = attach_funding(bn, bn_f, interval)
            bn["source"] = "binance"
            parts.append(bn)
            log.info("%s: %d Binance bars from %s", coin, len(bn), bn.index[0])
    if not hl.empty:
        parts.append(hl)
    if not parts:
        raise DataError(f"no data for {coin}")
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = validate(df, interval)
    df.to_csv(path, index_label="ts")
    return df


def read_cache(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="ts")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def validate(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """
    Drop malformed bars and log gaps. We never forward-fill prices: a gap is
    left as a gap so the backtest cannot trade on invented candles.
    """
    bad = (
        (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
        | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )
    if bad.any():
        log.warning("dropping %d malformed bars", int(bad.sum()))
        df = df[~bad]
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    gaps = df.index.to_series().diff()
    n_gaps = int((gaps > step).sum())
    if n_gaps:
        log.warning("%d gaps in data (largest %s)", n_gaps, gaps.max())
    return df
