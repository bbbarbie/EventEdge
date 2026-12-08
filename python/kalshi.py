"""Kalshi market data -> EventEdge replay paths.

The simulator's latent probability is synthetic by default. This module pulls
real binary-contract price histories from Kalshi's public trade API and turns
them into replay paths the C++ binary consumes via `--prob-path`, so every
experiment can be re-run with a real market as the hidden truth and, for
settled markets, the real settlement as the outcome (`--outcome yes|no`).

Only public, unauthenticated GET endpoints are used (markets, trades,
candlesticks); nothing is sent to Kalshi beyond query parameters, and no
order-placement code exists here. Standard library only, so the data layer
adds no dependency the simulator does not already have.

    python3 python/kalshi.py list --series KXBTCD --status settled
    python3 python/kalshi.py fetch --ticker KXBTCD-25SEP2717-T115999.99 --interval 1
    python3 python/kalshi.py fetch --ticker <ticker> --source trades --interval 60
    python3 python/kalshi.py stats
    python3 python/kalshi.py collect --series KXHIGHNY KXNBATOTAL --days 30

`collect` downloads the full trade tape (price, size, taker side), the
1-minute top-of-book snapshots and the settlement of many settled markets,
and writes data/kalshi_bt/manifest.csv for the historical backtest
(`eventedge_backtest`, see include/backtest.hpp and python/kalshi_backtest.py).

`fetch` writes data/kalshi/<ticker>_path.csv (time_step, timestamp,
latent_probability) and <ticker>_meta.json (title, status, result, times),
and caches the raw JSON responses under data/kalshi/raw/. Prices arrive in
cents (1-99) or as dollar strings; both become probabilities in (0, 1).

Replay convention: step t of the simulator reads row t-1 of the path, one
trader-arrival opportunity per row. A 1-minute candle path over a day is
1440 steps; hourly candles over a month, ~720.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "kalshi"
BASE_URL = os.environ.get(
    "KALSHI_API_BASE", "https://api.elections.kalshi.com/trade-api/v2"
).rstrip("/")
USER_AGENT = "EventEdge-research/0.1 (+python urllib)"

# Kalshi caps one candlestick request at this many periods.
MAX_CANDLES_PER_REQUEST = 5000
VALID_INTERVALS_MIN = (1, 60, 1440)

# Defaults of the synthetic processes, for the calibration comparison
# printed by `path_stats`. Keep in sync with src/event_probability.cpp.
SYNTHETIC_ADDITIVE_VOL = 0.01
SYNTHETIC_MARTINGALE_VOL = 0.042
SYNTHETIC_JUMP_RATE = 0.02


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

class KalshiError(RuntimeError):
    pass


def _get(path: str, params: dict | None = None, *, retries: int = 6,
         timeout: float = 30.0) -> dict:
    """GET a public endpoint with retries on 429 / 5xx (exponential backoff)."""
    query = {k: v for k, v in (params or {}).items() if v is not None}
    url = f"{BASE_URL}{path}"
    if query:
        url += "?" + urllib.parse.urlencode(query)
    delay = 1.0
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, headers={
            "Accept": "application/json", "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            retryable = err.code == 429 or err.code >= 500
            if not retryable or attempt == retries:
                body = err.read().decode("utf-8", "replace")[:300]
                raise KalshiError(f"HTTP {err.code} for {url}: {body}") from err
            if err.code == 429:
                # Kalshi says how long until the rate-limit budget refills.
                delay = max(delay, _retry_after(err.headers))
        except urllib.error.URLError as err:
            if attempt == retries:
                raise KalshiError(f"Cannot reach {url}: {err.reason}") from err
        time.sleep(delay)
        delay *= 2
    raise KalshiError(f"unreachable: {url}")  # pragma: no cover


def _retry_after(headers) -> float:
    for name in ("Retry-After", "x-ratelimit-reset"):
        try:
            return min(60.0, float(headers.get(name)))
        except (TypeError, ValueError):
            continue
    return 0.0


# --------------------------------------------------------------------------
# Endpoints (public market data only)
# --------------------------------------------------------------------------

def list_markets(*, series_ticker: str | None = None,
                 event_ticker: str | None = None, status: str | None = None,
                 tickers: Sequence[str] | None = None, limit: int = 200,
                 max_pages: int = 10, min_close_ts: int | None = None,
                 max_close_ts: int | None = None,
                 mve_filter: str | None = None) -> list[dict]:
    """GET /markets, following the cursor. status: open|closed|settled|unopened.
    mve_filter="exclude" drops multivariate (combo) markets."""
    out: list[dict] = []
    cursor = None
    for _ in range(max_pages):
        page = _get("/markets", {
            "limit": limit, "cursor": cursor, "series_ticker": series_ticker,
            "event_ticker": event_ticker, "status": status,
            "tickers": ",".join(tickers) if tickers else None,
            "min_close_ts": min_close_ts, "max_close_ts": max_close_ts,
            "mve_filter": mve_filter,
        })
        out.extend(page.get("markets", []))
        cursor = page.get("cursor")
        if not cursor:
            break
    return out


def get_market(ticker: str) -> dict:
    """GET /markets/{ticker} -> the market object (status, result, times, prices)."""
    return _get(f"/markets/{ticker}").get("market", {})


def get_trades(ticker: str, *, min_ts: int | None = None,
               max_ts: int | None = None, limit: int = 1000,
               max_pages: int = 100, complete: bool = False) -> list[dict]:
    """GET /markets/trades for one ticker; returns trades oldest-first.
    With complete=True a tape longer than max_pages raises instead of being
    silently cut off (the API pages newest-first, so a cut drops the start)."""
    out: list[dict] = []
    cursor = None
    for _ in range(max_pages):
        page = _get("/markets/trades", {
            "ticker": ticker, "limit": limit, "cursor": cursor,
            "min_ts": min_ts, "max_ts": max_ts,
        })
        out.extend(page.get("trades", []))
        cursor = page.get("cursor")
        if not cursor:
            break
    else:
        if complete:
            raise KalshiError(f"{ticker}: more than {max_pages} pages of trades")
    out.sort(key=lambda t: parse_time_precise(t["created_time"]))
    return out


def get_candlesticks(series_ticker: str, ticker: str, *, start_ts: int,
                     end_ts: int, period_interval: int = 60) -> list[dict]:
    """GET /series/{series}/markets/{ticker}/candlesticks, chunked to the
    5000-candle request cap. period_interval is in minutes (1, 60, 1440)."""
    if period_interval not in VALID_INTERVALS_MIN:
        raise ValueError(f"period_interval must be one of {VALID_INTERVALS_MIN}")
    step = period_interval * 60
    chunk = MAX_CANDLES_PER_REQUEST * step
    out: list[dict] = []
    lo = int(start_ts)
    while lo < end_ts:
        hi = min(lo + chunk, int(end_ts))
        page = _get(f"/series/{series_ticker}/markets/{ticker}/candlesticks", {
            "start_ts": lo, "end_ts": hi, "period_interval": period_interval})
        out.extend(page.get("candlesticks", []))
        lo = hi
    out.sort(key=lambda c: int(c["end_period_ts"]))
    return out


# --------------------------------------------------------------------------
# Normalisation (pure functions; unit-tested on recorded fixtures)
# --------------------------------------------------------------------------

def series_from_ticker(ticker: str) -> str:
    """Kalshi tickers are SERIES-EVENT-MARKET; the series is the first field."""
    return ticker.split("-")[0]


def parse_time(value: str | int | float) -> int:
    """RFC3339 (Z or offset, optional fractional seconds) or epoch -> epoch s."""
    if isinstance(value, (int, float)):
        return int(value)
    text = value.strip()
    if text.isdigit():
        return int(text)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if "." in text:  # trim fractional seconds beyond microseconds
        head, tail = text.split(".", 1)
        frac, offset = tail, ""
        for sign in ("+", "-"):
            if sign in tail:
                frac, rest = tail.split(sign, 1)
                offset = sign + rest
                break
        text = f"{head}.{frac[:6]}{offset}"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())


def parse_time_precise(value: str | int | float) -> float:
    """As parse_time, keeping fractional seconds (trade timestamps carry
    microseconds, and trades that share one are a single taker order)."""
    if isinstance(value, (int, float)):
        return float(value)
    text = value.strip()
    try:
        return float(text)
    except ValueError:
        pass
    digits = ""
    if "." in text:
        for ch in text.split(".", 1)[1]:
            if not ch.isdigit():
                break
            digits += ch
    return parse_time(text) + (float("0." + digits[:6]) if digits else 0.0)


def price_to_prob(value) -> float | None:
    """Cents (int 1-99), a dollar string ("0.4200"), or a float already in
    [0, 1] -> probability. None / empty stays None (no trade in the period)."""
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, str):
        p = float(value)
    elif isinstance(value, int) or (isinstance(value, float) and value > 1.0):
        p = value / 100.0
    else:
        p = float(value)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"price {value!r} is not a probability")
    return p


def _leaf(obj, key: str):
    """Return obj[key], preferring a *_dollars sibling when present."""
    if not isinstance(obj, dict):
        return None
    dollars = obj.get(f"{key}_dollars")
    if dollars not in (None, ""):
        return dollars
    return obj.get(key)


def candle_prob(candle: dict) -> float | None:
    """One candle -> probability: last trade close, else bid/ask midpoint,
    else the previous close Kalshi carries in. None if nothing is known."""
    price = candle.get("price") or {}
    close = price_to_prob(_leaf(price, "close"))
    if close is not None:
        return close
    bid = price_to_prob(_leaf(candle.get("yes_bid") or {}, "close"))
    ask = price_to_prob(_leaf(candle.get("yes_ask") or {}, "close"))
    if bid is not None and ask is not None and bid > 0.0 and ask > 0.0:
        return 0.5 * (bid + ask)
    return price_to_prob(_leaf(price, "previous"))


def candles_to_path(candles: Iterable[dict]) -> list[tuple[int, float]]:
    """Candles -> [(end_ts, prob)], forward-filling periods with no
    information. Leading unknown periods are dropped (no truth to replay)."""
    rows: list[tuple[int, float]] = []
    last: float | None = None
    for candle in sorted(candles, key=lambda c: int(c["end_period_ts"])):
        p = candle_prob(candle)
        if p is None:
            p = last
        if p is None:
            continue
        last = p
        rows.append((int(candle["end_period_ts"]), p))
    return rows


def trade_row(trade: dict) -> tuple[float, float, float, str] | None:
    """One API trade -> (ts, yes_price, count, taker_side), whichever of the
    two response shapes it came in (integer cents and `count`, or
    `*_dollars` strings and fractional `count_fp`). taker_side "yes" means
    the taker bought YES (lifted the yes ask); "no" means the taker bought NO,
    i.e. sold YES into the yes bid. None for a trade the backtest cannot use
    (no price, a price of exactly 0 or 1, or no size)."""
    price = price_to_prob(_leaf(trade, "yes_price"))
    count = trade.get("count_fp", trade.get("count"))
    side = (trade.get("taker_side") or "").lower()
    if price is None or count in (None, "") or side not in ("yes", "no"):
        return None
    count = float(count)
    if not (0.0 < price < 1.0) or count <= 0.0:
        return None
    return parse_time_precise(trade["created_time"]), price, count, side


def trades_to_rows(trades: Iterable[dict]) -> list[tuple[float, float, float, str]]:
    """API trades -> usable rows, oldest first. Within one timestamp (one
    taker order walking the book) buys run up in price and sells run down."""
    rows = [row for row in map(trade_row, trades) if row is not None]
    rows.sort(key=lambda r: (r[0], r[3], r[1] if r[3] == "yes" else -r[1]))
    return rows


def candles_to_quotes(candles: Iterable[dict]) -> list[tuple[int, float, float]]:
    """Candles -> [(end_ts, yes_bid, yes_ask)] top-of-book snapshots at each
    period's close. A missing side is 0 (no bid) or 1 (no ask). Snapshots
    that repeat the previous one are dropped."""
    rows: list[tuple[int, float, float]] = []
    for candle in sorted(candles, key=lambda c: int(c["end_period_ts"])):
        bid = price_to_prob(_leaf(candle.get("yes_bid") or {}, "close"))
        ask = price_to_prob(_leaf(candle.get("yes_ask") or {}, "close"))
        if bid is None and ask is None:
            continue
        bid = 0.0 if bid is None else bid
        ask = 1.0 if ask is None or ask <= 0.0 else ask
        if bid > ask:
            continue
        if rows and rows[-1][1:] == (bid, ask):
            continue
        rows.append((int(candle["end_period_ts"]), bid, ask))
    return rows


def market_tick(market: dict) -> float:
    """The price increment in the middle of the range (Kalshi markets can
    use finer ticks near 0 and 1). Defaults to one cent."""
    steps = []
    for band in market.get("price_ranges") or []:
        try:
            lo, hi, step = float(band["start"]), float(band["end"]), float(band["step"])
        except (KeyError, TypeError, ValueError):
            continue
        if lo <= 0.5 <= hi and step > 0.0:
            steps.append(step)
    if steps:
        return max(steps)
    tick = market.get("tick_size")
    return float(tick) / 100.0 if tick else 0.01


def market_volume(market: dict) -> float:
    value = market.get("volume_fp", market.get("volume"))
    return float(value) if value not in (None, "") else 0.0


def trades_to_path(trades: Iterable[dict], interval_s: int) -> list[tuple[int, float]]:
    """Trades -> a regular grid of `interval_s` seconds, last trade carried
    forward. Every trade is a yes-price observation whatever the taker side.
    Row at grid time t holds the last trade strictly before t."""
    if interval_s <= 0:
        raise ValueError("interval_s must be positive")
    obs = sorted((parse_time(t["created_time"]), price_to_prob(_leaf(t, "yes_price")))
                 for t in trades)
    obs = [(ts, p) for ts, p in obs if p is not None]
    if not obs:
        return []
    # Grid times are the first multiple of interval_s after the first trade,
    # then every interval_s until one grid time lies past the last trade, so
    # the final row carries the last trade too.
    first = obs[0][0] - (obs[0][0] % interval_s) + interval_s
    last_ts = obs[-1][0]
    rows: list[tuple[int, float]] = []
    i = 0
    current = obs[0][1]
    t = first
    while t - interval_s <= last_ts:
        while i < len(obs) and obs[i][0] < t:
            current = obs[i][1]
            i += 1
        rows.append((t, current))
        t += interval_s
    return rows


def path_stats(probs: Sequence[float]) -> dict:
    """Per-step statistics for calibrating the synthetic processes against a
    real path: additive vol (sd of dp), martingale vol (sd of dp / p(1-p)),
    jump rate (share of |dp| beyond 3 sd), and time spent at the bounds."""
    n = len(probs)
    if n < 3:
        return {"steps": n}
    dp = [probs[i] - probs[i - 1] for i in range(1, n)]
    scaled = [d / max(probs[i - 1] * (1.0 - probs[i - 1]), 1e-9)
              for i, d in enumerate(dp, start=1)]
    sd = statistics.pstdev(dp)
    sd_scaled = statistics.pstdev(scaled)
    moves = sum(1 for d in dp if d != 0.0)
    jumps = sum(1 for d in dp if sd > 0 and abs(d) > 3.0 * sd)
    return {
        "steps": n,
        "p_first": probs[0], "p_last": probs[-1],
        "p_min": min(probs), "p_max": max(probs),
        "additive_vol": sd,
        "martingale_vol": sd_scaled,
        "jump_rate": jumps / len(dp),
        "move_share": moves / len(dp),
        "at_bounds_share": sum(1 for p in probs if p <= 0.01 or p >= 0.99) / n,
        "synthetic_additive_vol": SYNTHETIC_ADDITIVE_VOL,
        "synthetic_martingale_vol": SYNTHETIC_MARTINGALE_VOL,
        "synthetic_jump_rate": SYNTHETIC_JUMP_RATE,
    }


def market_outcome(market: dict) -> str | None:
    """'yes' / 'no' for a settled market, else None (draw at settlement)."""
    result = (market.get("result") or "").lower()
    return result if result in ("yes", "no") else None


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

def path_file(ticker: str, out_dir: Path = DATA_DIR) -> Path:
    return Path(out_dir) / f"{ticker}_path.csv"


def meta_file(ticker: str, out_dir: Path = DATA_DIR) -> Path:
    return Path(out_dir) / f"{ticker}_meta.json"


def write_path(rows: Sequence[tuple[int, float]], ticker: str,
               out_dir: Path = DATA_DIR) -> Path:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = path_file(ticker, out_dir)
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_step", "timestamp", "latent_probability"])
        for step, (ts, p) in enumerate(rows, start=1):
            writer.writerow([step, ts, f"{p:.6f}"])
    return out


def read_path(file: Path) -> list[float]:
    with Path(file).open() as fh:
        return [float(row["latent_probability"]) for row in csv.DictReader(fh)]


def write_meta(market: dict, ticker: str, source: str, interval_s: int,
               n_rows: int, out_dir: Path = DATA_DIR) -> Path:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    meta = {
        "ticker": ticker,
        "series_ticker": series_from_ticker(ticker),
        "event_ticker": market.get("event_ticker"),
        "title": market.get("title"),
        "subtitle": market.get("yes_sub_title") or market.get("subtitle"),
        "status": market.get("status"),
        "result": market_outcome(market),
        "open_time": market.get("open_time"),
        "close_time": market.get("close_time"),
        "expiration_time": market.get("expiration_time"),
        "volume": market_volume(market),
        "source": source,
        "interval_s": interval_s,
        "rows": n_rows,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = meta_file(ticker, out_dir)
    out.write_text(json.dumps(meta, indent=2) + "\n")
    return out


def read_meta(file: Path) -> dict:
    return json.loads(Path(file).read_text())


def discover_paths(data_dir: Path = DATA_DIR) -> list[tuple[Path, dict]]:
    """All fetched (path csv, meta) pairs; meta falls back to the ticker."""
    out = []
    for csv_file in sorted(Path(data_dir).glob("*_path.csv")):
        ticker = csv_file.name[: -len("_path.csv")]
        meta = meta_file(ticker, Path(data_dir))
        out.append((csv_file, read_meta(meta) if meta.exists() else {"ticker": ticker}))
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def fetch(ticker: str, *, source: str = "candles", interval_min: int = 60,
          start: str | None = None, end: str | None = None,
          out_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    market = get_market(ticker)
    if not market:
        raise KalshiError(f"market not found: {ticker}")
    raw_dir = Path(out_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{ticker}_market.json").write_text(json.dumps(market, indent=2))

    now = int(time.time())
    start_ts = parse_time(start) if start else parse_time(market["open_time"])
    end_ts = parse_time(end) if end else min(now, parse_time(market["close_time"]))
    if end_ts <= start_ts:
        raise KalshiError(f"empty window {start_ts}..{end_ts} for {ticker}")

    if source == "candles":
        candles = get_candlesticks(series_from_ticker(ticker), ticker,
                                   start_ts=start_ts, end_ts=end_ts,
                                   period_interval=interval_min)
        (raw_dir / f"{ticker}_candles_{interval_min}m.json").write_text(
            json.dumps(candles))
        rows = candles_to_path(candles)
    elif source == "trades":
        trades = get_trades(ticker, min_ts=start_ts, max_ts=end_ts)
        (raw_dir / f"{ticker}_trades.json").write_text(json.dumps(trades))
        rows = trades_to_path(trades, interval_min * 60)
    else:
        raise ValueError("source must be candles or trades")
    if not rows:
        raise KalshiError(f"no price observations for {ticker} in window")

    path = write_path(rows, ticker, out_dir)
    meta = write_meta(market, ticker, source, interval_min * 60, len(rows), out_dir)
    return path, meta


# --------------------------------------------------------------------------
# Backtest data: full trade tapes and top-of-book snapshots
# --------------------------------------------------------------------------

BACKTEST_DIR = REPO_ROOT / "data" / "kalshi_bt"
MANIFEST_COLUMNS = ["ticker", "event_ticker", "series_ticker", "outcome", "open_ts",
                    "close_ts", "tick", "trades_file", "quotes_file", "volume",
                    "n_trades", "title"]


def select_markets(markets: Sequence[dict], *, min_volume: float, max_volume: float,
                   per_event: int, max_events: int) -> list[dict]:
    """Pick the markets to backtest from one series' settled markets: a
    yes/no result, volume inside [min_volume, max_volume], `per_event`
    markets of each event, and the `max_events` most recently closed events.

    Within an event the pick is by a hash of the ticker, i.e. arbitrary but
    reproducible. It must not be by volume: in a ladder of strikes the
    busiest one is the strike the outcome ended up near, so "highest volume"
    selects markets whose price reversed late, which makes prices look
    miscalibrated and the flow look more toxic than it was. The volume floor
    is a liquidity filter and should stay low for the same reason."""
    by_event: dict[str, list[dict]] = {}
    for market in markets:
        if market_outcome(market) is None:
            continue
        if not (min_volume <= market_volume(market) <= max_volume):
            continue
        by_event.setdefault(market.get("event_ticker") or market["ticker"], []).append(market)
    events = sorted(by_event.items(),
                    key=lambda kv: (max(m["close_time"] for m in kv[1]), kv[0]),
                    reverse=True)[:max_events]
    chosen: list[dict] = []
    for _, group in events:
        group.sort(key=lambda m: hashlib.sha1(m["ticker"].encode()).hexdigest())
        chosen.extend(group[:per_event])
    return chosen


def write_backtest_market(market: dict, trades: Sequence[dict], candles: Sequence[dict],
                          out_dir: Path = BACKTEST_DIR) -> dict | None:
    """Write one market's <ticker>_trades.csv and <ticker>_quotes.csv and
    return its manifest row, or None when it has no usable trades."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ticker = market["ticker"]
    rows = trades_to_rows(trades)
    if not rows:
        return None
    trades_name = f"{ticker}_trades.csv"
    with (out_dir / trades_name).open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ts", "yes_price", "count", "taker_side"])
        for ts, price, count, side in rows:
            writer.writerow([f"{ts:.6f}", f"{price:.4f}", f"{count:.2f}", side])
    quotes = candles_to_quotes(candles)
    quotes_name = f"{ticker}_quotes.csv"
    with (out_dir / quotes_name).open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ts", "yes_bid", "yes_ask"])
        for ts, bid, ask in quotes:
            writer.writerow([ts, f"{bid:.4f}", f"{ask:.4f}"])
    return {
        "ticker": ticker,
        "event_ticker": market.get("event_ticker") or ticker,
        "series_ticker": series_from_ticker(ticker),
        "outcome": market_outcome(market),
        "open_ts": parse_time(market["open_time"]),
        "close_ts": parse_time(market["close_time"]),
        "tick": market_tick(market),
        "trades_file": trades_name,
        "quotes_file": quotes_name,
        "volume": market_volume(market),
        "n_trades": len(rows),
        "title": (market.get("title") or "").replace(",", ";").replace("\n", " "),
    }


def read_manifest(file: Path) -> list[dict]:
    with Path(file).open() as fh:
        return list(csv.DictReader(fh))


def write_manifest(rows: Sequence[dict], out_dir: Path = BACKTEST_DIR) -> Path:
    out = Path(out_dir) / "manifest.csv"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: r["ticker"]):
            writer.writerow({k: row[k] for k in MANIFEST_COLUMNS})
    return out


def collect(series: Sequence[str], *, days: float = 30.0, min_volume: float = 1000.0,
            max_volume: float = 300000.0, per_event: int = 1, max_events: int = 40,
            max_trade_pages: int = 40, out_dir: Path = BACKTEST_DIR,
            now: int | None = None, log=print) -> Path:
    """Download trade tapes, 1-minute quotes and results for settled markets
    of each series and (re)write the manifest. Markets already on disk are
    kept, so an interrupted run can simply be repeated."""
    out_dir = Path(out_dir)
    now = int(time.time()) if now is None else now
    manifest_path = out_dir / "manifest.csv"
    rows = {r["ticker"]: r for r in read_manifest(manifest_path)} if manifest_path.exists() else {}
    for name in series:
        markets = list_markets(series_ticker=name, status="settled", limit=1000,
                               max_pages=20, min_close_ts=int(now - days * 86400),
                               max_close_ts=now, mve_filter="exclude")
        chosen = select_markets(markets, min_volume=min_volume, max_volume=max_volume,
                                per_event=per_event, max_events=max_events)
        log(f"{name}: {len(markets)} settled markets, {len(chosen)} selected")
        for market in chosen:
            ticker = market["ticker"]
            if ticker in rows and (out_dir / rows[ticker]["trades_file"]).exists():
                continue
            try:
                trades = get_trades(ticker, max_pages=max_trade_pages, complete=True)
                open_ts = parse_time(market["open_time"])
                close_ts = parse_time(market["close_time"])
                if trades:
                    open_ts = min(open_ts, int(parse_time_precise(trades[0]["created_time"])))
                candles = get_candlesticks(name, ticker, start_ts=open_ts - 60,
                                           end_ts=close_ts + 60, period_interval=1)
            except KalshiError as err:
                log(f"  skip {ticker}: {err}")
                continue
            row = write_backtest_market(market, trades, candles, out_dir)
            if row is None:
                log(f"  skip {ticker}: no usable trades")
                continue
            rows[ticker] = row
            write_manifest(list(rows.values()), out_dir)
            log(f"  {ticker}: {row['n_trades']} trades, result {row['outcome']}")
    return write_manifest(list(rows.values()), out_dir)


def format_stats(stats: dict) -> str:
    if stats.get("steps", 0) < 3:
        return f"  steps={stats.get('steps', 0)} (too short for statistics)"
    return (
        f"  steps={stats['steps']}  p: {stats['p_first']:.2f} -> {stats['p_last']:.2f}"
        f"  [{stats['p_min']:.2f}, {stats['p_max']:.2f}]\n"
        f"  additive vol   {stats['additive_vol']:.4f}  (synthetic {stats['synthetic_additive_vol']:.4f})\n"
        f"  martingale vol {stats['martingale_vol']:.4f}  (synthetic {stats['synthetic_martingale_vol']:.4f})\n"
        f"  jump rate      {stats['jump_rate']:.4f}  (synthetic {stats['synthetic_jump_rate']:.4f})\n"
        f"  steps with a move {stats['move_share']:.2%}, at bounds {stats['at_bounds_share']:.2%}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="list markets (public)")
    p_list.add_argument("--series", help="series ticker, e.g. KXBTCD")
    p_list.add_argument("--event", help="event ticker")
    p_list.add_argument("--status", choices=["open", "closed", "settled", "unopened"])
    p_list.add_argument("--limit", type=int, default=50)
    p_list.add_argument("--pages", type=int, default=1)

    p_fetch = sub.add_parser("fetch", help="download one market's price path")
    p_fetch.add_argument("--ticker", required=True)
    p_fetch.add_argument("--source", choices=["candles", "trades"], default="candles")
    p_fetch.add_argument("--interval", type=int, default=60,
                         help="minutes per step (candles: 1, 60 or 1440)")
    p_fetch.add_argument("--start", help="RFC3339 or epoch; default market open")
    p_fetch.add_argument("--end", help="RFC3339 or epoch; default min(now, close)")
    p_fetch.add_argument("--out-dir", type=Path, default=DATA_DIR)

    p_stats = sub.add_parser("stats", help="statistics of fetched paths vs synthetic")
    p_stats.add_argument("--data-dir", type=Path, default=DATA_DIR)

    p_collect = sub.add_parser(
        "collect", help="download trade tapes and quotes for the backtest")
    p_collect.add_argument("--series", nargs="+", required=True)
    p_collect.add_argument("--days", type=float, default=30.0,
                           help="markets that closed in the last N days")
    p_collect.add_argument("--min-volume", type=float, default=1000.0,
                           help="liquidity floor in contracts; keep it low")
    p_collect.add_argument("--max-volume", type=float, default=300000.0)
    p_collect.add_argument("--per-event", type=int, default=1)
    p_collect.add_argument("--max-events", type=int, default=40)
    p_collect.add_argument("--max-trade-pages", type=int, default=40)
    p_collect.add_argument("--out-dir", type=Path, default=BACKTEST_DIR)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "collect":
            manifest = collect(args.series, days=args.days, min_volume=args.min_volume,
                               max_volume=args.max_volume, per_event=args.per_event,
                               max_events=args.max_events,
                               max_trade_pages=args.max_trade_pages, out_dir=args.out_dir)
            print(f"wrote {manifest} ({len(read_manifest(manifest))} markets)")
        elif args.cmd == "list":
            markets = list_markets(series_ticker=args.series, event_ticker=args.event,
                                   status=args.status, limit=args.limit,
                                   max_pages=args.pages)
            print(f"{'ticker':<40} {'status':<8} {'result':<6} {'volume':>8}  title")
            for m in markets:
                print(f"{m.get('ticker', ''):<40} {m.get('status', ''):<8} "
                      f"{(market_outcome(m) or '-'):<6} {m.get('volume', 0):>8}  "
                      f"{m.get('title', '')}")
            print(f"{len(markets)} markets")
        elif args.cmd == "fetch":
            path, meta = fetch(args.ticker, source=args.source,
                               interval_min=args.interval, start=args.start,
                               end=args.end, out_dir=args.out_dir)
            info = read_meta(meta)
            print(f"wrote {path} ({info['rows']} rows) and {meta}")
            print(f"  {info['title']}  status={info['status']} result={info['result']}")
            print(format_stats(path_stats(read_path(path))))
        elif args.cmd == "stats":
            pairs = discover_paths(args.data_dir)
            if not pairs:
                print(f"no *_path.csv under {args.data_dir}; run `fetch` first")
                return 1
            for csv_file, meta in pairs:
                print(f"{meta.get('ticker')}  {meta.get('title', '')}  "
                      f"result={meta.get('result')}")
                print(format_stats(path_stats(read_path(csv_file))))
    except KalshiError as err:
        print(f"kalshi: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
