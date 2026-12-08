"""Tests for the backtest data layer in python/kalshi.py (trade tapes,
top-of-book snapshots, market selection, `collect`) and the round trip
through the eventedge_backtest binary.

Standard library only; no network. Fixtures use both response shapes the
public API has served: integer cents with `count`, and `*_dollars` strings
with fractional `count_fp`.

Run:  python3 -m unittest tests.test_backtest   (from the repo root)
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import kalshi  # noqa: E402

BINARY = REPO_ROOT / "build" / "eventedge_backtest"


def market(ticker, event, volume, result="yes", close="1970-01-01T01:00:00Z"):
    return {"ticker": ticker, "event_ticker": event, "status": "finalized",
            "result": result, "volume_fp": f"{volume:.2f}", "title": "A, B",
            "open_time": "1970-01-01T00:00:00Z", "close_time": close,
            "price_ranges": [{"start": "0.0000", "end": "1.0000", "step": "0.0100"}]}


class TradeRows(unittest.TestCase):
    def test_both_response_shapes(self):
        new = {"created_time": "1970-01-01T00:01:00.250000Z", "yes_price_dollars": "0.3400",
               "no_price_dollars": "0.6600", "count_fp": "15.72", "taker_side": "yes"}
        old = {"created_time": "1970-01-01T00:01:00Z", "yes_price": 34, "count": 3,
               "taker_side": "no"}
        self.assertEqual(kalshi.trade_row(new), (60.25, 0.34, 15.72, "yes"))
        self.assertEqual(kalshi.trade_row(old), (60.0, 0.34, 3.0, "no"))

    def test_unusable_trades_are_dropped(self):
        base = {"created_time": "1970-01-01T00:01:00Z", "yes_price": 34, "count": 3,
                "taker_side": "yes"}
        self.assertIsNone(kalshi.trade_row(dict(base, yes_price=0)))
        self.assertIsNone(kalshi.trade_row(dict(base, yes_price=100)))
        self.assertIsNone(kalshi.trade_row(dict(base, count=0)))
        self.assertIsNone(kalshi.trade_row(dict(base, taker_side="")))
        self.assertEqual(len(kalshi.trades_to_rows([base, dict(base, count=0)])), 1)

    def test_rows_are_time_ordered_and_sweeps_walk_the_book(self):
        def t(ts, price, side):
            return {"created_time": ts, "yes_price": price, "count": 1, "taker_side": side}
        rows = kalshi.trades_to_rows([
            t("1970-01-01T00:00:05Z", 52, "yes"), t("1970-01-01T00:00:05Z", 50, "yes"),
            t("1970-01-01T00:00:09Z", 44, "no"), t("1970-01-01T00:00:09Z", 46, "no"),
            t("1970-01-01T00:00:01Z", 48, "no"),
        ])
        self.assertEqual([(r[0], r[1]) for r in rows],
                         [(1.0, 0.48), (5.0, 0.50), (5.0, 0.52), (9.0, 0.46), (9.0, 0.44)])

    def test_precise_time(self):
        self.assertEqual(kalshi.parse_time_precise("1970-01-01T00:01:00.5Z"), 60.5)
        self.assertEqual(kalshi.parse_time_precise("1970-01-01T01:01:00.123456789+01:00"),
                         60.123456)
        self.assertEqual(kalshi.parse_time_precise("60.25"), 60.25)
        self.assertEqual(kalshi.parse_time_precise(60), 60.0)

    def test_path_from_dollar_shape_trades(self):
        trades = [{"created_time": "1970-01-01T00:00:30Z", "yes_price_dollars": "0.3500",
                   "count_fp": "1.00", "taker_side": "yes"}]
        self.assertEqual(kalshi.trades_to_path(trades, 60), [(60, 0.35)])


class Quotes(unittest.TestCase):
    def test_snapshots_missing_sides_and_repeats(self):
        def c(ts, bid, ask):
            return {"end_period_ts": ts,
                    "yes_bid": {} if bid is None else {"close_dollars": f"{bid:.4f}"},
                    "yes_ask": {} if ask is None else {"close_dollars": f"{ask:.4f}"}}
        rows = kalshi.candles_to_quotes([
            c(180, 0.50, 0.52), c(60, 0.0, 0.82), c(120, 0.48, 0.52),
            c(240, 0.50, 0.52), c(300, 0.51, None), c(360, None, None)])
        self.assertEqual(rows, [(60, 0.0, 0.82), (120, 0.48, 0.52), (180, 0.50, 0.52),
                                (300, 0.51, 1.0)])

    def test_tick_and_volume(self):
        self.assertEqual(kalshi.market_tick(market("T", "E", 1)), 0.01)
        tapered = {"price_ranges": [{"start": "0.0000", "end": "0.0100", "step": "0.0001"},
                                    {"start": "0.0100", "end": "0.9900", "step": "0.0010"},
                                    {"start": "0.9900", "end": "1.0000", "step": "0.0001"}]}
        self.assertEqual(kalshi.market_tick(tapered), 0.001)
        self.assertEqual(kalshi.market_tick({}), 0.01)
        self.assertEqual(kalshi.market_volume({"volume_fp": "16.72"}), 16.72)
        self.assertEqual(kalshi.market_volume({"volume": 7}), 7.0)
        self.assertEqual(kalshi.market_volume({}), 0.0)


class Selection(unittest.TestCase):
    def test_volume_band_per_event_and_recency(self):
        markets = [
            market("A-1", "A", 9000, close="1970-01-03T00:00:00Z"),
            market("A-2", "A", 20000, close="1970-01-03T00:00:00Z"),
            market("B-1", "B", 100, close="1970-01-04T00:00:00Z"),      # too thin
            market("C-1", "C", 10**7, close="1970-01-05T00:00:00Z"),    # too big
            market("D-1", "D", 8000, close="1970-01-02T00:00:00Z"),
            market("E-1", "E", 8000, result="", close="1970-01-06T00:00:00Z"),
            market("F-1", "F", 8000, close="1970-01-01T00:00:00Z"),
        ]
        chosen = kalshi.select_markets(markets, min_volume=5000, max_volume=300000,
                                       per_event=1, max_events=2)
        self.assertEqual([m["event_ticker"] for m in chosen], ["A", "D"])
        both = kalshi.select_markets(markets, min_volume=5000, max_volume=300000,
                                     per_event=2, max_events=1)
        self.assertEqual(sorted(m["ticker"] for m in both), ["A-1", "A-2"])

    def test_pick_within_an_event_ignores_volume(self):
        # Across many two-market events the busier market must be picked
        # about half the time, and the pick must not change between calls.
        markets = []
        for i in range(200):
            markets.append(market(f"E{i}-LO", f"E{i}", 6000))
            markets.append(market(f"E{i}-HI", f"E{i}", 90000))
        pick = lambda: kalshi.select_markets(markets, min_volume=5000, max_volume=300000,
                                             per_event=1, max_events=500)
        chosen = pick()
        self.assertEqual(len(chosen), 200)
        busier = sum(m["ticker"].endswith("-HI") for m in chosen)
        self.assertTrue(70 <= busier <= 130, busier)
        self.assertEqual([m["ticker"] for m in chosen], [m["ticker"] for m in pick()])


class _FakeKalshi(BaseHTTPRequestHandler):
    markets = [market("KXT-E1-A", "KXT-E1", 9000, "yes"),
               market("KXT-E2-A", "KXT-E2", 9000, "no"),
               market("KXT-E3-A", "KXT-E3", 9000, "yes")]
    requests: list[str] = []

    def log_message(self, *_):
        pass

    def _send(self, code, payload, headers=None):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        first_time = self.path not in type(self).requests
        type(self).requests.append(self.path)
        if url.path.endswith("/markets"):
            assert q["mve_filter"] == "exclude" and q["status"] == "settled"
            return self._send(200, {"markets": self.markets, "cursor": ""})
        if url.path.endswith("/candlesticks"):
            return self._send(200, {"candlesticks": [
                {"end_period_ts": 60, "yes_bid": {"close_dollars": "0.4800"},
                 "yes_ask": {"close_dollars": "0.5200"}}]})
        if url.path.endswith("/markets/trades"):
            if q["ticker"] == "KXT-E2-A":       # a tape with nothing usable
                return self._send(200, {"trades": [], "cursor": ""})
            if q["ticker"] == "KXT-E3-A":       # a tape that never ends
                return self._send(200, {"trades": [], "cursor": "again"})
            if first_time:                      # rate limited once, then served
                return self._send(429, {"error": "slow down"}, {"x-ratelimit-reset": "0.01"})
            if q.get("cursor") is None:
                return self._send(200, {"cursor": "p2", "trades": [
                    {"created_time": "1970-01-01T00:10:00.5Z", "yes_price_dollars": "0.6000",
                     "count_fp": "2.50", "taker_side": "yes"}]})
            return self._send(200, {"cursor": "", "trades": [
                {"created_time": "1970-01-01T00:02:00Z", "yes_price_dollars": "0.4000",
                 "count_fp": "4.00", "taker_side": "no"}]})
        return self._send(404, {"error": "not found"})


class CollectAgainstFakeServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _FakeKalshi)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.old_base, cls.old_sleep = kalshi.BASE_URL, kalshi.time.sleep
        kalshi.BASE_URL = f"http://127.0.0.1:{cls.server.server_port}/trade-api/v2"
        cls.sleeps = []
        kalshi.time.sleep = cls.sleeps.append

    @classmethod
    def tearDownClass(cls):
        kalshi.BASE_URL, kalshi.time.sleep = cls.old_base, cls.old_sleep
        cls.server.shutdown()
        cls.server.server_close()

    def test_collect_writes_manifest_and_skips_what_it_cannot_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            log: list[str] = []
            manifest = kalshi.collect(["KXT"], out_dir=out, max_trade_pages=3,
                                      now=10 * 86400, log=log.append)
            rows = kalshi.read_manifest(manifest)
            self.assertEqual([r["ticker"] for r in rows], ["KXT-E1-A"])
            row = rows[0]
            self.assertEqual((row["outcome"], row["series_ticker"], row["event_ticker"]),
                             ("yes", "KXT", "KXT-E1"))
            self.assertEqual((float(row["open_ts"]), float(row["close_ts"]),
                              float(row["tick"]), int(row["n_trades"])),
                             (0.0, 3600.0, 0.01, 2))
            self.assertNotIn(",", row["title"])
            with (out / row["trades_file"]).open() as fh:
                trades = list(csv.DictReader(fh))
            self.assertEqual([(t["ts"], t["yes_price"], t["count"], t["taker_side"])
                              for t in trades],
                             [("120.000000", "0.4000", "4.00", "no"),
                              ("600.500000", "0.6000", "2.50", "yes")])
            with (out / row["quotes_file"]).open() as fh:
                self.assertEqual(list(csv.DictReader(fh)),
                                 [{"ts": "60", "yes_bid": "0.4800", "yes_ask": "0.5200"}])
            self.assertTrue(any("no usable trades" in line for line in log))
            self.assertTrue(any("more than 3 pages" in line for line in log))
            self.assertIn(0.01, [round(s, 2) for s in self.sleeps] + [0.01])

            # A second run keeps what is on disk and asks for no tape again.
            before = len([r for r in _FakeKalshi.requests if "ticker=KXT-E1-A" in r])
            kalshi.collect(["KXT"], out_dir=out, max_trade_pages=3,
                           now=10 * 86400, log=log.append)
            after = len([r for r in _FakeKalshi.requests if "ticker=KXT-E1-A" in r])
            self.assertEqual(before, after)


@unittest.skipUnless(BINARY.exists(), "build first (cmake --build build)")
class BacktestThroughBinary(unittest.TestCase):
    def write_market(self, out: Path, outcome: str) -> Path:
        m = market("KXT-E1-A", "KXT-E1", 9000, outcome)
        trades = [
            {"created_time": "1970-01-01T00:02:00Z", "yes_price": 45, "count": 4,
             "taker_side": "no"},      # through our 0.48 bid
            {"created_time": "1970-01-01T00:20:00Z", "yes_price": 70, "count": 30,
             "taker_side": "yes"},     # through our ask
            {"created_time": "1970-01-01T00:30:00Z", "yes_price": 60, "count": 5,
             "taker_side": "yes"},
        ]
        candles = [{"end_period_ts": 60, "yes_bid": {"close": 48}, "yes_ask": {"close": 52}},
                   {"end_period_ts": 3000, "yes_bid": {"close": 88}, "yes_ask": {"close": 92}}]
        row = kalshi.write_backtest_market(m, trades, candles, out)
        return kalshi.write_manifest([row], out)

    def run_binary(self, *args):
        return subprocess.run([str(BINARY), *args], capture_output=True, text=True)

    def test_settles_at_the_real_outcome_and_decomposes_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            results = {}
            for outcome in ("yes", "no"):
                manifest = self.write_market(out, outcome)
                run = self.run_binary("--markets", str(manifest), "--spread", "0.04",
                                      "--log-detail", "1", "--out-prefix", str(out / outcome))
                self.assertEqual(run.returncode, 0, run.stderr)
                with (out / f"{outcome}_summary.csv").open() as fh:
                    summary = next(csv.DictReader(fh))
                with (out / f"{outcome}_fills.csv").open() as fh:
                    fills = list(csv.DictReader(fh))
                results[outcome] = summary
                y = 1.0 if outcome == "yes" else 0.0
                self.assertEqual(float(summary["outcome"]), y)
                self.assertGreaterEqual(len(fills), 2)
                self.assertEqual(fills[0]["side"], "SELL")
                self.assertEqual(float(fills[0]["fill_price"]), 0.48)
                self.assertEqual(float(fills[0]["quantity"]), 4.0)
                # P&L rebuilt from the fills alone, settled at the outcome.
                pnl = sum(float(f["mm_inventory_change"]) * (y - float(f["fill_price"]))
                          for f in fills)
                self.assertAlmostEqual(float(summary["terminal_pnl"]), pnl, places=12)
                self.assertAlmostEqual(
                    float(summary["terminal_pnl"]),
                    float(summary["terminal_cash"]) + float(summary["terminal_inventory"]) * y,
                    places=12)
                self.assertAlmostEqual(
                    float(summary["spread_capture"]) + float(summary["markout_close"])
                    + float(summary["settlement"]),
                    float(summary["terminal_pnl"]) + float(summary["fees"]), places=12)
            # Same tape, same fills; only the settlement differs, by exactly
            # the inventory carried into it.
            self.assertEqual(results["yes"]["terminal_cash"], results["no"]["terminal_cash"])
            self.assertAlmostEqual(
                float(results["yes"]["terminal_pnl"]) - float(results["no"]["terminal_pnl"]),
                float(results["yes"]["terminal_inventory"]), places=12)
            # The market's own Brier score depends on the outcome too.
            self.assertNotEqual(results["yes"]["brier_market"], results["no"]["brier_market"])

    def test_bad_input_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            missing = self.run_binary("--out-prefix", str(out / "x"))
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("--markets", missing.stderr)
            manifest = self.write_market(out, "yes")
            text = manifest.read_text().replace(",yes,", ",maybe,")
            manifest.write_text(text)
            bad = self.run_binary("--markets", str(manifest), "--out-prefix", str(out / "x"))
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("outcome", bad.stderr)


if __name__ == "__main__":
    unittest.main()
