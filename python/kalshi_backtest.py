"""Historical backtest on real Kalshi trade tapes.

Every other experiment in this repository simulates the order flow. This one
does not: `eventedge_backtest` (include/backtest.hpp) rests the market
maker's quotes in real markets and fills them only when a real trade shows
that somebody would have traded at our price. The settled outcome is the
only ground truth. The market's own price is a reference price, used to
place quotes and to measure markouts, and whether it was a good probability
is measured (section "calibration"), not assumed.

Data: `python3 python/kalshi.py collect --series ...` writes
data/kalshi_bt/manifest.csv. Then:

    python3 python/kalshi_backtest.py

Outputs (results/):
  backtest_markets.csv        the markets used (ticker, result, volume)
  backtest_spread.csv         quoted spread x queue assumption
  backtest_bias.csv           calibration bias sweep
  backtest_inventory.csv      inventory skew, at three biases
  backtest_latency.csv        stale information, and pausing after a fill
  backtest_fill_model.csv     sensitivity to the fill assumptions
  backtest_mechanics.csv      queue position, fee rounding, collateral
  backtest_by_series.csv      baseline policy by market family
  backtest_calibration.csv    market price vs outcome, by price bucket
  backtest_decomposition.png  where the P&L per contract comes from
  backtest_pnl_vs_bias.png    cost of a biased estimate on real flow
  backtest_calibration.png    was the market price a good probability?

Confidence intervals resample whole events (markets on one event share an
outcome), 2,000 bootstrap draws, seeded. All backtest logic lives in C++;
this script only runs configurations and aggregates.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "eventedge_backtest"
MANIFEST = REPO_ROOT / "data" / "kalshi_bt" / "manifest.csv"
RUN_DIR = REPO_ROOT / "data" / "backtest_runs"
RESULTS_DIR = REPO_ROOT / "results"

# The baseline policy. Quote size and the position limit are in contracts
# ($1 notional each); a 1 s reaction time; pessimistic queue position (a
# print at our price never fills us); no maker fee.
BASE = {
    "spread": 0.04, "bias": 0.0, "inventory-aversion": 0.0, "quote-size": 10.0,
    "max-inventory": 100.0, "latency": 1.0, "cooldown": 0.0, "touch-fill": 0.0,
    "queue-ahead": 0.0, "cross-fill": 1.0, "maker-fee": 0.0, "fee-round-up": 0.0,
}
SPREADS = [0.01, 0.02, 0.04, 0.06, 0.08, 0.12]
TOUCH_FILLS = [0.0, 0.5, 1.0]
BIASES = [-0.10, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10]
AVERSIONS = [0.0, 0.0002, 0.0005, 0.001, 0.002]
LATENCIES = [0.0, 1.0, 5.0, 30.0, 120.0]
COOLDOWNS = [0.0, 5.0, 30.0, 120.0, 600.0]
QUEUES_AHEAD = [0.0, 10.0, 50.0, 200.0, 1000.0]
KALSHI_MAKER_FEE = 0.0175
FINANCING_RATE = 0.05   # annual cost of the collateral, for the capital table
HORIZONS = [60, 600, 3600]
BOOTSTRAP_DRAWS = 2000
MAX_WORKERS = 4

# Chart colours: three categorical slots that stay distinguishable under
# colour-vision deficiency, text and grid in neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"


def run(overrides: dict | None = None, manifest: Path = MANIFEST) -> pd.DataFrame:
    """Run one policy over every market; one row per market. Cached on the
    policy and on the manifest's contents."""
    config = dict(BASE, **(overrides or {}))
    stamp = hashlib.sha1(Path(manifest).read_bytes()).hexdigest()[:10]
    key = hashlib.sha1(repr(sorted(config.items())).encode()).hexdigest()[:12]
    prefix = RUN_DIR / f"{stamp}_{key}"
    summary = Path(f"{prefix}_summary.csv")
    if not summary.exists():
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [str(BINARY), "--markets", str(manifest), "--out-prefix", str(prefix),
               "--horizons", ",".join(str(h) for h in HORIZONS)]
        for flag, value in config.items():
            cmd += [f"--{flag}", repr(float(value))]
        subprocess.run(cmd, check=True, capture_output=True)
    return pd.read_csv(summary)


def run_many(grid: list[dict], manifest: Path = MANIFEST) -> list[pd.DataFrame]:
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(lambda o: run(o, manifest), grid))


def check_identity(frame: pd.DataFrame) -> float:
    """The decomposition must rebuild the pre-fee P&L exactly."""
    gap = (frame["spread_capture"] + frame["markout_close"] + frame["settlement"]
           - frame["terminal_pnl"] - frame["fees"]).abs().max()
    if gap > 1e-9:
        raise AssertionError(f"P&L decomposition is off by {gap:.3e}")
    return float(gap)


def event_bootstrap(frame: pd.DataFrame, stat, draws: int = BOOTSTRAP_DRAWS,
                    seed: int = 20261208) -> tuple[float, float]:
    """95% interval for stat(frame), resampling events with replacement."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in frame.groupby("event_ticker", sort=True)]
    values = []
    for _ in range(draws):
        pick = rng.integers(0, len(groups), len(groups))
        values.append(stat(pd.concat([groups[i] for i in pick], ignore_index=True)))
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def ratio_interval(frame: pd.DataFrame, numerator: pd.Series, denominator: pd.Series,
                   draws: int = BOOTSTRAP_DRAWS, seed: int = 20261208
                   ) -> tuple[float, float, float]:
    """sum(numerator) / sum(denominator) with a 95% interval that resamples
    whole events. Per-event sums make each draw a single array lookup."""
    events = frame["event_ticker"].to_numpy()
    num = pd.Series(numerator.to_numpy(dtype=float)).groupby(events).sum().to_numpy()
    den = pd.Series(denominator.to_numpy(dtype=float)).groupby(events).sum().to_numpy()
    point = num.sum() / den.sum() if den.sum() > 0 else np.nan
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(num), (draws, len(num)))
    with np.errstate(divide="ignore", invalid="ignore"):
        values = num[pick].sum(axis=1) / den[pick].sum(axis=1)
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def summarise(frame: pd.DataFrame, label: dict) -> dict:
    """One policy -> one row: totals, per-contract terms and intervals."""
    check_identity(frame)
    ones = pd.Series(np.ones(len(frame)))
    row = dict(label)
    row["markets"] = len(frame)
    row["events"] = frame["event_ticker"].nunique()
    row["fills"] = int(frame["fill_count"].sum())
    row["contracts_filled"] = frame["volume_filled"].sum()
    row["share_of_market_volume"] = row["contracts_filled"] / frame["market_volume"].sum()
    row["pnl_total"] = frame["terminal_pnl"].sum()
    (row["pnl_per_market"], row["pnl_per_market_lo"],
     row["pnl_per_market_hi"]) = ratio_interval(frame, frame["terminal_pnl"], ones)
    row["markets_profitable"] = float((frame["terminal_pnl"] > 0).mean())
    row["mean_abs_terminal_inventory"] = frame["terminal_inventory"].abs().mean()
    columns = ["terminal_pnl", "spread_capture"] + [f"markout_{h}s" for h in HORIZONS] + [
        "markout_close", "settlement"]
    for column in columns:
        name = "pnl" if column == "terminal_pnl" else column
        point, lo, hi = ratio_interval(frame, 100.0 * frame[column], frame["volume_filled"])
        row[f"{name}_c"], row[f"{name}_c_lo"], row[f"{name}_c_hi"] = point, lo, hi
    # Collateral: what the position could lose at settlement, per market.
    row["peak_capital_per_market"] = frame["peak_capital"].mean()
    row["capital_dollar_days"] = frame["capital_seconds"].sum() / 86400.0
    peak = frame["peak_capital"].sum()
    row["return_on_peak_capital"] = frame["terminal_pnl"].sum() / peak if peak > 0 else np.nan
    row["financing_c"] = (100.0 * FINANCING_RATE * row["capital_dollar_days"] / 365.0
                          / row["contracts_filled"]) if row["contracts_filled"] > 0 else np.nan
    row["fees_c"] = (100.0 * frame["fees"].sum() / row["contracts_filled"]
                     if row["contracts_filled"] > 0 else np.nan)
    row["brier_mm"] = frame["brier_mm"].mean()
    row["brier_market"] = frame["brier_market"].mean()
    return row


def sweep(grid: list[dict], labels: list[dict], manifest: Path) -> pd.DataFrame:
    frames = run_many(grid, manifest)
    return pd.DataFrame([summarise(f, l) for f, l in zip(frames, labels)])


def calibration_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Market price against outcome. One observation per market: its mid
    halfway through its life (a time-averaged price would include the last
    minutes, when the price has all but become the outcome)."""
    edges = [0.0, 0.1, 0.25, 0.4, 0.6, 0.75, 0.9, 1.0]
    data = frame[frame["brier_samples"] > 0].copy()
    data["bucket"] = pd.cut(data["midlife_reference"], edges, include_lowest=True)
    rows = []
    for bucket, group in data.groupby("bucket", observed=True):
        n = len(group)
        rate = group["outcome"].mean()
        se = np.sqrt(max(rate * (1 - rate), 1e-12) / n)
        rows.append({"price_bucket": str(bucket), "markets": n,
                     "mean_price": group["midlife_reference"].mean(),
                     "resolved_yes": rate, "resolved_yes_se": se})
    return pd.DataFrame(rows)


def calibration_slope(frame: pd.DataFrame) -> dict:
    """Logistic fit logit P(Y=1) = a + b * logit(price) by Newton's method,
    with an event-bootstrap interval for b. b = 1, a = 0 is a calibrated market."""
    data = frame[frame["brier_samples"] > 0].copy()
    price = data["midlife_reference"].clip(0.005, 0.995)
    data["x"] = np.log(price / (1 - price))

    def fit(sample: pd.DataFrame) -> tuple[float, float]:
        x = np.column_stack([np.ones(len(sample)), sample["x"].to_numpy()])
        y = sample["outcome"].to_numpy(dtype=float)
        beta = np.array([0.0, 1.0])
        for _ in range(50):
            p = 1.0 / (1.0 + np.exp(-x @ beta))
            weight = np.clip(p * (1 - p), 1e-9, None)
            step = np.linalg.solve(x.T @ (x * weight[:, None]) + 1e-9 * np.eye(2),
                                   x.T @ (y - p))
            beta = beta + step
            if np.abs(step).max() < 1e-10:
                break
        return float(beta[0]), float(beta[1])

    a, b = fit(data)
    lo, hi = event_bootstrap(data, lambda f: fit(f)[1], draws=500)
    return {"alpha": a, "beta": b, "beta_lo": lo, "beta_hi": hi, "markets": len(data),
            "brier_midlife": float(((data["midlife_reference"] - data["outcome"]) ** 2).mean()),
            "brier_time_averaged": float(data["brier_market"].mean())}


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def plot_decomposition(table: pd.DataFrame, out: Path) -> None:
    """Per-contract P&L terms against quoted spread (pessimistic queue)."""
    data = table[table["touch_fill"] == 0.0].sort_values("spread")
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    series = [("spread_capture_c", "Spread capture", BLUE),
              ("markout_close_c", "Market move after the fill", ORANGE),
              ("settlement_c", "Settlement vs last price", AQUA)]
    width = 0.24
    for i, (column, name, colour) in enumerate(series):
        centre = x + (i - 1) * (width + 0.02)
        ax.bar(centre, data[column], width, color=colour, label=name)
        err = [data[column] - data[f"{column}_lo"], data[f"{column}_hi"] - data[column]]
        ax.errorbar(centre, data[column], yerr=err, fmt="none", ecolor=INK,
                    elinewidth=1, capsize=2)
    ax.plot(x, data["pnl_c"], color=INK, marker="o", markersize=6, linewidth=2,
            label="Net P&L")
    for xi, value in zip(x, data["pnl_c"]):
        ax.annotate(f"{value:+.1f}", (xi, value), textcoords="offset points",
                    xytext=(0, 10), ha="center", color=INK, fontsize=9,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"})
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{100 * s:g}¢" for s in data["spread"]])
    style(ax, "Quoted spread", "Cents per contract filled")
    ax.set_title("Where the P&L comes from: real Kalshi flow, quoting around the "
                 "market mid", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_bias(table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    colours = {0.0: BLUE, 1.0: ORANGE}
    names = {0.0: "Back of the queue (pessimistic)", 1.0: "Front of the queue (optimistic)"}
    for touch, group in table.groupby("touch_fill"):
        if touch not in colours:
            continue
        group = group.sort_values("bias")
        x = 100 * group["bias"]
        ax.fill_between(x, group["pnl_c_lo"], group["pnl_c_hi"],
                        color=colours[touch], alpha=0.15, linewidth=0)
        ax.plot(x, group["pnl_c"], color=colours[touch], marker="o",
                markersize=6, linewidth=2, label=names[touch])
    ax.axhline(0, color=MUTED, linewidth=1)
    style(ax, "Calibration bias of the estimate (cents, relative to the market mid)",
          "P&L, cents per contract filled")
    ax.set_xticks(100 * np.array(BIASES))
    ax.set_title("Cost of a biased estimate on real order flow "
                 "(4¢ spread, 95% CI by event)",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_calibration(table: pd.DataFrame, fit: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("perfectly calibrated", (0.80, 0.74), color=MUTED, fontsize=9, rotation=40)
    lo = np.clip(table["resolved_yes"] - 1.96 * table["resolved_yes_se"], 0, 1)
    hi = np.clip(table["resolved_yes"] + 1.96 * table["resolved_yes_se"], 0, 1)
    ax.errorbar(table["mean_price"], table["resolved_yes"],
                yerr=[table["resolved_yes"] - lo, hi - table["resolved_yes"]],
                color=BLUE, marker="o", markersize=7, linewidth=2, capsize=3)
    for (_, row), top in zip(table.iterrows(), hi):
        ax.annotate(f"n={int(row['markets'])}", (row["mean_price"], top),
                    textcoords="offset points", xytext=(0, 5), ha="center",
                    color=MUTED, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)
    style(ax, "Market mid halfway through the market's life", "Share that resolved YES")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_title(f"Was the market price a good probability?\n"
                 f"slope {fit['beta']:.2f} [{fit['beta_lo']:.2f}, {fit['beta_hi']:.2f}], "
                 f"{fit['markets']} markets", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args(argv)
    if not args.manifest.exists():
        print(f"No manifest at {args.manifest}. Collect data first:\n"
              "  python3 python/kalshi.py collect --series KXHIGHNY KXNBATOTAL ...")
        return 1
    if not BINARY.exists():
        print(f"Backtest binary missing at {BINARY}; build it first.")
        return 1
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 40)

    markets = pd.read_csv(args.manifest)
    markets[["ticker", "event_ticker", "series_ticker", "outcome", "open_ts", "close_ts",
             "volume", "n_trades"]].to_csv(RESULTS_DIR / "backtest_markets.csv", index=False)
    print(f"{len(markets)} markets, {markets['event_ticker'].nunique()} events, "
          f"{markets['series_ticker'].nunique()} series, "
          f"{int(markets['n_trades'].sum()):,} trades, "
          f"{markets['outcome'].eq('yes').mean():.0%} resolved YES")

    short = ["spread", "touch_fill", "contracts_filled", "share_of_market_volume",
             "pnl_per_market", "pnl_per_market_lo", "pnl_per_market_hi", "pnl_c",
             "spread_capture_c", "markout_60s_c", "markout_close_c", "settlement_c"]

    # 1. Quoted spread x queue assumption.
    grid = [{"spread": s, "touch-fill": t} for t in TOUCH_FILLS for s in SPREADS]
    labels = [{"spread": g["spread"], "touch_fill": g["touch-fill"]} for g in grid]
    spread_table = sweep(grid, labels, args.manifest)
    spread_table.to_csv(RESULTS_DIR / "backtest_spread.csv", index=False)
    print("\nSpread x queue assumption (cents per contract filled):")
    print(spread_table[short].round(3).to_string(index=False))
    plot_decomposition(spread_table, RESULTS_DIR / "backtest_decomposition.png")

    # 2. Calibration bias.
    grid = [{"bias": b, "touch-fill": t} for t in TOUCH_FILLS for b in BIASES]
    labels = [{"bias": g["bias"], "touch_fill": g["touch-fill"]} for g in grid]
    bias_table = sweep(grid, labels, args.manifest)
    bias_table.to_csv(RESULTS_DIR / "backtest_bias.csv", index=False)
    print("\nCalibration bias (4c spread):")
    print(bias_table[["bias", "touch_fill", "contracts_filled", "pnl_per_market",
                      "pnl_c", "pnl_c_lo", "pnl_c_hi", "spread_capture_c",
                      "markout_close_c", "settlement_c",
                      "mean_abs_terminal_inventory", "brier_mm",
                      "brier_market"]].round(4).to_string(index=False))
    plot_bias(bias_table, RESULTS_DIR / "backtest_pnl_vs_bias.png")

    # 3. Inventory skew at three biases.
    grid = [{"bias": b, "inventory-aversion": k} for b in (-0.06, 0.0, 0.06)
            for k in AVERSIONS]
    labels = [{"bias": g["bias"], "inventory_aversion": g["inventory-aversion"]}
              for g in grid]
    inventory_table = sweep(grid, labels, args.manifest)
    inventory_table.to_csv(RESULTS_DIR / "backtest_inventory.csv", index=False)
    print("\nInventory skew (P&L per market, dollars):")
    print(inventory_table.pivot(index="inventory_aversion", columns="bias",
                                values="pnl_per_market").round(2).to_string())
    print("contracts filled:")
    print(inventory_table.pivot(index="inventory_aversion", columns="bias",
                                values="contracts_filled").round(0).to_string())

    # 4. Speed. Latency ages the information behind a quote and delays the
    #    return of size that was taken; a cooldown only does the second. With
    #    the cooldown held at the longest latency, the latency rows isolate
    #    what stale information costs.
    grid = ([{"latency": l, "cooldown": max(LATENCIES)} for l in LATENCIES]
            + [{"cooldown": c} for c in COOLDOWNS])
    labels = ([{"experiment": "latency (cooldown 120 s)", "latency_s": g["latency"],
                "cooldown_s": g["cooldown"]} for g in grid[:len(LATENCIES)]]
              + [{"experiment": "cooldown (latency 1 s)", "latency_s": BASE["latency"],
                  "cooldown_s": g["cooldown"]} for g in grid[len(LATENCIES):]])
    latency_table = sweep(grid, labels, args.manifest)
    latency_table.to_csv(RESULTS_DIR / "backtest_latency.csv", index=False)
    print("\nSpeed:")
    print(latency_table[["experiment", "latency_s", "cooldown_s", "contracts_filled",
                         "pnl_per_market", "pnl_per_market_lo", "pnl_per_market_hi",
                         "pnl_c", "spread_capture_c", "markout_60s_c",
                         "markout_close_c"]].round(3).to_string(index=False))

    # 4b. How much do the fill assumptions matter?
    grid = [{"touch-fill": t, "cross-fill": c} for c in (1.0, 0.0) for t in (0.0, 1.0)]
    labels = [{"touch_fill": g["touch-fill"], "cross_fill": int(g["cross-fill"])}
              for g in grid]
    fill_table = sweep(grid, labels, args.manifest)
    fill_table.to_csv(RESULTS_DIR / "backtest_fill_model.csv", index=False)
    print("\nFill model:")
    print(fill_table[["touch_fill", "cross_fill", "fills", "contracts_filled",
                      "pnl_per_market", "pnl_c", "spread_capture_c",
                      "markout_close_c"]].round(3).to_string(index=False))

    # 4c. Market mechanics: a real queue, Kalshi's fee with its rounding, and
    #     the collateral the position ties up.
    grid, labels = [], []
    for spread in (0.01, 0.02, 0.04):
        grid.append({"spread": spread})
        labels.append({"experiment": "queue", "spread": spread, "queue": "back (never)"})
        for q in reversed(QUEUES_AHEAD):
            grid.append({"spread": spread, "touch-fill": 1.0, "queue-ahead": q})
            labels.append({"experiment": "queue", "spread": spread,
                           "queue": f"{q:g} ahead" if q else "front (0 ahead)"})
    for name, extra in (("no fee", {}),
                        ("1.75% maker fee", {"maker-fee": KALSHI_MAKER_FEE}),
                        ("1.75% maker fee, rounded up per fill",
                         {"maker-fee": KALSHI_MAKER_FEE, "fee-round-up": 1.0})):
        grid.append(extra)
        labels.append({"experiment": "fee", "spread": BASE["spread"], "queue": name})
    mechanics = sweep(grid, labels, args.manifest)
    mechanics.to_csv(RESULTS_DIR / "backtest_mechanics.csv", index=False)
    print("\nMechanics (queue position; fees):")
    print(mechanics[["experiment", "spread", "queue", "contracts_filled", "pnl_per_market",
                     "pnl_c", "pnl_c_lo", "pnl_c_hi", "fees_c"]].round(3).to_string(index=False))
    base_row = mechanics[mechanics["queue"] == "no fee"].iloc[0]
    print(f"\nCollateral at the baseline: peak ${base_row['peak_capital_per_market']:.2f} "
          f"per market, {base_row['capital_dollar_days']:.0f} dollar-days in total, "
          f"return on peak capital {base_row['return_on_peak_capital']:.1%}, "
          f"financing at {FINANCING_RATE:.0%} a year = "
          f"{base_row['financing_c']:.4f} cents per contract")

    # 5. Baseline by market family, and with Kalshi's maker fee where charged.
    baseline = run({}, args.manifest)
    rows = [summarise(group, {"series_ticker": name})
            for name, group in baseline.groupby("series_ticker")]
    rows.append(summarise(baseline, {"series_ticker": "ALL"}))
    rows.append(summarise(run({"maker-fee": 0.0175}, args.manifest),
                          {"series_ticker": "ALL, 1.75% maker fee"}))
    by_series = pd.DataFrame(rows)
    by_series.to_csv(RESULTS_DIR / "backtest_by_series.csv", index=False)
    print("\nBaseline by series:")
    print(by_series[["series_ticker", "markets", "contracts_filled", "pnl_per_market",
                     "pnl_c", "spread_capture_c", "markout_close_c", "settlement_c",
                     "brier_market"]].round(3).to_string(index=False))

    # 6. Was the market price a good probability?
    calibration = calibration_table(baseline)
    fit = calibration_slope(baseline)
    calibration.to_csv(RESULTS_DIR / "backtest_calibration.csv", index=False)
    print("\nMarket price vs outcome:")
    print(calibration.round(3).to_string(index=False))
    print({k: round(v, 3) for k, v in fit.items()})
    plot_calibration(calibration, fit, RESULTS_DIR / "backtest_calibration.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
