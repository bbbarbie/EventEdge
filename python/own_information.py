"""Can a market maker with its own information beat the calibrated crowd?

Everything so far says a market maker that follows the market loses. The
backtest cannot test the alternative, because it has no source of information
other than the market. The simulator can: against the crowd calibrated to real
Kalshi flow (docs/crowd_book.md), give the market maker its own estimate of the
probability and vary how good it is.

The estimate is the truth plus a persistent error (the same persistence as the
crowd's), independent of the crowd's errors. Questions:
  1. How accurate must it be to make money, and at what spread?
  2. Should it also listen to the market (shrink toward the crowd's mid)?
  3. What does it cost to be late with it?

Outputs:
    results/own_information.csv           accuracy x spread x market weight
    results/own_information_latency.csv   latency at a fixed accuracy
    results/own_information.png
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import calibrate_flow

REPO_ROOT = Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "eventedge"
RESULTS_DIR = REPO_ROOT / "results"
PARAMS_FILE = RESULTS_DIR / "flow_calibration_book_params.csv"

NUM_SEEDS = 100
FIRST_SEED = 5000            # not the seeds the calibration saw
MAX_WORKERS = 4
NOISES = [0.005, 0.01, 0.02, 0.03, 0.04, 0.06]
SPREADS = [0.01, 0.02, 0.04, 0.08, 0.12]
MARKET_WEIGHTS = [0.0, 0.5]
LATENCIES = [0, 1, 2, 4, 8]
LATENCY_NOISE = 0.01
LATENCY_SPREAD = 0.04

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#8a63d2"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
KEEP = ["edge_pnl", "terminal_pnl", "contracts_filled", "informed_contracts",
        "crowd_contracts", "crowd_edge", "market_mse", "mm_mse"]


def calibrated_flags() -> tuple[list[str], float]:
    """The calibrated market, minus the market maker's own estimator, and the
    persistence of the crowd's errors."""
    params = pd.read_csv(PARAMS_FILE).set_index("parameter")["calibrated"]
    calibrate_flow.PARAMETERS = calibrate_flow.BOOK_PARAMETERS
    theta = np.array([params[p[0]] for p in calibrate_flow.BOOK_PARAMETERS])
    fixed = list(calibrate_flow.BOOK_FIXED)
    at = fixed.index("--mm-estimator")
    del fixed[at:at + 2]
    flags = calibrate_flow.param_flags(theta)
    at = flags.index("--mm-latency")          # set per cell instead
    del flags[at:at + 2]
    return fixed + flags, float(params["crowd_persistence"])


def run_sim(flags: list[str], seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "r"
        subprocess.run([str(BINARY), "--seed", str(seed), "--out-prefix", str(prefix),
                        *flags], check=True, capture_output=True)
        row = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
    return {key: float(row[key]) for key in KEEP}


def run_grid(cells: list[dict]) -> pd.DataFrame:
    jobs = [(cell, seed) for cell in cells
            for seed in range(FIRST_SEED, FIRST_SEED + NUM_SEEDS)]

    def work(job):
        cell, seed = job
        labels = {k: v for k, v in cell.items() if k != "flags"}
        return {**labels, "seed": seed, **run_sim(cell["flags"], seed)}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return pd.DataFrame(list(pool.map(work, jobs)))


def mean_ci(values: pd.Series) -> tuple[float, float, float]:
    mean = float(values.mean())
    half = 1.96 * float(values.std(ddof=1)) / np.sqrt(len(values))
    return mean, mean - half, mean + half


def summarise(runs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, group in runs.groupby(by, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        edge, lo, hi = mean_ci(group["edge_pnl"])
        terminal, t_lo, t_hi = mean_ci(group["terminal_pnl"])
        contracts = group["contracts_filled"].sum()
        crowd = group["crowd_contracts"].sum()
        rows.append({
            **dict(zip(by, key)), "seeds": len(group),
            "edge_pnl": edge, "edge_pnl_lo": lo, "edge_pnl_hi": hi,
            "terminal_pnl": terminal, "terminal_pnl_lo": t_lo, "terminal_pnl_hi": t_hi,
            "contracts_per_market": group["contracts_filled"].mean(),
            "edge_c_per_contract": 100 * group["edge_pnl"].sum() / contracts if contracts else np.nan,
            "informed_share_of_contracts": group["informed_contracts"].sum() / contracts if contracts else np.nan,
            "share_of_volume": contracts / (contracts + crowd),
            "estimate_rmse_c": 100 * np.sqrt(group["mm_mse"].mean()),
            "market_rmse_c": 100 * np.sqrt(group["market_mse"].mean()),
            "crowd_edge_c_per_contract": 100 * group["crowd_edge"].sum() / crowd if crowd else np.nan,
        })
    return pd.DataFrame(rows)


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


def plot(table: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    shown = [0.02, 0.04, 0.08, 0.12]
    colours = dict(zip(shown, (BLUE, ORANGE, AQUA, VIOLET)))
    follower = table[table["policy"] == "market"].set_index("spread")
    for ax, weight in zip(axes, MARKET_WEIGHTS):
        ax.axhline(0, color=INK, linewidth=0.8)
        panel = table[(table["policy"] == "own") & np.isclose(table["market_weight"], weight)]
        for spread in shown:
            line = panel[np.isclose(panel["spread"], spread)].sort_values("noise")
            x = 100 * line["noise"]
            ax.fill_between(x, line["edge_pnl_lo"], line["edge_pnl_hi"],
                            color=colours[spread], alpha=0.12, linewidth=0)
            ax.plot(x, line["edge_pnl"], color=colours[spread], linewidth=2, marker="o",
                    markersize=6, label=f"{100 * spread:.0f}c spread")
            # What following the market earns at the same spread.
            ax.plot([100 * NOISES[-1] + 0.35], [follower.loc[spread, "edge_pnl"]],
                    marker="D", markersize=7, color=colours[spread], markeredgecolor="white")
        ax.annotate("market\nfollower", xy=(100 * NOISES[-1] + 0.35, ax.get_ylim()[0]),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=MUTED)
        ax.set_xticks([100 * n for n in NOISES])
        title = ("Own estimate only" if weight == 0.0
                 else f"Own estimate, {weight:.0%} weight on the market's mid")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        style(ax, "Error of the market maker's own estimate (cents, s.d.)",
              "Edge P&L per market" if ax is axes[0] else "")
    axes[0].legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    if not BINARY.exists() or not PARAMS_FILE.exists():
        print("Build the simulator and run calibrate_flow.py --process book first.",
              file=sys.stderr)
        return 1
    pd.set_option("display.width", 240, "display.max_columns", 30)
    base, persistence = calibrated_flags()
    own = ["--mm-estimator", "signal", "--noise-mm-persistence", f"{persistence:.4f}"]

    cells = [{"policy": "market", "noise": np.nan, "market_weight": 1.0, "spread": spread,
              "flags": [*base, "--mm-estimator", "market", "--mm-latency", "0",
                        "--spread", str(spread)]} for spread in SPREADS]
    for weight in MARKET_WEIGHTS:
        for noise in NOISES:
            for spread in SPREADS:
                cells.append({"policy": "own", "noise": noise, "market_weight": weight,
                              "spread": spread,
                              "flags": [*base, *own, "--noise-mm", str(noise),
                                        "--mm-market-weight", str(weight),
                                        "--mm-latency", "0", "--spread", str(spread)]})
    table = summarise(run_grid(cells), ["policy", "market_weight", "noise", "spread"])
    table.to_csv(RESULTS_DIR / "own_information.csv", index=False)
    shown = ["policy", "market_weight", "noise", "spread", "edge_pnl", "edge_pnl_lo",
             "edge_pnl_hi", "terminal_pnl", "contracts_per_market", "edge_c_per_contract",
             "share_of_volume", "estimate_rmse_c", "market_rmse_c"]
    print("Own information against the calibrated crowd:")
    print(table[shown].round(3).to_string(index=False))

    cells = [{"latency": latency, "market_weight": weight,
              "flags": [*base, *own, "--noise-mm", str(LATENCY_NOISE),
                        "--mm-market-weight", str(weight), "--mm-latency", str(latency),
                        "--spread", str(LATENCY_SPREAD)]}
             for weight in MARKET_WEIGHTS for latency in LATENCIES]
    latency_table = summarise(run_grid(cells), ["market_weight", "latency"])
    latency_table.to_csv(RESULTS_DIR / "own_information_latency.csv", index=False)
    print(f"\nLatency, own estimate with a {100 * LATENCY_NOISE:.0f}c error, "
          f"{100 * LATENCY_SPREAD:.0f}c spread:")
    print(latency_table[["market_weight", "latency", "edge_pnl", "edge_pnl_lo",
                         "edge_pnl_hi", "contracts_per_market",
                         "edge_c_per_contract"]].round(3).to_string(index=False))

    plot(table, RESULTS_DIR / "own_information.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
