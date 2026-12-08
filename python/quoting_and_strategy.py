"""Two questions about the simulator's behavioural assumptions.

1. Quoting rule. The original market maker quotes estimate +/- half a fixed
   spread. A Glosten-Milgrom market maker instead sets each quote where it
   equals the expected value of the contract *given that the quote is hit*,
   plus a markup (--mm-quote gm --gm-markup X). Does pricing in the news in
   a fill beat a fixed spread at the same volume, and what survives a bias?

2. Strategic informed traders. The original informed trader hits any quote
   with 2c of edge, forever. Give the informed side a position limit
   (--informed-capacity) and let it ration that capacity, taking only the
   best prices it expects to see before the close
   (--informed-strategy strategic). How much more does it extract, and from
   which market makers?

All runs use the martingale process. P&L is the edge P&L (fills marked at the
latent probability when they happen), which leaves out settlement luck.
Seeds are shared by every cell, so comparisons between cells are paired.

Outputs:
    results/quoting_rule_frontier.csv      edge vs volume, three quoting rules
    results/quoting_rule_bias.csv          the same rules under calibration bias
    results/quoting_rule.png
    results/strategic_informed.csv         informed profit by capacity and strategy
    results/strategic_informed_vs_mm.csv   ... against each kind of market maker
    results/strategic_informed.png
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

REPO_ROOT = Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "eventedge"
RESULTS_DIR = REPO_ROOT / "results"

NUM_STEPS = 2000
QUOTING_SEEDS = 30
STRATEGY_SEEDS = 40
MAX_WORKERS = 4
FIXED = ["--prob-process", "martingale", "--initial-prob", "0.5",
         "--steps", str(NUM_STEPS), "--log-detail", "0"]

INFORMED_FRACTIONS = [0.1, 0.3, 0.5]
SIGNAL_SPREADS = [0.01, 0.02, 0.04, 0.06, 0.08]
FILTER_SPREADS = [0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08]
GM_MARKUPS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06]
BIASES = [0.0, 0.02, 0.05, 0.10]
CAPACITIES = [50, 200]

RULES = {
    "signal": "Fixed spread around the latest signal",
    "filter": "Fixed spread around the Bayesian estimate",
    "gm": "Glosten-Milgrom quotes plus a markup",
}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
RULE_COLOURS = {"signal": BLUE, "filter": ORANGE, "gm": AQUA}

KEEP = ["fill_count", "edge_pnl", "mean_quoted_spread", "informed_fill_count",
        "informed_trade_count", "informed_profit", "informed_position"]


def run_sim(flags: list[str], seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "r"
        subprocess.run([str(BINARY), "--seed", str(seed), "--out-prefix", str(prefix),
                        *FIXED, *flags], check=True, capture_output=True)
        row = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
    return {key: float(row[key]) for key in KEEP}


def run_grid(cells: list[dict], seeds: int) -> pd.DataFrame:
    """One row per (cell, seed). Each cell is a dict of labels plus "flags"."""
    jobs = [(cell, seed) for cell in cells for seed in range(seeds)]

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
    for key, group in runs.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        edge, edge_lo, edge_hi = mean_ci(group["edge_pnl"])
        profit, profit_lo, profit_hi = mean_ci(group["informed_profit"])
        fills = group["fill_count"].sum()
        trades = group["informed_trade_count"].sum()
        rows.append({
            **dict(zip(by, key)),
            "seeds": len(group),
            "edge_pnl": edge, "edge_pnl_lo": edge_lo, "edge_pnl_hi": edge_hi,
            "fills_per_run": group["fill_count"].mean(),
            "edge_c_per_fill": 100 * group["edge_pnl"].sum() / fills if fills else np.nan,
            "mean_quoted_spread_c": 100 * group["mean_quoted_spread"].mean(),
            "informed_share_of_fills": group["informed_fill_count"].sum() / fills if fills else np.nan,
            "informed_profit": profit, "informed_profit_lo": profit_lo,
            "informed_profit_hi": profit_hi,
            "informed_trades_per_run": group["informed_trade_count"].mean(),
            "informed_profit_c_per_trade": 100 * group["informed_profit"].sum() / trades if trades else np.nan,
            "informed_abs_position": group["informed_position"].abs().mean(),
        })
    return pd.DataFrame(rows)


def quoting_flags(rule: str, width: float, estimator: str = "filter") -> list[str]:
    if rule == "signal":
        return ["--spread", str(width)]
    if rule == "filter":
        return ["--mm-estimator", estimator, "--spread", str(width)]
    return ["--mm-estimator", estimator, "--mm-quote", "gm", "--gm-markup", str(width)]


# --------------------------------------------------------------- quoting rule

def quoting_frontier() -> pd.DataFrame:
    cells = []
    for informed in INFORMED_FRACTIONS:
        for rule, widths in (("signal", SIGNAL_SPREADS), ("filter", FILTER_SPREADS),
                             ("gm", GM_MARKUPS)):
            for width in widths:
                cells.append({"informed_fraction": informed, "rule": rule, "width": width,
                              "flags": ["--informed-fraction", str(informed),
                                        *quoting_flags(rule, width)]})
    runs = run_grid(cells, QUOTING_SEEDS)
    return summarise(runs, ["informed_fraction", "rule", "width"])


def quoting_under_bias() -> pd.DataFrame:
    policies = [
        ("Fixed 4c around the signal", quoting_flags("signal", 0.04)),
        ("Fixed 4c around the Bayesian estimate", quoting_flags("filter", 0.04)),
        ("Fixed 4c, Bayesian, learns its bias", quoting_flags("filter", 0.04, "learn")),
        ("Glosten-Milgrom + 2c", quoting_flags("gm", 0.02)),
        ("Glosten-Milgrom + 2c, learns its bias", quoting_flags("gm", 0.02, "learn")),
    ]
    cells = [{"policy": name, "bias": bias,
              "flags": ["--informed-fraction", "0.3", "--bias", str(bias), *flags]}
             for name, flags in policies for bias in BIASES]
    runs = run_grid(cells, QUOTING_SEEDS)
    return summarise(runs, ["policy", "bias"])


def interpolate_edge(table: pd.DataFrame, fills: float) -> float:
    """Edge of a rule at a given volume, linear between its grid points."""
    ordered = table.sort_values("fills_per_run")
    return float(np.interp(fills, ordered["fills_per_run"], ordered["edge_pnl"],
                           left=np.nan, right=np.nan))


# ------------------------------------------------------- strategic informed

def strategy_cells(mm_flags: list[str], bias: float) -> list[dict]:
    base = ["--informed-fraction", "0.3", "--bias", str(bias), *mm_flags]
    cells = [{"capacity": 0, "strategy": "myopic", "flags": base}]
    for capacity in CAPACITIES:
        for strategy in ("myopic", "strategic"):
            cells.append({"capacity": capacity, "strategy": strategy,
                          "flags": [*base, "--informed-capacity", str(capacity),
                                    "--informed-strategy", strategy]})
    return cells


def strategic_informed() -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = [{"bias": bias, **cell}
             for bias in BIASES for cell in strategy_cells(quoting_flags("signal", 0.04), bias)]
    runs = run_grid(cells, STRATEGY_SEEDS)
    table = summarise(runs, ["bias", "capacity", "strategy"])

    # Paired gain of rationing over myopic trading, same seeds and capacity.
    gains = []
    for (bias, capacity), group in runs[runs["capacity"] > 0].groupby(["bias", "capacity"]):
        wide = group.pivot(index="seed", columns="strategy", values="informed_profit")
        gain, lo, hi = mean_ci(wide["strategic"] - wide["myopic"])
        gains.append({"bias": bias, "capacity": capacity, "strategy": "strategic",
                      "profit_gain": gain, "profit_gain_lo": lo, "profit_gain_hi": hi})
    table = table.merge(pd.DataFrame(gains), how="left", on=["bias", "capacity", "strategy"])

    makers = [
        ("Fixed 4c around the signal", quoting_flags("signal", 0.04)),
        ("Glosten-Milgrom + 2c", quoting_flags("gm", 0.02)),
        ("Glosten-Milgrom + 2c, learns its bias", quoting_flags("gm", 0.02, "learn")),
    ]
    cells = [{"market_maker": name, **cell}
             for name, flags in makers for cell in strategy_cells(flags, 0.05)
             if cell["capacity"] in (0, 50)]
    versus = summarise(run_grid(cells, STRATEGY_SEEDS), ["market_maker", "capacity", "strategy"])
    return table, versus


# ---------------------------------------------------------------------- plots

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


def plot_quoting(frontier: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, len(INFORMED_FRACTIONS), figsize=(15, 4.6), sharey=True)
    for ax, informed in zip(axes, INFORMED_FRACTIONS):
        panel = frontier[frontier["informed_fraction"] == informed]
        ax.axhline(0, color=INK, linewidth=0.8)
        for rule, label in RULES.items():
            line = panel[panel["rule"] == rule].sort_values("fills_per_run")
            ax.fill_between(line["fills_per_run"], line["edge_pnl_lo"], line["edge_pnl_hi"],
                            color=RULE_COLOURS[rule], alpha=0.12, linewidth=0)
            ax.plot(line["fills_per_run"], line["edge_pnl"], color=RULE_COLOURS[rule],
                    linewidth=2, marker="o", markersize=6, label=label)
        ax.set_title(f"{informed:.0%} informed traders", loc="left", color=INK, fontsize=11)
        style(ax, "Contracts traded per market", "Edge P&L per market" if ax is axes[0] else "")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9, labelcolor=INK)
    fig.suptitle("Profit against volume for three quoting rules (each point is one spread or markup)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_strategy(table: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, len(CAPACITIES), figsize=(11, 4.4), sharey=True)
    colours = {"myopic": BLUE, "strategic": ORANGE}
    labels = {"myopic": "Takes every edge (myopic)", "strategic": "Rations capacity (strategic)"}
    for ax, capacity in zip(axes, CAPACITIES):
        panel = table[table["capacity"] == capacity]
        for strategy in ("myopic", "strategic"):
            line = panel[panel["strategy"] == strategy].sort_values("bias")
            x = 100 * line["bias"]
            ax.fill_between(x, line["informed_profit_lo"], line["informed_profit_hi"],
                            color=colours[strategy], alpha=0.12, linewidth=0)
            ax.plot(x, line["informed_profit"], color=colours[strategy], linewidth=2,
                    marker="o", markersize=6, label=labels[strategy])
        ax.set_title(f"Informed position limit: {capacity} contracts", loc="left",
                     color=INK, fontsize=11)
        ax.set_xticks([100 * b for b in BIASES])
        style(ax, "Market maker's calibration bias (cents)",
              "Informed traders' profit per market" if ax is axes[0] else "")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    if not BINARY.exists():
        print(f"Build the simulator first: {BINARY} not found", file=sys.stderr)
        return 1
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)

    frontier = quoting_frontier()
    frontier.to_csv(RESULTS_DIR / "quoting_rule_frontier.csv", index=False)
    shown = ["informed_fraction", "rule", "width", "edge_pnl", "edge_pnl_lo", "edge_pnl_hi",
             "fills_per_run", "mean_quoted_spread_c", "edge_c_per_fill",
             "informed_share_of_fills"]
    print("Quoting rules, no bias:")
    print(frontier[shown].round(3).to_string(index=False))

    print("\nEdge at the volume of each Glosten-Milgrom point, by rule:")
    for informed in INFORMED_FRACTIONS:
        panel = frontier[frontier["informed_fraction"] == informed]
        gm = panel[panel["rule"] == "gm"]
        for _, row in gm.iterrows():
            others = {rule: interpolate_edge(panel[panel["rule"] == rule], row["fills_per_run"])
                      for rule in ("signal", "filter")}
            print(f"  informed {informed:.0%} markup {100 * row['width']:.1f}c "
                  f"fills {row['fills_per_run']:.0f}: gm {row['edge_pnl']:+.2f}  "
                  f"filter {others['filter']:+.2f}  signal {others['signal']:+.2f}")

    bias = quoting_under_bias()
    bias.to_csv(RESULTS_DIR / "quoting_rule_bias.csv", index=False)
    print("\nQuoting rules under bias (30% informed):")
    print(bias[["policy", "bias", "edge_pnl", "edge_pnl_lo", "edge_pnl_hi", "fills_per_run",
                "mean_quoted_spread_c"]].round(3).to_string(index=False))
    plot_quoting(frontier, RESULTS_DIR / "quoting_rule.png")

    table, versus = strategic_informed()
    table.to_csv(RESULTS_DIR / "strategic_informed.csv", index=False)
    versus.to_csv(RESULTS_DIR / "strategic_informed_vs_mm.csv", index=False)
    shown = ["bias", "capacity", "strategy", "informed_profit", "informed_profit_lo",
             "informed_profit_hi", "profit_gain", "profit_gain_lo", "profit_gain_hi",
             "informed_trades_per_run", "informed_profit_c_per_trade",
             "informed_abs_position", "edge_pnl"]
    print("\nInformed traders against a fixed 4c spread (30% informed):")
    print(table[shown].round(3).to_string(index=False))
    print("\nAt a 5c bias, against each market maker:")
    print(versus[["market_maker", "capacity", "strategy", "informed_profit",
                  "informed_profit_lo", "informed_profit_hi", "informed_trades_per_run",
                  "informed_profit_c_per_trade", "edge_pnl", "edge_pnl_lo",
                  "edge_pnl_hi"]].round(3).to_string(index=False))
    plot_strategy(table, RESULTS_DIR / "strategic_informed.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
