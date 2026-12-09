"""Market making in an event that actually resolves.

The earlier processes drift and are then settled by a coin flip at the last
probability. The event process (--prob-process event) resolves the way a real
contract does: the probability is P(final score > 0 | score so far), an exact
martingale that ends at 0 or 1. The same total information can arrive as a
steady trickle, as surprise news at random times, or at one scheduled
announcement. Market makers see the probability a few steps late, and informed
traders size their orders to the edge, so a stale quote is swept.

Questions:
  1. Does it matter to the market maker *how* the information arrives?
  2. What does being slow cost, and does a wider spread buy it back?
  3. Which defences work: staying out around a scheduled announcement,
     pulling a side after it is hit?

Outputs:
    results/event_structure.csv   information structure x spread
    results/event_latency.csv     latency x structure at a 4c spread
    results/event_defences.csv    pause and cooldown policies
    results/event_model.png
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
NUM_SEEDS = 200
MAX_WORKERS = 4
LATENCY = 3
BASE = ["--prob-process", "event", "--initial-prob", "0.5", "--steps", str(NUM_STEPS),
        "--informed-fraction", "0.3", "--quote-size", "10", "--informed-size-edge", "0.01",
        "--log-detail", "0"]

# The same total information, delivered three ways.
STRUCTURES = {
    "Steady trickle": [],
    "Surprise news (6 items, 80%)": ["--event-news-count", "6", "--event-news-share", "0.8"],
    "One scheduled announcement (80%)": ["--event-scheduled-at", "0.5",
                                         "--event-scheduled-share", "0.8"],
}
SPREADS = [0.02, 0.04, 0.08, 0.12, 0.16]
LATENCIES = [0, 1, 3, 6, 10]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
COLOURS = dict(zip(STRUCTURES, (BLUE, ORANGE, AQUA)))
KEEP = ["edge_pnl", "terminal_pnl", "contracts_filled", "informed_contracts",
        "fill_count", "paused_steps", "event_outcome"]


def run_sim(flags: list[str], seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "r"
        subprocess.run([str(BINARY), "--seed", str(seed), "--out-prefix", str(prefix),
                        *BASE, *flags], check=True, capture_output=True)
        row = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
    return {key: float(row[key]) for key in KEEP}


def run_grid(cells: list[dict]) -> pd.DataFrame:
    jobs = [(cell, seed) for cell in cells for seed in range(NUM_SEEDS)]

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
        edge, lo, hi = mean_ci(group["edge_pnl"])
        terminal, t_lo, t_hi = mean_ci(group["terminal_pnl"])
        contracts = group["contracts_filled"].sum()
        rows.append({
            **dict(zip(by, key)), "seeds": len(group),
            "edge_pnl": edge, "edge_pnl_lo": lo, "edge_pnl_hi": hi,
            "terminal_pnl": terminal, "terminal_pnl_lo": t_lo, "terminal_pnl_hi": t_hi,
            "terminal_pnl_sd": group["terminal_pnl"].std(ddof=1),
            "contracts_per_market": group["contracts_filled"].mean(),
            "edge_c_per_contract": 100 * group["edge_pnl"].sum() / contracts,
            "informed_share_of_contracts": group["informed_contracts"].sum() / contracts,
            "yes_share": group["event_outcome"].mean(),
        })
    return pd.DataFrame(rows)


def paired_gain(runs: pd.DataFrame, by: list[str], policy_column: str,
                baseline: str) -> pd.DataFrame:
    """Edge P&L of each policy minus the baseline policy, same seeds."""
    rows = []
    for key, group in runs.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        wide = group.pivot(index="seed", columns=policy_column, values="edge_pnl")
        for policy in wide.columns:
            if policy == baseline:
                continue
            gain, lo, hi = mean_ci(wide[policy] - wide[baseline])
            rows.append({**dict(zip(by, key)), policy_column: policy,
                         "gain": gain, "gain_lo": lo, "gain_hi": hi})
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


def plot(structure: pd.DataFrame, latency: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    panels = [(axes[0], structure, "spread", 100.0, "Quoted spread (cents)",
               f"By spread, market maker {LATENCY} steps late"),
              (axes[1], latency, "latency", 1.0, "Market maker's latency (steps)",
               "By latency, at a 4c spread")]
    for ax, table, column, scale, xlabel, title in panels:
        ax.axhline(0, color=INK, linewidth=0.8)
        for name in STRUCTURES:
            line = table[table["structure"] == name].sort_values(column)
            x = scale * line[column]
            ax.fill_between(x, line["edge_pnl_lo"], line["edge_pnl_hi"],
                            color=COLOURS[name], alpha=0.12, linewidth=0)
            ax.plot(x, line["edge_pnl"], color=COLOURS[name], linewidth=2, marker="o",
                    markersize=6, label=name)
        ax.set_xticks(sorted(scale * table[column].unique()))
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        style(ax, xlabel, "Edge P&L per market" if ax is axes[0] else "")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    if not BINARY.exists():
        print(f"Build the simulator first: {BINARY} not found", file=sys.stderr)
        return 1
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    lat = ["--mm-latency", str(LATENCY)]

    cells = [{"structure": name, "spread": spread,
              "flags": [*flags, *lat, "--spread", str(spread)]}
             for name, flags in STRUCTURES.items() for spread in SPREADS]
    structure = summarise(run_grid(cells), ["structure", "spread"])
    structure.to_csv(RESULTS_DIR / "event_structure.csv", index=False)
    shown = ["edge_pnl", "edge_pnl_lo", "edge_pnl_hi", "terminal_pnl", "terminal_pnl_sd",
             "contracts_per_market", "edge_c_per_contract", "informed_share_of_contracts",
             "yes_share"]
    print("How the information arrives, by spread:")
    print(structure[["structure", "spread", *shown]].round(3).to_string(index=False))

    cells = [{"structure": name, "latency": latency,
              "flags": [*flags, "--mm-latency", str(latency), "--spread", "0.04"]}
             for name, flags in STRUCTURES.items() for latency in LATENCIES]
    latency_table = summarise(run_grid(cells), ["structure", "latency"])
    latency_table.to_csv(RESULTS_DIR / "event_latency.csv", index=False)
    print("\nLatency, at a 4c spread:")
    print(latency_table[["structure", "latency", *shown[:3], "contracts_per_market",
                         "edge_c_per_contract"]].round(3).to_string(index=False))

    policies = {"No defence": [], "Pull the hit side for 5 steps": ["--mm-cooldown", "5"],
                "Pull the hit side for 20 steps": ["--mm-cooldown", "20"],
                "Stay out 5 steps around the announcement": ["--mm-pause-window", "5"],
                "Stay out 50 steps around the announcement": ["--mm-pause-window", "50"]}
    cells = [{"structure": name, "policy": policy,
              "flags": [*flags, *lat, "--spread", "0.04", *extra]}
             for name, flags in STRUCTURES.items() for policy, extra in policies.items()
             if "announcement" not in policy or "scheduled" in name]
    runs = run_grid(cells)
    defences = summarise(runs, ["structure", "policy"]).merge(
        paired_gain(runs, ["structure"], "policy", "No defence"),
        how="left", on=["structure", "policy"])
    defences.to_csv(RESULTS_DIR / "event_defences.csv", index=False)
    print("\nDefences, at a 4c spread:")
    print(defences[["structure", "policy", *shown[:3], "gain", "gain_lo", "gain_hi",
                    "contracts_per_market", "edge_c_per_contract"]].round(3).to_string(index=False))

    plot(structure, latency_table, RESULTS_DIR / "event_model.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
