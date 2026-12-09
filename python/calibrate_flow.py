"""Calibrate the simulator's order flow to real Kalshi order flow.

The simulator's trader mix used to be assumed: 10-30% informed, 20% value
traders, noise traders who trade 30% of the time, a 2c edge threshold. The
historical backtest (python/kalshi_backtest.py) measured what a passive
quote actually experiences on real flow, at six quoted spreads:

  * edge per contract: spread capture plus the market's move after the fill
    (cents per contract, settlement left out because it is the same
    zero-mean term in both worlds);
  * how fast volume falls as the quote widens (contracts filled at each
    spread relative to the 1c spread).

Those eleven numbers are the targets. This script does three things.

1. The original model, one market maker facing every trader: for each
   spread, which informed share reproduces the real edge? If the answers
   differ by spread, no single mix can fit and the structure is wrong.

2. The market maker under study against a competing market (`--rival-*`):
   fit the informed share, the value-trader share, the edge threshold, the
   competing market's spread and error, and the error of the market maker's
   own estimate, by simulated method of moments. Common random numbers,
   random search then pattern search; no gradient, no external optimiser.

3. Out of sample: the fit never sees a biased market maker. Run the bias
   sweep under the calibrated flow and compare the cost of bias with the
   real one.

Mechanics match the backtest: 1c tick, post-only, 100-contract limit.

Outputs:
    results/flow_calibration_fit.csv       real vs simulated moments
    results/flow_calibration_params.csv    assumed vs calibrated parameters
    results/flow_calibration_bias.csv      out-of-sample cost of bias
    results/flow_calibration_monopolist.csv  informed share implied per spread
    results/flow_calibration.png
"""

from __future__ import annotations

import argparse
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

SPREADS = [0.01, 0.02, 0.04, 0.06, 0.08, 0.12]
TOUCH_FILL = 0.5          # the middle queue assumption of the backtest
NUM_STEPS = 2000
FIT_SEEDS = 24
REPORT_SEEDS = 120        # fresh seeds, not the ones the fit saw
MAX_WORKERS = 4
EDGE_TOLERANCE_C = 0.3    # one unit of loss per 0.3c of edge error
VOLUME_TOLERANCE = 0.3    # ... and per 0.3 in log relative volume
RANDOM_POINTS = 240
SEARCH_SEED = 20261208

# name, flag, lower, upper, value assumed by the uncalibrated simulator
PARAMETERS = [
    ("informed_fraction", "--informed-fraction", 0.02, 0.90, 0.30),
    ("value_fraction", "--value-fraction", 0.00, 0.50, 0.20),
    ("min_edge", "--min-edge", 0.000, 0.030, 0.020),
    ("mm_noise", "--noise-mm", 0.002, 0.100, 0.050),
    ("rival_noise", "--rival-noise", 0.001, 0.080, 0.050),
    ("rival_spread", "--rival-spread", 0.005, 0.060, 0.040),
]
FIXED = ["--prob-process", "martingale", "--initial-prob", "0.5", "--rival-bias", "0",
         "--tick", "0.01", "--post-only", "1", "--max-inventory", "100",
         "--steps", str(NUM_STEPS), "--log-detail", "0"]

# --process event: the same fit on the resolving event process, which adds
# news that arrives in jumps, market makers who see it late, and informed
# traders who size their orders to the edge (docs/event_model.md).
EVENT_PARAMETERS = PARAMETERS + [
    ("informed_contracts_per_cent", "--informed-size-edge", 0.0, 5.0, 0.0),
    ("news_count", "--event-news-count", 0.0, 40.0, 0.0),
    ("news_share", "--event-news-share", 0.0, 0.9, 0.0),
    ("mm_latency_steps", "--mm-latency", 0.0, 10.0, 0.0),
]
EVENT_FIXED = ["--prob-process", "event", "--initial-prob", "0.5", "--rival-bias", "0",
               "--tick", "0.01", "--post-only", "1", "--max-inventory", "100",
               "--quote-size", "10", "--steps", str(NUM_STEPS), "--log-detail", "0"]
# --process book: the event process again, but the single rival is replaced
# by a crowd of fallible resting orders, and the market maker follows the
# crowd's mid exactly as the backtest's follows the market (docs/crowd_book.md).
BOOK_PARAMETERS = [
    ("informed_fraction", "--informed-fraction", 0.02, 0.90, 0.30),
    ("value_fraction", "--value-fraction", 0.00, 0.50, 0.20),
    ("min_edge", "--min-edge", 0.000, 0.030, 0.020),
    ("informed_contracts_per_cent", "--informed-size-edge", 0.0, 5.0, 1.0),
    ("news_count", "--event-news-count", 0.0, 40.0, 6.0),
    ("news_share", "--event-news-share", 0.0, 0.9, 0.5),
    ("mm_latency_steps", "--mm-latency", 0.0, 10.0, 2.0),
    ("crowd_makers", "--crowd-makers", 2.0, 16.0, 6.0),
    ("crowd_noise", "--crowd-noise", 0.002, 0.080, 0.030),
    ("crowd_persistence", "--crowd-persistence", 0.0, 0.98, 0.90),
    ("crowd_spread", "--crowd-spread", 0.010, 0.100, 0.040),
    ("crowd_latency_steps", "--crowd-latency", 0.0, 10.0, 4.0),
]
BOOK_FIXED = ["--prob-process", "event", "--initial-prob", "0.5", "--mm-estimator", "market",
              "--tick", "0.01", "--post-only", "1", "--max-inventory", "100",
              "--quote-size", "10", "--steps", str(NUM_STEPS), "--log-detail", "0"]
INTEGER_PARAMETERS = {"mm_latency_steps", "crowd_latency_steps", "crowd_makers"}
SUFFIX = ""

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"


def run_sim(flags: list[str], seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "r"
        subprocess.run([str(BINARY), "--seed", str(seed), "--out-prefix", str(prefix),
                        *flags], check=True, capture_output=True)
        row = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
    return {"fills": float(row["contracts_filled"]), "edge": float(row["edge_pnl"]),
            "rival_fills": float(row["rival_fill_count"]) + float(row["crowd_contracts"]),
            "informed_fills": float(row["informed_contracts"])}


def run_cells(cells: list[list[str]], seeds: range) -> list[dict]:
    """Each cell (a flag list) over all seeds, summed. Seeds are shared by
    every cell, so differences between cells are paired."""
    jobs = [(i, cell, seed) for i, cell in enumerate(cells) for seed in seeds]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        rows = list(pool.map(lambda job: (job[0], run_sim(job[1], job[2])), jobs))
    totals = [dict(fills=0.0, edge=0.0, rival_fills=0.0, informed_fills=0.0) for _ in cells]
    for i, row in rows:
        for key, value in row.items():
            totals[i][key] += value
    return totals


def param_flags(theta: np.ndarray) -> list[str]:
    flags = []
    for (name, flag, *_), value in zip(PARAMETERS, theta):
        if name == "informed_contracts_per_cent":
            # The simulator takes the edge per contract; 0 means one contract.
            value = 0.01 / value if value > 0.05 else 0.0
        if name in INTEGER_PARAMETERS:
            flags += [flag, str(int(round(value)))]
        else:
            flags += [flag, f"{value:.6f}"]
    return flags


def simulated_moments(theta: np.ndarray, seeds: range, bias: float = 0.0) -> pd.DataFrame:
    cells = [FIXED + param_flags(theta) + ["--spread", f"{s:.4f}", "--bias", f"{bias:.4f}"]
             for s in SPREADS]
    rows = []
    for spread, total in zip(SPREADS, run_cells(cells, seeds)):
        fills = total["fills"]
        rows.append({
            "spread": spread,
            "edge_c": 100.0 * total["edge"] / fills if fills > 0 else np.nan,
            "fills": fills,
            "informed_share_of_fills": total["informed_fills"] / fills if fills > 0 else np.nan,
            "share_of_orders": fills / max(fills + total["rival_fills"], 1.0),
        })
    frame = pd.DataFrame(rows)
    frame["relative_volume"] = frame["fills"] / frame["fills"].iloc[0]
    return frame


def real_moments() -> pd.DataFrame:
    table = pd.read_csv(RESULTS_DIR / "backtest_spread.csv")
    table = table[np.isclose(table["touch_fill"], TOUCH_FILL)].sort_values("spread")
    out = pd.DataFrame({
        "spread": table["spread"].to_numpy(),
        "edge_c": (table["spread_capture_c"] + table["markout_close_c"]).to_numpy(),
        "contracts": table["contracts_filled"].to_numpy(),
    })
    out["relative_volume"] = out["contracts"] / out["contracts"].iloc[0]
    if not np.allclose(out["spread"], SPREADS):
        raise RuntimeError("backtest_spread.csv does not cover the calibration spreads")
    return out


def loss(sim: pd.DataFrame, real: pd.DataFrame) -> float:
    if sim["edge_c"].isna().any() or (sim["fills"] <= 0).any():
        return 1e6
    edge = ((sim["edge_c"] - real["edge_c"]) / EDGE_TOLERANCE_C) ** 2
    volume = ((np.log(sim["relative_volume"]) - np.log(real["relative_volume"]))
              / VOLUME_TOLERANCE) ** 2
    return float(edge.sum() + volume.iloc[1:].sum())


def feasible(theta: np.ndarray) -> np.ndarray:
    lower = np.array([p[2] for p in PARAMETERS])
    upper = np.array([p[3] for p in PARAMETERS])
    theta = np.clip(theta, lower, upper)
    if theta[0] + theta[1] > 0.98:            # informed + value arrivals <= 1
        theta[1] = max(0.0, 0.98 - theta[0])
    return theta


def fit(real: pd.DataFrame, log=print) -> tuple[np.ndarray, float]:
    """Random search over the box, then pattern search from the best points."""
    rng = np.random.default_rng(SEARCH_SEED)
    lower = np.array([p[2] for p in PARAMETERS])
    upper = np.array([p[3] for p in PARAMETERS])
    seeds = range(FIT_SEEDS)
    cache: dict[tuple, float] = {}

    def objective(theta: np.ndarray) -> float:
        theta = feasible(theta)
        key = tuple(np.round(theta, 6))
        if key not in cache:
            cache[key] = loss(simulated_moments(theta, seeds), real)
        return cache[key]

    assumed = np.array([p[4] for p in PARAMETERS])
    points = [assumed] + [lower + rng.random(len(PARAMETERS)) * (upper - lower)
                          for _ in range(RANDOM_POINTS)]
    scored = sorted(((objective(p), tuple(feasible(p))) for p in points))
    log(f"random search: best loss {scored[0][0]:.2f} of {len(points)} points "
        f"(assumed parameters: {objective(assumed):.2f})")

    best_theta, best_loss = None, np.inf
    for start_loss, start in scored[:3]:
        theta, value = np.array(start), start_loss
        step = (upper - lower) / 6.0
        while (step / (upper - lower)).max() > 0.01:
            improved = False
            for j in range(len(theta)):
                for direction in (1.0, -1.0):
                    trial = theta.copy()
                    trial[j] += direction * step[j]
                    trial = feasible(trial)
                    trial_value = objective(trial)
                    if trial_value < value - 1e-9:
                        theta, value, improved = trial, trial_value, True
                        break
            if not improved:
                step = step / 2.0
        log(f"pattern search from loss {start_loss:.2f} -> {value:.2f}")
        if value < best_loss:
            best_theta, best_loss = theta, value
    log(f"{len(cache)} parameter sets evaluated")
    return best_theta, best_loss


def monopolist_implied_informed(real: pd.DataFrame) -> pd.DataFrame:
    """Original model (no competing market, assumed value/noise mix): the
    informed share at which the simulated edge equals the real one."""
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    base = ["--prob-process", "martingale", "--initial-prob", "0.5", "--tick", "0.01",
            "--steps", str(NUM_STEPS), "--log-detail", "0"]
    cells = [base + ["--spread", f"{s:.4f}", "--informed-fraction", f"{f:.2f}"]
             for s in SPREADS for f in grid]
    totals = run_cells(cells, range(FIT_SEEDS))
    rows = []
    for i, spread in enumerate(SPREADS):
        edges = np.array([100.0 * t["edge"] / t["fills"]
                          for t in totals[i * len(grid):(i + 1) * len(grid)]])
        target = float(real.loc[np.isclose(real["spread"], spread), "edge_c"].iloc[0])
        # Edge falls as the informed share rises: interpolate the crossing.
        if target >= edges[0]:
            implied = 0.0
        elif target <= edges[-1]:
            implied = np.nan      # not even 80% informed is toxic enough
        else:
            implied = float(np.interp(-target, -edges, grid))
        rows.append({"spread": spread, "real_edge_c": target,
                     "sim_edge_c_at_30pct_informed": edges[grid.index(0.3)],
                     "sim_edge_c_at_80pct_informed": edges[-1],
                     "implied_informed_fraction": implied})
    return pd.DataFrame(rows)


def real_bias_curve() -> pd.DataFrame:
    table = pd.read_csv(RESULTS_DIR / "backtest_bias.csv")
    table = table[np.isclose(table["touch_fill"], TOUCH_FILL)].sort_values("bias")
    return pd.DataFrame({
        "bias": table["bias"].to_numpy(),
        "real_edge_c": (table["spread_capture_c"] + table["markout_close_c"]).to_numpy(),
    })


def simulated_bias_curve(theta: np.ndarray, biases: list[float], seeds: range) -> pd.DataFrame:
    cells = [FIXED + param_flags(theta) + ["--spread", "0.0400", "--bias", f"{b:.4f}"]
             for b in biases]
    totals = run_cells(cells, seeds)
    return pd.DataFrame({
        "bias": biases,
        "sim_edge_c": [100.0 * t["edge"] / t["fills"] if t["fills"] > 0 else np.nan
                       for t in totals],
        "sim_fills_per_run": [t["fills"] / len(seeds) for t in totals],
    })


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


def plot(fit_table: pd.DataFrame, bias_table: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = 100 * fit_table["spread"]
    panels = [
        (axes[0], "real_edge_c", "sim_edge_c", "assumed_edge_c",
         "Edge, cents per contract", "Edge per contract (fitted)"),
        (axes[1], "real_relative_volume", "sim_relative_volume", "assumed_relative_volume",
         "Volume relative to a 1¢ spread", "Volume as the quote widens (fitted)"),
    ]
    for ax, real, sim, assumed, ylabel, title in panels:
        ax.plot(x, fit_table[assumed], color=MUTED, linewidth=1.5, linestyle=":",
                marker="s", markersize=5, label="Simulated, assumed flow")
        ax.plot(x, fit_table[real], color=BLUE, linewidth=2, marker="o", markersize=7,
                label="Real Kalshi flow")
        ax.plot(x, fit_table[sim], color=ORANGE, linewidth=2, marker="o", markersize=7,
                label="Simulated, calibrated flow")
        style(ax, "Quoted spread (cents)", ylabel)
        ax.set_xticks(list(x))
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    axes[0].axhline(0, color=MUTED, linewidth=1)
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)

    ax = axes[2]
    bx = 100 * bias_table["bias"]
    ax.plot(bx, bias_table["real_edge_c"], color=BLUE, linewidth=2, marker="o",
            markersize=7, label="Real Kalshi flow")
    ax.plot(bx, bias_table["sim_edge_c"], color=ORANGE, linewidth=2, marker="o",
            markersize=7, label="Simulated, calibrated flow")
    style(ax, "Calibration bias (cents)", "Edge, cents per contract")
    ax.set_title("Cost of bias at a 4¢ spread (not fitted)", color=INK, fontsize=11,
                 loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--process", choices=["martingale", "event", "book"], default="martingale",
                        help="latent process to calibrate (event adds news, latency, sizing)")
    args = parser.parse_args(argv)
    global PARAMETERS, FIXED, SUFFIX
    if args.process == "event":
        PARAMETERS, FIXED, SUFFIX = EVENT_PARAMETERS, EVENT_FIXED, "_event"
    if args.process == "book":
        PARAMETERS, FIXED, SUFFIX = BOOK_PARAMETERS, BOOK_FIXED, "_book"
    if not BINARY.exists():
        print(f"Simulator binary missing at {BINARY}; build it first.")
        return 1
    if not (RESULTS_DIR / "backtest_spread.csv").exists():
        print("Run python/kalshi_backtest.py first: it measures the targets.")
        return 1
    pd.set_option("display.width", 200)

    real = real_moments()
    print("Targets from real flow:")
    print(real.round(4).to_string(index=False))

    if not SUFFIX:
        monopolist = monopolist_implied_informed(real)
        monopolist.to_csv(RESULTS_DIR / "flow_calibration_monopolist.csv", index=False)
        print("\nOriginal model, one market maker: informed share implied by the real edge")
        print(monopolist.round(3).to_string(index=False))

    theta, value = fit(real)
    assumed = np.array([p[4] for p in PARAMETERS])
    report_seeds = range(1000, 1000 + REPORT_SEEDS)
    sim = simulated_moments(theta, report_seeds)
    sim_assumed = simulated_moments(assumed, report_seeds)

    params = pd.DataFrame({"parameter": [p[0] for p in PARAMETERS],
                           "assumed": assumed, "calibrated": theta,
                           "lower_bound": [p[2] for p in PARAMETERS],
                           "upper_bound": [p[3] for p in PARAMETERS]})
    params.to_csv(RESULTS_DIR / f"flow_calibration{SUFFIX}_params.csv", index=False)
    print(f"\nCalibrated parameters (loss {value:.2f} on the fitting seeds, "
          f"{loss(sim, real):.2f} on {REPORT_SEEDS} fresh seeds; "
          f"assumed parameters {loss(sim_assumed, real):.2f}):")
    print(params.round(4).to_string(index=False))

    fit_table = pd.DataFrame({
        "spread": SPREADS,
        "real_edge_c": real["edge_c"].to_numpy(),
        "sim_edge_c": sim["edge_c"].to_numpy(),
        "assumed_edge_c": sim_assumed["edge_c"].to_numpy(),
        "real_relative_volume": real["relative_volume"].to_numpy(),
        "sim_relative_volume": sim["relative_volume"].to_numpy(),
        "assumed_relative_volume": sim_assumed["relative_volume"].to_numpy(),
        "sim_informed_share_of_fills": sim["informed_share_of_fills"].to_numpy(),
        "assumed_informed_share_of_fills": sim_assumed["informed_share_of_fills"].to_numpy(),
        "sim_share_of_orders": sim["share_of_orders"].to_numpy(),
    })
    fit_table.to_csv(RESULTS_DIR / f"flow_calibration{SUFFIX}_fit.csv", index=False)
    print("\nFit on fresh seeds:")
    print(fit_table.round(3).to_string(index=False))

    bias_real = real_bias_curve()
    bias_sim = simulated_bias_curve(theta, list(bias_real["bias"]), report_seeds)
    bias_table = bias_real.merge(bias_sim, on="bias")
    for column in ("real_edge_c", "sim_edge_c"):
        zero = float(bias_table.loc[np.isclose(bias_table["bias"], 0.0), column].iloc[0])
        bias_table[column.replace("edge_c", "cost_c")] = zero - bias_table[column]
    bias_table.to_csv(RESULTS_DIR / f"flow_calibration{SUFFIX}_bias.csv", index=False)
    print("\nOut of sample, cost of bias at a 4c spread:")
    print(bias_table.round(3).to_string(index=False))

    plot(fit_table, bias_table, RESULTS_DIR / f"flow_calibration{SUFFIX}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
