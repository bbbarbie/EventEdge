"""What would a real market's miscalibration cost a market maker that inherits it?

The real-data study (prediction-markets/market_calibration) fits, on resolved
Kalshi and Polymarket contracts,

    logit P(Y = 1 | price m) = alpha + beta * logit(m).

beta < 1 means prices are too extreme (longshots overpriced), beta > 1 too
compressed. A market maker that quotes around the market's price inherits
that shape. If the true probability is p, the price it sees satisfies
logit p = alpha + beta * logit(m), so

    logit(m) = (logit p - alpha) / beta
             = mm_logit_shift + mm_logit_slope * logit(p),
    mm_logit_slope = 1 / beta,  mm_logit_shift = -alpha / beta.

EventEdge applies exactly this log-odds distortion to the MM's signal
(mm_signal.hpp), on top of its usual 5c noise. This script:

  1. sweeps the slope on its own to map cost vs distortion, at starting
     probabilities of 10%, 30% and 50% (the favorite-longshot effect lives
     near the extremes);
  2. runs each fitted real-market shape (point estimate and both ends of its
     95% interval for beta) and reports its cost per contract against an
     undistorted market maker on the same seeds.

Usage: python3 python/real_miscalibration.py [path/to/fit.json]
Outputs: results/real_miscalibration_sweep.csv, results/real_miscalibration_fits.csv,
         results/real_miscalibration.png
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import calibration_cost as cc

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIT = REPO_ROOT.parent / "prediction-markets" / "market_calibration" / "results" / "fit.json"
DATA_DIR = REPO_ROOT / "data" / "real_miscalibration"
RESULTS_DIR = REPO_ROOT / "results"

SLOPES = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6]
INITIAL_PROBS = [0.1, 0.3, 0.5]
SETTINGS = [(0.04, 0.1), (0.04, 0.3), (0.08, 0.3)]
NUM_SEEDS = 40
NUM_STEPS = 2000
MAX_WORKERS = 8
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]


def run_one(args: tuple) -> dict:
    binary, label, spread, informed, p0, shift, slope, seed = args
    command = [binary, "--seed", str(seed), "--steps", str(NUM_STEPS),
               "--spread", f"{spread:.4f}", "--informed-fraction", f"{informed:.4f}",
               "--prob-process", "martingale", "--initial-prob", f"{p0:.4f}",
               "--mm-logit-shift", f"{shift:.6f}", "--mm-logit-slope", f"{slope:.6f}",
               "--log-detail", "1"]
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "run"
        subprocess.run(command + ["--out-prefix", str(prefix)],
                       check=True, capture_output=True)
        summary = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
        fills = pd.read_csv(f"{prefix}_fills.csv")
    d_inv = fills["mm_inventory_change"].to_numpy(dtype=float)
    p_true = fills["latent_probability"].to_numpy()
    edge = float(np.sum(d_inv * (p_true - fills["fill_price"].to_numpy())))
    settlement = float(np.sum(d_inv * (float(summary["event_outcome"]) - p_true)))
    if abs(edge + settlement - float(summary["terminal_pnl"])) > cc.IDENTITY_TOL:
        raise RuntimeError(f"decomposition identity failed: {command}")
    return {"label": label, "spread": spread, "informed_fraction": informed,
            "initial_prob": p0, "logit_shift": shift, "logit_slope": slope, "seed": seed,
            "edge_pnl": edge, "settlement": settlement,
            "fill_count": int(summary["fill_count"]), "mm_mse": float(summary["mm_mse"])}


# (venue, horizon, category in fit.json, short tag for charts)
SELECTED_FITS = [
    ("kalshi", "24h", "all", "K24"),
    ("polymarket", "24h", "all", "P24"),
    ("polymarket", "24h", "all, scheduled close", "P24s"),
    ("kalshi", "1h", "all", "K1"),
    ("kalshi", "1h", "sports", "K1sport"),
    ("kalshi", "24h", "science", "K24sci"),
]


def load_fits(path: Path) -> list[dict]:
    """Selected real-market shapes as {label, alpha, beta, beta_lo, beta_hi}."""
    if not path.exists():
        print(f"No fit file at {path}; running the slope sweep only.")
        return []
    fits = json.loads(path.read_text())["fits"]
    chosen = []
    for venue, horizon, category, tag in SELECTED_FITS:
        match = [f for f in fits if f["venue"] == venue and f["horizon"] == horizon
                 and f["category"].startswith(category)
                 and (category.endswith("scheduled close")
                      or "scheduled" not in f["category"])]
        if len(match) != 1:
            raise LookupError(f"expected one fit for {venue} {horizon} {category}, "
                              f"found {len(match)}")
        fit = match[0]
        chosen.append({"label": f"{tag}: {venue} {horizon} {category}",
                       "alpha": fit["alpha"], "beta": fit["beta"],
                       "beta_lo": fit["beta_ci"][0], "beta_hi": fit["beta_ci"][1],
                       "n_markets": fit["n_markets"], "n_events": fit["n_events"]})
    return chosen


def shapes_from_fits(fits: list[dict]) -> list[tuple[str, float, float]]:
    """(label, logit shift, logit slope) for each fit and the ends of its beta CI.

    The interval runs use the point alpha with each end of beta's interval: a
    simple bracket, since alpha and beta are estimated jointly.
    """
    shapes = []
    for fit in fits:
        alpha = fit["alpha"]
        for tag, beta in (("", fit["beta"]), (" [beta lo]", fit["beta_lo"]),
                          (" [beta hi]", fit["beta_hi"])):
            shapes.append((fit["label"] + tag, -alpha / beta, 1.0 / beta))
    return shapes


def paired_cost(runs: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    """Cost per contract vs the undistorted MM on the same seeds, with CIs."""
    base = runs[runs["label"] == "identity"]
    rows = []
    for (label, spread, informed, p0), group in runs.groupby(
            ["label", "spread", "informed_fraction", "initial_prob"]):
        ref = base[np.isclose(base["spread"], spread)
                   & np.isclose(base["informed_fraction"], informed)
                   & np.isclose(base["initial_prob"], p0)].sort_values("seed")
        group = group.sort_values("seed")
        edge, fills = group["edge_pnl"].to_numpy(), group["fill_count"].to_numpy(float)
        ref_edge, ref_fills = ref["edge_pnl"].to_numpy(), ref["fill_count"].to_numpy(float)
        per = 100 * edge.sum() / fills.sum()
        ref_per = 100 * ref_edge.sum() / ref_fills.sum()
        reps = (100 * (weights @ edge) / (weights @ fills)
                - 100 * (weights @ ref_edge) / (weights @ ref_fills))
        rows.append({"label": label, "spread": spread, "informed_fraction": informed,
                     "initial_prob": p0,
                     "logit_shift": group["logit_shift"].iloc[0],
                     "logit_slope": group["logit_slope"].iloc[0],
                     "edge_cents_per_contract": per,
                     "cost_cents_per_contract": ref_per - per,
                     "cost_cents_lo": -np.percentile(reps, 97.5),
                     "cost_cents_hi": -np.percentile(reps, 2.5),
                     "rms_error_cents": 100 * np.sqrt(group["mm_mse"].mean())})
    return pd.DataFrame(rows)


def plot(cost: pd.DataFrame, fit_cost: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(15, 4.8), sharey=True)
    sweep = cost[cost["label"].str.startswith("slope ") | (cost["label"] == "identity")]
    for ax, (spread, informed) in zip(axes, SETTINGS):
        for color, marker, p0 in zip(COLORS, MARKERS, INITIAL_PROBS):
            sub = sweep[np.isclose(sweep["spread"], spread)
                        & np.isclose(sweep["informed_fraction"], informed)
                        & np.isclose(sweep["initial_prob"], p0)].sort_values("logit_slope")
            ax.fill_between(sub["logit_slope"], sub["cost_cents_lo"], sub["cost_cents_hi"],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(sub["logit_slope"], sub["cost_cents_per_contract"], color=color,
                    linewidth=2, marker=marker, markersize=5,
                    label=f"event starts at {p0:.0%}")
        if not fit_cost.empty:
            points = fit_cost[np.isclose(fit_cost["spread"], spread)
                              & np.isclose(fit_cost["informed_fraction"], informed)
                              & ~fit_cost["label"].str.contains(r"\[beta")]
            for _, row in points.iterrows():
                ax.axvline(row["logit_slope"], color=cc.INK_SECONDARY, linewidth=1,
                           linestyle=":")
            for slope in sorted(set(points["logit_slope"].round(3))):
                near = np.isclose(points["logit_slope"], slope, rtol=0.0, atol=1e-3)
                names = ", ".join(sorted(set(points[near]["label"].str.split(":").str[0])))
                # x in data units, y in axes units, so autoscaling cannot hide it.
                ax.text(slope, 0.98, f" {names}", rotation=90, va="top", ha="left",
                        fontsize=7, color=cc.INK_SECONDARY,
                        transform=ax.get_xaxis_transform())
        ax.axhline(0.0, color=cc.INK_SECONDARY, linewidth=1)
        ax.axvline(1.0, color=cc.INK_SECONDARY, linewidth=1)
        ax.set_title(f"{100 * spread:.0f}¢ spread, {informed:.0%} informed",
                     color=cc.INK, fontsize=11)
        ax.set_xlabel("MM log-odds slope (1 = calibrated; < 1 toward 50%)", color=cc.INK)
        cc.style_axis(ax)
    axes[0].set_ylabel("Extra cost per contract vs calibrated MM (¢)", color=cc.INK)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Cost of a log-odds miscalibration; dotted lines = real-market fits",
                 color=cc.INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> int:
    fit_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FIT
    try:
        binary = cc.find_binary()
    except FileNotFoundError as err:
        print(err)
        return 1
    fits = load_fits(fit_path)
    shapes = [("identity", 0.0, 1.0)]
    shapes += [(f"slope {s:g}", 0.0, s) for s in SLOPES if s != 1.0]
    shapes += shapes_from_fits(fits)

    grid = [(str(binary), label, spread, informed, p0, shift, slope, seed)
            for (label, shift, slope), (spread, informed), p0, seed in itertools.product(
                shapes, SETTINGS, INITIAL_PROBS, range(NUM_SEEDS))]
    print(f"Running {len(grid)} simulations ({len(shapes)} shapes x {len(SETTINGS)} settings "
          f"x {len(INITIAL_PROBS)} starting probabilities x {NUM_SEEDS} seeds)...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        runs = pd.DataFrame(pool.map(run_one, grid, chunksize=16))
    runs.to_csv(DATA_DIR / "runs.csv", index=False)

    g = runs.groupby(["label", "spread", "informed_fraction", "initial_prob"])["settlement"]
    z = (g.mean() / (g.std() / np.sqrt(NUM_SEEDS))).abs()
    # Cells share the same seeds (and so the same outcomes), so their z-scores
    # are correlated. At a 10% starting probability the settlement term is also
    # heavily right-skewed (rare large wins), so a 40-seed t-statistic can be
    # far from normal: the worst cell here (|z| = 5.6) gave z = 0.32 on 6,000
    # fresh seeds. The edge estimate excludes this term and is unaffected.
    print(f"Settlement mean-zero check: max |z| = {z.max():.2f} over {len(z)} cells "
          "(shared seeds and skew at low probabilities; see comment)")

    rng = np.random.default_rng(cc.BOOTSTRAP_SEED)
    draws = rng.integers(0, NUM_SEEDS, size=(cc.NUM_BOOTSTRAP, NUM_SEEDS))
    weights = np.stack([np.bincount(d, minlength=NUM_SEEDS) for d in draws])
    cost = paired_cost(runs, weights)
    is_fit = ~(cost["label"].str.startswith("slope ") | (cost["label"] == "identity"))
    cost[~is_fit].to_csv(RESULTS_DIR / "real_miscalibration_sweep.csv", index=False)
    cost[is_fit].to_csv(RESULTS_DIR / "real_miscalibration_fits.csv", index=False)

    print("\nExtra cost per contract (cents) by slope, 4c spread, 30% informed:")
    sub = cost[~is_fit & np.isclose(cost["spread"], 0.04)
               & np.isclose(cost["informed_fraction"], 0.3)]
    print(sub.pivot(index="logit_slope", columns="initial_prob",
                    values="cost_cents_per_contract").round(2).to_string())
    if is_fit.any():
        print("\nReal-market shapes (cost per contract in cents, with 95% CI):")
        shown = cost[is_fit].round(3)
        print(shown[["label", "spread", "informed_fraction", "initial_prob", "logit_slope",
                     "cost_cents_per_contract", "cost_cents_lo", "cost_cents_hi"]]
              .to_string(index=False))
    plot(cost, cost[is_fit], RESULTS_DIR / "real_miscalibration.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
