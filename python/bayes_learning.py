"""How much calibration budget does learning from order flow buy back?

Three market makers face identical markets (same seeds, same latent paths,
same trader signals) and differ only in how they form the quote center:

  signal   latest signal + bias, no memory (the original model)
  filter   Bayesian posterior mean of p from every signal and every order-flow
           outcome, believing its own bias is zero (bayes_estimator.hpp)
  learn    the same filter, but with its own bias as an unknown parameter

The bias is the MM's misspecification: it sees signal + b and does not know
b. Signals pin down p + b; order flow pins down p; so a learning MM can find
b, and informed traders are both what it pays and what it learns from.

Expected P&L is the decomposition's edge (spread capture + adverse selection),
as in calibration_cost.py, and the calibration budget uses the same
definition and bootstrap over shared seeds.

Outputs:
    results/bayes_learning_cells.csv     edge per contract per cell
    results/bayes_learning_budget.csv    calibration budget per estimator
    results/bayes_learning_speed.csv     steps until the learner's bias belief
                                         settles within 1c of the truth
    results/bayes_learning_edge_4c.png, results/bayes_learning_edge_8c.png
    results/bayes_learning_budget.png
Per-run rows go to data/bayes_learning/runs.csv (gitignored).
"""

from __future__ import annotations

import itertools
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
DATA_DIR = REPO_ROOT / "data" / "bayes_learning"
RESULTS_DIR = REPO_ROOT / "results"

ESTIMATORS = ["signal", "filter", "learn"]
ESTIMATOR_LABELS = {"signal": "signal only (no memory)",
                    "filter": "Bayesian filter (assumes no bias)",
                    "learn": "Bayesian, learns its bias"}
ESTIMATOR_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]   # categorical slots 1-3
ESTIMATOR_MARKERS = ["o", "s", "^"]
BIAS_GRID = cc.BIAS_GRID
INFORMED_GRID = [0.0, 0.1, 0.2, 0.3, 0.5]
SPREAD_GRID = [0.04, 0.08]
NUM_SEEDS = 60
NUM_STEPS = 2000
LEARNED_TOLERANCE = 0.01
MAX_WORKERS = 8


def run_one(args: tuple) -> dict:
    binary, spread, informed, bias, estimator, seed = args
    command = [binary, "--seed", str(seed), "--steps", str(NUM_STEPS),
               "--spread", f"{spread:.4f}", "--informed-fraction", f"{informed:.4f}",
               "--bias", f"{bias:.4f}", "--prob-process", "martingale",
               "--mm-estimator", estimator, "--log-detail", "1"]
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "run"
        subprocess.run(command + ["--out-prefix", str(prefix)],
                       check=True, capture_output=True)
        summary = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
        fills = pd.read_csv(f"{prefix}_fills.csv")
        learned_step = np.nan
        if estimator == "learn":
            beliefs = pd.read_csv(f"{prefix}_beliefs.csv")
            off = np.abs(beliefs["bias_mean"].to_numpy() - bias) >= LEARNED_TOLERANCE
            if not off[-1]:
                learned_step = float(np.nonzero(off)[0].max() + 2) if off.any() else 1.0

    d_inv = fills["mm_inventory_change"].to_numpy(dtype=float)
    p_true = fills["latent_probability"].to_numpy()
    price = fills["fill_price"].to_numpy()
    edge = float(np.sum(d_inv * (p_true - price)))
    settlement = float(np.sum(d_inv * (float(summary["event_outcome"]) - p_true)))
    if abs(edge + settlement - float(summary["terminal_pnl"])) > cc.IDENTITY_TOL:
        raise RuntimeError(f"decomposition identity failed: {command}")
    return {"spread": spread, "informed_fraction": informed, "calibration_bias": bias,
            "estimator": estimator, "seed": seed, "edge_pnl": edge,
            "settlement": settlement, "fill_count": int(summary["fill_count"]),
            "mm_mse": float(summary["mm_mse"]),
            "bias_belief": float(summary["mm_bias_belief"]),
            "learned_step": learned_step}


def run_sweep(binary: Path) -> pd.DataFrame:
    grid = [(str(binary), s, i, b, e, seed) for s, i, b, e, seed in itertools.product(
        SPREAD_GRID, INFORMED_GRID, BIAS_GRID, ESTIMATORS, range(NUM_SEEDS))]
    print(f"Running {len(grid)} simulations ({len(SPREAD_GRID)} spreads x "
          f"{len(INFORMED_GRID)} informed x {len(BIAS_GRID)} biases x "
          f"{len(ESTIMATORS)} estimators x {NUM_SEEDS} seeds)...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return pd.DataFrame(pool.map(run_one, grid, chunksize=8))


def summarise(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(cc.BOOTSTRAP_SEED)
    draws = rng.integers(0, NUM_SEEDS, size=(cc.NUM_BOOTSTRAP, NUM_SEEDS))
    weights = np.stack([np.bincount(d, minlength=NUM_SEEDS) for d in draws])

    cells, budgets = [], []
    for (spread, informed, estimator), group in runs.groupby(
            ["spread", "informed_fraction", "estimator"]):
        table = group.pivot(index="calibration_bias", columns="seed", values="edge_pnl")
        fills = group.pivot(index="calibration_bias", columns="seed", values="fill_count")
        mse = group.groupby("calibration_bias")["mm_mse"].mean()
        settle = group.groupby("calibration_bias")["settlement"]
        edge = table.to_numpy()                       # [bias, seed]
        fill = fills.to_numpy(dtype=float)
        per_contract = 100 * edge.sum(1) / fill.sum(1)
        replicates = 100 * (edge @ weights.T) / (fill @ weights.T)   # [bias, B]
        for b, bias in enumerate(table.index):
            cells.append({
                "spread": spread, "informed_fraction": informed, "estimator": estimator,
                "calibration_bias": bias,
                "edge_cents_per_contract": per_contract[b],
                "edge_cents_lo": np.percentile(replicates[b], 2.5),
                "edge_cents_hi": np.percentile(replicates[b], 97.5),
                "mean_fill_count": fill[b].mean(),
                "rms_estimate_error_cents": 100 * np.sqrt(mse.loc[bias]),
                "settlement_z": settle.mean().loc[bias]
                / (settle.std().loc[bias] / np.sqrt(NUM_SEEDS)),
            })
        mean_edge = edge.mean(1)
        mean_edge_bs = (edge @ weights.T) / NUM_SEEDS
        point = min(cc.budget_from_curve(mean_edge, 1), cc.budget_from_curve(mean_edge, -1))
        reps = np.array([min(cc.budget_from_curve(mean_edge_bs[:, k], 1),
                             cc.budget_from_curve(mean_edge_bs[:, k], -1))
                         for k in range(cc.NUM_BOOTSTRAP)])
        budgets.append({
            "spread": spread, "informed_fraction": informed, "estimator": estimator,
            "edge_cents_at_zero_bias": per_contract[int(np.argmin(np.abs(table.index)))],
            "budget": point,
            "budget_lo": np.percentile(reps, 2.5, method="nearest"),
            "budget_hi": np.percentile(reps, 97.5, method="nearest"),
        })
    return pd.DataFrame(cells), pd.DataFrame(budgets)


def learning_speed(runs: pd.DataFrame) -> pd.DataFrame:
    learners = runs[(runs["estimator"] == "learn")
                    & (runs["calibration_bias"].abs() >= 0.05)].copy()
    learners["final_belief_error_cents"] = 100 * (
        learners["bias_belief"] - learners["calibration_bias"]).abs()
    grouped = learners.groupby(["spread", "informed_fraction"])
    return grouped.agg(
        runs=("learned_step", "size"),
        share_learned=("learned_step", lambda s: s.notna().mean()),
        median_steps_to_learn=("learned_step", "median"),
        mean_abs_final_belief_error_cents=("final_belief_error_cents", "mean"),
    ).reset_index()


def plot_edge(cells: pd.DataFrame, spread: float, out_path: Path) -> None:
    panels = [0.0, 0.1, 0.3, 0.5]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 4.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, informed in zip(axes, panels):
        for color, marker, estimator in zip(ESTIMATOR_COLORS, ESTIMATOR_MARKERS, ESTIMATORS):
            sub = cells[np.isclose(cells["spread"], spread)
                        & np.isclose(cells["informed_fraction"], informed)
                        & (cells["estimator"] == estimator)].sort_values("calibration_bias")
            x = 100 * sub["calibration_bias"]
            ax.fill_between(x, sub["edge_cents_lo"], sub["edge_cents_hi"],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(x, sub["edge_cents_per_contract"], color=color, linewidth=2,
                    marker=marker, markersize=5, label=ESTIMATOR_LABELS[estimator])
        ax.axhline(0.0, color=cc.INK_SECONDARY, linewidth=1)
        ax.axhline(100 * spread / 2, color=cc.INK_SECONDARY, linewidth=1, linestyle=":")
        ax.set_title(f"{informed:.0%} informed", color=cc.INK, fontsize=11)
        ax.set_xlabel("Calibration bias (¢)", color=cc.INK)
        cc.style_axis(ax)
    axes[0].set_ylabel("Expected edge per contract (¢)", color=cc.INK)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle(f"Learning from order flow, {100 * spread:.0f}¢ spread "
                 f"({NUM_SEEDS} paired seeds, 95% bootstrap CI; dotted line = half-spread)",
                 color=cc.INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_budget(budgets: pd.DataFrame, out_path: Path) -> None:
    cap = 100 * BIAS_GRID.max()
    fig, axes = plt.subplots(1, len(SPREAD_GRID), figsize=(12, 4.6), sharey=True,
                             squeeze=False)
    axes = axes[0]
    for ax, spread in zip(axes, SPREAD_GRID):
        for color, marker, estimator in zip(ESTIMATOR_COLORS, ESTIMATOR_MARKERS, ESTIMATORS):
            sub = budgets[np.isclose(budgets["spread"], spread)
                          & (budgets["estimator"] == estimator)].sort_values("informed_fraction")
            x = 100 * sub["informed_fraction"].to_numpy()
            y = np.minimum(100 * sub["budget"].to_numpy(), cap)
            lo = np.minimum(100 * sub["budget_lo"].to_numpy(), cap)
            hi = np.minimum(100 * sub["budget_hi"].to_numpy(), cap)
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6,
                    label=ESTIMATOR_LABELS[estimator])
        ax.axhline(cap, color=cc.INK_SECONDARY, linewidth=1, linestyle=":")
        ax.text(0, cap, " edge of the bias grid (budget ≥ 15¢)", va="bottom",
                fontsize=8, color=cc.INK_SECONDARY)
        ax.set_title(f"{100 * spread:.0f}¢ spread", color=cc.INK, fontsize=11)
        ax.set_xlabel("Informed share of arriving traders (%)", color=cc.INK)
        ax.set_ylim(0, cap + 1.5)
        cc.style_axis(ax)
    axes[0].set_ylabel("Calibration budget: max |bias| still profitable (¢)", color=cc.INK)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("How much calibration budget does learning buy back?",
                 color=cc.INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> int:
    try:
        binary = cc.find_binary()
    except FileNotFoundError as err:
        print(err)
        return 1
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    runs = run_sweep(binary)
    runs.to_csv(DATA_DIR / "runs.csv", index=False)

    cells, budgets = summarise(runs)
    speed = learning_speed(runs)
    cells.to_csv(RESULTS_DIR / "bayes_learning_cells.csv", index=False)
    budgets.to_csv(RESULTS_DIR / "bayes_learning_budget.csv", index=False)
    speed.to_csv(RESULTS_DIR / "bayes_learning_speed.csv", index=False)

    print(f"\nSettlement mean-zero check: max |z| = {cells['settlement_z'].abs().max():.2f} "
          f"over {len(cells)} cells")
    shown = budgets.assign(budget_cents=100 * budgets["budget"],
                           lo=100 * budgets["budget_lo"], hi=100 * budgets["budget_hi"])
    print("\nCalibration budget (cents; inf = beyond the 15c grid):")
    print(shown.pivot_table(index=["spread", "informed_fraction"], columns="estimator",
                            values="budget_cents").round(2).to_string())
    print("\nEdge per contract at zero bias (cents):")
    print(budgets.pivot_table(index=["spread", "informed_fraction"], columns="estimator",
                              values="edge_cents_at_zero_bias").round(2).to_string())
    print("\nLearning speed (|bias| >= 5c):")
    print(speed.round(2).to_string(index=False))

    for spread in SPREAD_GRID:
        plot_edge(cells, spread, RESULTS_DIR / f"bayes_learning_edge_{100 * spread:.0f}c.png")
    plot_budget(budgets, RESULTS_DIR / "bayes_learning_budget.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
