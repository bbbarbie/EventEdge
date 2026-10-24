"""Same Brier score, different cost? Bias vs noise vs fat tails vs persistence.

Holds the market maker's mean squared estimate error (and therefore its
expected Brier score) fixed and changes only the *shape* of the error:

  constant bias      5c Gaussian noise plus a constant bias of +/- b, with
                     b^2 + 0.05^2 = target MSE (both signs, averaged)
  fresh noise        Gaussian noise with sd = target RMS, new every step
  fat-tailed noise   Student-t (3 degrees of freedom) at the same variance
  persistent noise   Gaussian AR(1) noise, rho = 0.98 (half-life ~34 steps)

All four use the same seeds, and the MM's error model never touches the
latent path or the traders' signals (see mm_signal.hpp), so every comparison
is paired on identical markets. Expected P&L is measured by the edge terms of
the exact decomposition (spread capture + adverse selection), as in
calibration_cost.py, with the settlement term checked to be mean-zero.

The hypothesis from docs/calibration_cost.md: the market does not charge the
squared error. Informed traders only act when the quote is wrong by more than
the half-spread plus their threshold, so the cost should track the expected
*exceedance* E[max(|e| - k, 0)], k = half-spread + 2c, not the MSE.

Outputs:
    results/error_shape_cells.csv
    results/error_shape_matched.csv      edge at equal realized RMS error
    results/error_shape.png              edge per contract vs RMS error
    results/error_shape_exceedance.png   the same cells vs mean exceedance
Per-run rows go to data/error_shape/runs.csv (gitignored).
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

from calibration_cost import (BOOTSTRAP_SEED, IDENTITY_TOL, INK, INK_SECONDARY,
                              find_binary, style_axis)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "error_shape"
RESULTS_DIR = REPO_ROOT / "results"

BASE_NOISE = 0.05
RMS_LEVELS = [0.05, 0.075, 0.10, 0.125, 0.15]
SETTINGS = [(0.04, 0.1), (0.04, 0.3), (0.08, 0.3)]     # (spread, informed share)
TRADER_THRESHOLD = 0.02                                 # kMinEdge in trader_agents.cpp
NUM_SEEDS = 60
NUM_STEPS = 2000
MAX_WORKERS = 8
NUM_BOOTSTRAP = 2000
MATCHED_RMS_CENTS = [6.0, 8.0, 10.0, 11.5]

MODELS = {
    "constant bias": {},
    "fresh noise": {},
    "fat-tailed noise (t3)": {"--noise-mm-df": 3.0},
    "persistent noise (rho 0.98)": {"--noise-mm-persistence": 0.98},
}
# Categorical slots 1-4 of the validated reference palette, fixed order.
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MODEL_MARKERS = ["o", "s", "^", "D"]


def configs_for(model: str, rms: float) -> list[dict]:
    """Simulator flags for one model at one RMS level (two runs for bias)."""
    if model == "constant bias":
        bias = float(np.sqrt(max(rms ** 2 - BASE_NOISE ** 2, 0.0)))
        signs = [1.0, -1.0] if bias > 0 else [1.0]
        return [{"--bias": sign * bias, "--noise-mm": BASE_NOISE} for sign in signs]
    return [{"--noise-mm": rms, **MODELS[model]}]


def run_one(args: tuple) -> dict:
    binary, spread, informed, model, rms, flags, seed = args
    command = [binary, "--seed", str(seed), "--steps", str(NUM_STEPS),
               "--spread", f"{spread:.4f}", "--informed-fraction", f"{informed:.4f}",
               "--prob-process", "martingale", "--log-detail", "1"]
    for flag, value in flags.items():
        command += [flag, f"{value:.6f}"]
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "run"
        subprocess.run(command + ["--out-prefix", str(prefix)],
                       check=True, capture_output=True)
        summary = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
        fills = pd.read_csv(f"{prefix}_fills.csv")
        steps = pd.read_csv(f"{prefix}_steps.csv")

    d_inv = fills["mm_inventory_change"].to_numpy(dtype=float)
    p_true = fills["latent_probability"].to_numpy()
    price = fills["fill_price"].to_numpy()
    outcome = float(summary["event_outcome"])
    edge = float(np.sum(d_inv * (p_true - price)))
    settlement = float(np.sum(d_inv * (outcome - p_true)))
    if abs(edge + settlement - float(summary["terminal_pnl"])) > IDENTITY_TOL:
        raise RuntimeError(f"decomposition identity failed: {command}")

    abs_error = np.abs((steps["mm_estimate"] - steps["latent_probability"]).to_numpy())
    threshold = spread / 2 + TRADER_THRESHOLD
    return {
        "spread": spread, "informed_fraction": informed, "model": model,
        "rms_target": rms, "bias": flags.get("--bias", 0.0), "seed": seed,
        "edge_pnl": edge, "settlement": settlement,
        "terminal_pnl": float(summary["terminal_pnl"]),
        "abs_terminal_inventory": abs(int(summary["terminal_inventory"])),
        "fill_count": int(summary["fill_count"]),
        "mm_mse": float(summary["mm_mse"]),
        "mae": float(np.mean(abs_error)),
        "exceedance_half_spread": float(np.mean(np.maximum(abs_error - spread / 2, 0.0))),
        "exceedance": float(np.mean(np.maximum(abs_error - threshold, 0.0))),
    }


def run_sweep(binary: Path) -> pd.DataFrame:
    grid = []
    for (spread, informed), model, rms in itertools.product(SETTINGS, MODELS, RMS_LEVELS):
        for flags in configs_for(model, rms):
            grid += [(str(binary), spread, informed, model, rms, flags, seed)
                     for seed in range(NUM_SEEDS)]
    print(f"Running {len(grid)} simulations ({len(SETTINGS)} settings x "
          f"{len(MODELS)} error models x {len(RMS_LEVELS)} RMS levels x "
          f"{NUM_SEEDS} seeds; constant bias runs both signs)...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return pd.DataFrame(pool.map(run_one, grid, chunksize=16))


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    # Pool the +b and -b bias runs of a seed into one paired observation.
    per_seed = (runs.groupby(["spread", "informed_fraction", "model", "rms_target", "seed"])
                .agg(edge_pnl=("edge_pnl", "sum"), fill_count=("fill_count", "sum"),
                     n_runs=("fill_count", "size"),
                     settlement=("settlement", "mean"), mm_mse=("mm_mse", "mean"),
                     mae=("mae", "mean"),
                     exceedance_half_spread=("exceedance_half_spread", "mean"),
                     exceedance=("exceedance", "mean"))
                .reset_index())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, NUM_SEEDS, size=(NUM_BOOTSTRAP, NUM_SEEDS))
    weights = np.stack([np.bincount(d, minlength=NUM_SEEDS) for d in draws])  # [B, seeds]

    cells = []
    for key, group in per_seed.groupby(["spread", "informed_fraction", "model", "rms_target"]):
        group = group.sort_values("seed")
        edge = group["edge_pnl"].to_numpy()
        fills = group["fill_count"].to_numpy(dtype=float)
        replicates = 100 * (weights @ edge) / (weights @ fills)
        settle = group["settlement"].to_numpy()
        cells.append({
            "spread": key[0], "informed_fraction": key[1], "model": key[2],
            "rms_target": key[3],
            "rms_realized": float(np.sqrt(group["mm_mse"].mean())),
            "rms_realized_cents": 100 * float(np.sqrt(group["mm_mse"].mean())),
            "mae_cents": 100 * float(group["mae"].mean()),
            "exceedance_half_spread_cents": 100 * float(group["exceedance_half_spread"].mean()),
            "exceedance_cents": 100 * float(group["exceedance"].mean()),
            "edge_cents_per_contract": 100 * edge.sum() / fills.sum(),
            "edge_cents_lo": float(np.percentile(replicates, 2.5)),
            "edge_cents_hi": float(np.percentile(replicates, 97.5)),
            "mean_fill_count": float(fills.sum() / group["n_runs"].sum()),
            "settlement_z": float(settle.mean() / (settle.std(ddof=1) / np.sqrt(len(settle)))),
        })
    # Risk, per run (bias runs of both signs counted separately).
    risk = (runs.groupby(["spread", "informed_fraction", "model", "rms_target"])
            .agg(terminal_pnl_sd=("terminal_pnl", "std"),
                 mean_abs_terminal_inventory=("abs_terminal_inventory", "mean"))
            .reset_index())
    return pd.DataFrame(cells).merge(
        risk, on=["spread", "informed_fraction", "model", "rms_target"])


def matched_rms_table(cells: pd.DataFrame, rms_points: list[float]) -> pd.DataFrame:
    """Edge per contract interpolated at common *realized* RMS errors.

    Clipping at [0.01, 0.99] trims fat tails more than Gaussian errors, so
    equal targets are not exactly equal realized MSE; interpolating each
    model's curve at the same realized RMS removes that advantage.
    """
    rows = []
    for (spread, informed, model), sub in cells.groupby(
            ["spread", "informed_fraction", "model"]):
        sub = sub.sort_values("rms_realized_cents")
        x = sub["rms_realized_cents"].to_numpy()
        for point in rms_points:
            if x.min() <= point <= x.max():
                rows.append({"spread": spread, "informed_fraction": informed,
                             "model": model, "rms_cents": point,
                             "edge_cents_per_contract": float(np.interp(
                                 point, x, sub["edge_cents_per_contract"]))})
    return pd.DataFrame(rows)


def r_squared(x: np.ndarray, y: np.ndarray) -> float:
    coeffs = np.polyfit(x, y, 1)
    residual = y - np.polyval(coeffs, x)
    return float(1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum())


def plot(cells: pd.DataFrame, x_column: str, x_label: str, title: str,
         out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(15, 4.8), sharey=False)
    for ax, (spread, informed) in zip(axes, SETTINGS):
        setting = cells[np.isclose(cells["spread"], spread)
                        & np.isclose(cells["informed_fraction"], informed)]
        for color, marker, model in zip(MODEL_COLORS, MODEL_MARKERS, MODELS):
            sub = setting[setting["model"] == model].sort_values(x_column)
            x = sub[x_column].to_numpy()
            ax.fill_between(x, sub["edge_cents_lo"], sub["edge_cents_hi"],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(x, sub["edge_cents_per_contract"], color=color, linewidth=2,
                    marker=marker, markersize=6, label=model)
        ax.axhline(0.0, color=INK_SECONDARY, linewidth=1)
        ax.set_title(f"{100 * spread:.0f}¢ spread, {informed:.0%} informed",
                     color=INK, fontsize=11)
        ax.set_xlabel(x_label, color=INK)
        style_axis(ax)
    axes[0].set_ylabel("Expected edge per contract (¢)", color=INK)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left",
                    bbox_to_anchor=(1.01, 1.0), title="MM error shape", title_fontsize=8)
    fig.suptitle(title, color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> int:
    try:
        binary = find_binary()
    except FileNotFoundError as err:
        print(err)
        return 1
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    runs = run_sweep(binary)
    runs.to_csv(DATA_DIR / "runs.csv", index=False)
    cells = summarise(runs)
    cells.to_csv(RESULTS_DIR / "error_shape_cells.csv", index=False)

    print(f"\nSettlement mean-zero check: max |z| = {cells['settlement_z'].abs().max():.2f} "
          f"over {len(cells)} cells")
    for (spread, informed), setting in cells.groupby(["spread", "informed_fraction"]):
        print(f"\n{100 * spread:.0f}c spread, {informed:.0%} informed: "
              "edge per contract (cents) by RMS error target")
        print(setting.pivot(index="rms_target", columns="model",
                            values="edge_cents_per_contract").round(2).to_string())
        y = setting["edge_cents_per_contract"].to_numpy()
        candidates = {
            "MSE (Brier)": setting["rms_realized"].to_numpy() ** 2,
            "mean absolute error": setting["mae_cents"].to_numpy(),
            "exceedance over half-spread": setting["exceedance_half_spread_cents"].to_numpy(),
            "exceedance over half-spread + 2c": setting["exceedance_cents"].to_numpy(),
        }
        fits = ", ".join(f"{name} {r_squared(x, y):.3f}" for name, x in candidates.items())
        print(f"R^2 of edge per contract on: {fits}")

    matched = matched_rms_table(cells, MATCHED_RMS_CENTS)
    matched.to_csv(RESULTS_DIR / "error_shape_matched.csv", index=False)
    print("\nRisk by error shape (terminal P&L sd / mean |terminal inventory|):")
    print(cells.pivot_table(index=["spread", "informed_fraction", "rms_target"], columns="model",
                            values=["terminal_pnl_sd", "mean_abs_terminal_inventory"])
          .round(0).to_string())
    print("\nEdge per contract at matched realized RMS error (cents):")
    print(matched.pivot_table(index=["spread", "informed_fraction", "rms_cents"],
                              columns="model", values="edge_cents_per_contract")
          .round(2).to_string())

    plot(cells, "rms_realized_cents", "Realized RMS error of the MM estimate (¢)",
         "Same mean squared error, different cost: edge per contract by error shape "
         f"({NUM_SEEDS} paired seeds, 95% bootstrap CI)",
         RESULTS_DIR / "error_shape.png")
    plot(cells, "exceedance_cents",
         "Mean exceedance over half-spread + 2¢ (¢)",
         "The cost tracks how often and how far the error clears the spread",
         RESULTS_DIR / "error_shape_exceedance.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
