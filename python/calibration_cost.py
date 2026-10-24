"""What does calibration error cost a market maker?

Sweeps calibration bias x informed fraction x quoted spread under the
martingale probability process and reduces every run to the exact P&L
decomposition of pnl_decomposition.py:

    terminal_pnl = spread_capture + adverse_selection + settlement
                 = sum dI*(mid - p) + sum dI*(p_true - mid) + sum dI*(Y - p_true)

Under the martingale process E[Y - p_true(t) | F_t] = 0 and dI is decided at
time t, so the settlement term has zero mean. That makes

    edge_pnl = spread_capture + adverse_selection = sum dI * (p_true - p)

an unbiased and far lower-variance estimate of expected P&L: it removes the
one 0/1 settlement draw that dominates the variance of a single run. The
script checks the zero-mean claim in every cell instead of assuming it.

Seeds are shared across biases (common random numbers), so differences
between biases are paired. Every interval is a 95% bootstrap over seeds that
resamples whole seeds jointly across the bias grid.

Reported per (spread, informed fraction):
  * expected edge per contract traded, in cents, vs bias;
  * the cost of bias: edge lost per contract relative to a calibrated MM;
  * the calibration budget: the largest |bias| at which expected P&L is
    still >= 0 (0 when the MM loses even when perfectly calibrated).

Outputs:
    results/calibration_cost_cells.csv     one row per grid cell
    results/calibration_budget.csv         one row per (spread, informed)
    results/calibration_cost_per_fill.png
    results/calibration_budget.png
Per-run rows go to data/calibration_cost/runs.csv (gitignored).

Set EVENTEDGE_BIN to use a binary built outside the repository.
"""

from __future__ import annotations

import itertools
import os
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "calibration_cost"
RESULTS_DIR = REPO_ROOT / "results"

BIAS_GRID = np.round(np.arange(-0.15, 0.1501, 0.025), 4)   # 13 values
INFORMED_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
PLOT_INFORMED = [0.0, 0.1, 0.2, 0.3, 0.5]   # lines in the per-contract chart
SPREAD_GRID = [0.02, 0.04, 0.06, 0.08]
NUM_SEEDS = 60
NUM_STEPS = 2000
PROB_PROCESS = "martingale"
MAX_WORKERS = 8
IDENTITY_TOL = 1e-6
NUM_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261024

# Ordinal blue ramp (light -> dark = low -> high), validated with the
# dataviz palette checker in --ordinal mode on the light surface.
INFORMED_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
SPREAD_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"


def find_binary() -> Path:
    candidates = [os.environ.get("EVENTEDGE_BIN"),
                  REPO_ROOT / "eventedge",
                  REPO_ROOT / "build" / "eventedge"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError(
        "EventEdge binary not found; build it or set EVENTEDGE_BIN.")


def run_one(args: tuple[str, float, float, float, int]) -> dict:
    """Run one simulation and reduce it to its P&L decomposition."""
    binary, spread, informed, bias, seed = args
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "run"
        subprocess.run(
            [binary,
             "--seed", str(seed),
             "--steps", str(NUM_STEPS),
             "--bias", f"{bias:.4f}",
             "--informed-fraction", f"{informed:.4f}",
             "--spread", f"{spread:.4f}",
             "--prob-process", PROB_PROCESS,
             "--log-detail", "1",
             "--out-prefix", str(prefix)],
            check=True, capture_output=True,
        )
        summary = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
        fills = pd.read_csv(f"{prefix}_fills.csv")

    outcome = float(summary["event_outcome"])
    row = {
        "spread": spread,
        "informed_fraction": informed,
        "calibration_bias": bias,
        "seed": seed,
        "terminal_pnl": float(summary["terminal_pnl"]),
        "fill_count": int(summary["fill_count"]),
        "terminal_inventory": int(summary["terminal_inventory"]),
    }
    d_inv = fills["mm_inventory_change"].to_numpy(dtype=float)
    mid = ((fills["bid"] + fills["ask"]) / 2.0).to_numpy()
    p_true = fills["latent_probability"].to_numpy()
    price = fills["fill_price"].to_numpy()
    informed_mask = (fills["trader_type"] == "INFORMED").to_numpy()

    row["spread_capture"] = float(np.sum(d_inv * (mid - price)))
    adverse = d_inv * (p_true - mid)
    row["adverse_selection"] = float(np.sum(adverse))
    row["adverse_selection_informed"] = float(np.sum(adverse[informed_mask]))
    row["settlement"] = float(np.sum(d_inv * (outcome - p_true)))
    row["edge_pnl"] = row["spread_capture"] + row["adverse_selection"]

    identity_error = abs(row["edge_pnl"] + row["settlement"] - row["terminal_pnl"])
    if identity_error > IDENTITY_TOL:
        raise RuntimeError(
            f"decomposition identity failed by {identity_error:.3g} "
            f"(spread={spread}, informed={informed}, bias={bias}, seed={seed})")
    return row


def run_sweep(binary: Path) -> pd.DataFrame:
    grid = [(str(binary), s, i, b, seed)
            for s, i, b, seed in itertools.product(
                SPREAD_GRID, INFORMED_GRID, BIAS_GRID, range(NUM_SEEDS))]
    print(f"Running {len(grid)} simulations ({len(SPREAD_GRID)} spreads x "
          f"{len(INFORMED_GRID)} informed fractions x {len(BIAS_GRID)} biases x "
          f"{NUM_SEEDS} seeds, {NUM_STEPS} steps, {PROB_PROCESS} process)...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        rows = list(pool.map(run_one, grid, chunksize=32))
    return pd.DataFrame(rows)


def seed_matrix(runs: pd.DataFrame, column: str) -> np.ndarray:
    """Array [spread, informed, bias, seed] of one per-run column."""
    ordered = runs.set_index(
        ["spread", "informed_fraction", "calibration_bias", "seed"]
    ).sort_index()[column]
    shape = (len(SPREAD_GRID), len(INFORMED_GRID), len(BIAS_GRID), NUM_SEEDS)
    if len(ordered) != np.prod(shape):
        raise ValueError(f"expected {np.prod(shape)} runs, got {len(ordered)}")
    return ordered.to_numpy().reshape(shape)


def bootstrap_weights() -> np.ndarray:
    """[B, seeds] multiplicities of whole-seed resamples (shared by all cells)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, NUM_SEEDS, size=(NUM_BOOTSTRAP, NUM_SEEDS))
    return np.stack([np.bincount(d, minlength=NUM_SEEDS) for d in draws])


def budget_from_curve(curve: np.ndarray, side: int) -> float:
    """Largest |bias| on one side of zero with expected P&L >= 0.

    curve holds expected P&L on BIAS_GRID. Walks outward from bias 0 and
    interpolates linearly to the first sign change; returns 0 if the MM
    already loses at bias 0, and inf if it never crosses inside the grid.
    """
    zero = int(np.argmin(np.abs(BIAS_GRID)))
    if curve[zero] < 0:
        return 0.0
    indices = range(zero, len(BIAS_GRID)) if side > 0 else range(zero, -1, -1)
    previous = zero
    for idx in indices:
        if curve[idx] < 0:
            b0, b1 = BIAS_GRID[previous], BIAS_GRID[idx]
            v0, v1 = curve[previous], curve[idx]
            return float(abs(b0 + (b1 - b0) * v0 / (v0 - v1)))
        previous = idx
    return float("inf")


def summarise(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    edge = seed_matrix(runs, "edge_pnl")
    fills = seed_matrix(runs, "fill_count")
    settle = seed_matrix(runs, "settlement")
    informed_as = seed_matrix(runs, "adverse_selection_informed")
    terminal = seed_matrix(runs, "terminal_pnl")
    weights = bootstrap_weights()                      # [B, seeds]
    zero = int(np.argmin(np.abs(BIAS_GRID)))

    # Point estimates: ratio of sums for per-contract figures.
    per_fill = edge.sum(-1) / fills.sum(-1)            # [S, I, Bias]
    cost = per_fill - per_fill[..., zero:zero + 1]
    # Bootstrap replicates: [S, I, Bias, B].
    edge_bs = edge @ weights.T
    fills_bs = fills @ weights.T
    per_fill_bs = edge_bs / fills_bs
    cost_bs = per_fill_bs - per_fill_bs[:, :, zero:zero + 1, :]

    def ci(replicates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (np.percentile(replicates, 2.5, axis=-1),
                np.percentile(replicates, 97.5, axis=-1))

    pf_lo, pf_hi = ci(per_fill_bs)
    cost_lo, cost_hi = ci(cost_bs)
    settle_mean = settle.mean(-1)
    settle_sem = settle.std(-1, ddof=1) / np.sqrt(NUM_SEEDS)

    cells = []
    for (s, spread), (i, informed), (b, bias) in itertools.product(
            enumerate(SPREAD_GRID), enumerate(INFORMED_GRID), enumerate(BIAS_GRID)):
        cells.append({
            "spread": spread,
            "informed_fraction": informed,
            "calibration_bias": bias,
            "mean_edge_pnl": edge[s, i, b].mean(),
            "mean_terminal_pnl": terminal[s, i, b].mean(),
            "mean_fill_count": fills[s, i, b].mean(),
            "edge_cents_per_contract": 100 * per_fill[s, i, b],
            "edge_cents_lo": 100 * pf_lo[s, i, b],
            "edge_cents_hi": 100 * pf_hi[s, i, b],
            "cost_cents_per_contract": -100 * cost[s, i, b],
            "cost_cents_lo": -100 * cost_hi[s, i, b],
            "cost_cents_hi": -100 * cost_lo[s, i, b],
            "informed_adverse_selection": informed_as[s, i, b].mean(),
            "settlement_mean": settle_mean[s, i, b],
            "settlement_z": settle_mean[s, i, b] / settle_sem[s, i, b],
        })
    cells = pd.DataFrame(cells)

    budgets = []
    mean_edge = edge.mean(-1)                          # [S, I, Bias]
    mean_edge_bs = edge_bs / NUM_SEEDS                 # [S, I, Bias, B]
    for (s, spread), (i, informed) in itertools.product(
            enumerate(SPREAD_GRID), enumerate(INFORMED_GRID)):
        point = {side: budget_from_curve(mean_edge[s, i], side) for side in (1, -1)}
        reps = {side: np.array([budget_from_curve(mean_edge_bs[s, i, :, k], side)
                                for k in range(NUM_BOOTSTRAP)])
                for side in (1, -1)}
        both = np.minimum(reps[1], reps[-1])
        # Fit expected edge per contract as a quadratic in bias.
        coeffs = np.polyfit(BIAS_GRID, 100 * per_fill[s, i], 2)
        fitted = np.polyval(coeffs, BIAS_GRID)
        resid = 100 * per_fill[s, i] - fitted
        total = 100 * per_fill[s, i] - (100 * per_fill[s, i]).mean()
        budgets.append({
            "spread": spread,
            "informed_fraction": informed,
            "edge_cents_at_zero_bias": 100 * per_fill[s, i, zero],
            "budget_positive_bias": point[1],
            "budget_negative_bias": point[-1],
            "budget": min(point[1], point[-1]),
            # "nearest" keeps percentiles defined when replicates are inf.
            "budget_lo": np.percentile(both, 2.5, method="nearest"),
            "budget_hi": np.percentile(both, 97.5, method="nearest"),
            "quad_c2_cents_per_unit_bias2": coeffs[0],
            "quad_c1_cents_per_unit_bias": coeffs[1],
            "quad_r2": 1 - (resid ** 2).sum() / (total ** 2).sum(),
        })
    return cells, pd.DataFrame(budgets)


def style_axis(ax: plt.Axes) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY)


def plot_per_fill(cells: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(SPREAD_GRID), figsize=(15, 4.6), sharey=True)
    for ax, spread in zip(axes, SPREAD_GRID):
        for color, informed in zip(INFORMED_COLORS, PLOT_INFORMED):
            sub = cells[np.isclose(cells["spread"], spread)
                        & np.isclose(cells["informed_fraction"], informed)]
            bias_cents = 100 * sub["calibration_bias"]
            ax.fill_between(bias_cents, sub["edge_cents_lo"],
                            sub["edge_cents_hi"], color=color, alpha=0.18,
                            linewidth=0)
            ax.plot(bias_cents, sub["edge_cents_per_contract"],
                    color=color, linewidth=2, marker="o", markersize=4,
                    label=f"{informed:.0%}")
        ax.axhline(0.0, color=INK_SECONDARY, linewidth=1)
        ax.axhline(100 * spread / 2, color=INK_SECONDARY, linewidth=1,
                   linestyle=":")
        ax.text(100 * BIAS_GRID[0], 100 * spread / 2, " half-spread", va="bottom",
                ha="left", fontsize=8, color=INK_SECONDARY)
        ax.set_title(f"Quoted spread {100 * spread:.0f}¢", color=INK, fontsize=11)
        ax.set_xlabel("Calibration bias added to MM estimate (¢)", color=INK)
        style_axis(ax)
    axes[0].set_ylabel("Expected edge per contract (¢)", color=INK)
    axes[-1].legend(title="Informed share", frameon=False, fontsize=8,
                    title_fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Expected market-maker edge per contract vs calibration bias "
                 f"({NUM_SEEDS} seeds per point, martingale process, 95% bootstrap CI)",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_budget(budgets: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for color, spread in zip(SPREAD_COLORS, SPREAD_GRID):
        sub = budgets[np.isclose(budgets["spread"], spread)]
        x = 100 * sub["informed_fraction"].to_numpy()
        # A budget beyond the bias grid is censored: draw it at the grid edge.
        edge_cents = 100 * BIAS_GRID.max()
        y = np.minimum(100 * sub["budget"].to_numpy(), edge_cents)
        lo = np.minimum(100 * sub["budget_lo"].to_numpy(), edge_cents)
        hi = np.minimum(100 * sub["budget_hi"].to_numpy(), edge_cents)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5,
                label=f"{100 * spread:.0f}¢ spread")
        ax.annotate(f"{100 * spread:.0f}¢", (x[0], y[0]), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=8, color=INK_SECONDARY)
    ax.set_xlabel("Informed share of arriving traders (%)", color=INK)
    ax.set_ylabel("Calibration budget: max |bias| still profitable (¢)", color=INK)
    ax.set_title("How wrong can a market maker be and still make money?",
                 color=INK, fontsize=12)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8)
    style_axis(ax)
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

    cells, budgets = summarise(runs)
    cells.to_csv(RESULTS_DIR / "calibration_cost_cells.csv", index=False)
    budgets.to_csv(RESULTS_DIR / "calibration_budget.csv", index=False)

    z = cells["settlement_z"].abs()
    print(f"\nSettlement term mean-zero check: max |z| = {z.max():.2f} over "
          f"{len(cells)} cells; {int((z > 3).sum())} cells with |z| > 3 "
          f"(about {0.0027 * len(cells):.1f} expected by chance).")

    at_default = cells[np.isclose(cells["spread"], 0.04)]
    table = at_default.pivot(index="informed_fraction", columns="calibration_bias",
                             values="edge_cents_per_contract")
    print("\nExpected edge per contract (cents), 4c spread "
          "(rows: informed share, cols: bias):")
    print(table.round(2).to_string())
    print("\nCalibration budget (|bias| in cents, inf = beyond the grid):")
    shown = budgets.assign(
        budget_cents=100 * budgets["budget"],
        lo=100 * budgets["budget_lo"], hi=100 * budgets["budget_hi"])
    print(shown[["spread", "informed_fraction", "edge_cents_at_zero_bias",
                 "budget_cents", "lo", "hi", "quad_r2"]].round(2).to_string(index=False))

    plot_per_fill(cells, RESULTS_DIR / "calibration_cost_per_fill.png")
    plot_budget(budgets, RESULTS_DIR / "calibration_budget.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
