"""Two fixes to the model's biggest blind spots: elastic noise traders, a rival.

Part A - elastic noise traders. In the base model noise traders ignore the
spread, so widening it is free and the calibration budget it buys is an upper
bound (docs/calibration_cost.md). Here they trade with probability
0.30 * exp(-k * (spread - 4c)). k = 17.3 halves noise volume for every extra
4c of spread; k = 40 cuts it by 80%. With volume at stake the market maker
cares about expected P&L per period, not per contract, so the budget below is
measured on total expected edge, and the best spread is the one that
maximises it.

Part B - a rival market maker. The MM under study (bias b) competes with a
calibrated rival on the same contract; orders go to the best price. When the
biased MM's quote is the best price on one side it is usually because it is
wrong there, so it fills exactly the orders it should not want.

Both parts keep common random numbers: the latent path and trader signals do
not depend on the spread, the elasticity or the rival (checked below).

Outputs:
    results/competition_spread.csv       Part A cells
    results/competition_spread_budget.csv
    results/competition_rival.csv        Part B cells
    results/competition_rival_budget.csv
    results/competition_spread.png
    results/competition_rival.png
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
DATA_DIR = REPO_ROOT / "data" / "competition"
RESULTS_DIR = REPO_ROOT / "results"

BIAS_GRID = cc.BIAS_GRID
NUM_SEEDS = 40
NUM_STEPS = 2000
MAX_WORKERS = 8
ELASTICITIES = [0.0, 17.3, 40.0]
ELASTICITY_LABELS = {0.0: "price-insensitive (k = 0)",
                     17.3: "k = 17.3 (+4¢ halves volume)",
                     40.0: "k = 40 (+4¢ cuts volume 80%)"}
SPREADS_A = [0.02, 0.04, 0.06, 0.08, 0.10]
INFORMED_A = [0.1, 0.3]
INFORMED_B = [0.1, 0.3]
ELASTICITIES_B = [0.0, 17.3]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]


def run_one(args: tuple) -> dict:
    binary, part, spread, informed, bias, elasticity, rival, seed = args
    command = [binary, "--seed", str(seed), "--steps", str(NUM_STEPS),
               "--spread", f"{spread:.4f}", "--informed-fraction", f"{informed:.4f}",
               "--bias", f"{bias:.4f}", "--prob-process", "martingale",
               "--noise-elasticity", f"{elasticity:.4f}", "--log-detail", "1"]
    if rival:
        command += ["--rival-bias", "0", "--rival-spread", f"{spread:.4f}"]
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "run"
        subprocess.run(command + ["--out-prefix", str(prefix)],
                       check=True, capture_output=True)
        summary = pd.read_csv(f"{prefix}_summary.csv").iloc[0]
        mms = pd.read_csv(f"{prefix}_mms.csv").set_index("mm_id")
        fills = pd.read_csv(f"{prefix}_fills.csv")

    outcome = float(summary["event_outcome"])
    row = {"part": part, "spread": spread, "informed_fraction": informed,
           "calibration_bias": bias, "elasticity": elasticity, "rival": rival,
           "seed": seed, "terminal_probability": float(summary["terminal_probability"])}
    for mm_id in mms.index:
        mine = fills[fills["mm_id"] == mm_id]
        d_inv = mine["mm_inventory_change"].to_numpy(dtype=float)
        p_true = mine["latent_probability"].to_numpy()
        edge = float(np.sum(d_inv * (p_true - mine["fill_price"].to_numpy())))
        settlement = float(np.sum(d_inv * (outcome - p_true)))
        if abs(edge + settlement - float(mms.loc[mm_id, "terminal_pnl"])) > cc.IDENTITY_TOL:
            raise RuntimeError(f"decomposition identity failed for mm {mm_id}: {command}")
        tag = "mm" if mm_id == 0 else "rival"
        row[f"{tag}_edge_pnl"] = edge
        row[f"{tag}_settlement"] = settlement
        row[f"{tag}_fill_count"] = int(mms.loc[mm_id, "fill_count"])
        row[f"{tag}_informed_fill_count"] = int(mms.loc[mm_id, "informed_fill_count"])
    return row


def run_sweep(binary: Path) -> pd.DataFrame:
    grid = [(str(binary), "A", s, i, b, k, False, seed) for s, i, b, k, seed in
            itertools.product(SPREADS_A, INFORMED_A, BIAS_GRID, ELASTICITIES, range(NUM_SEEDS))]
    grid += [(str(binary), "B", 0.04, i, b, k, r, seed) for i, b, k, r, seed in
             itertools.product(INFORMED_B, BIAS_GRID, ELASTICITIES_B, [False, True],
                               range(NUM_SEEDS))]
    print(f"Running {len(grid)} simulations ({NUM_SEEDS} seeds per cell)...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return pd.DataFrame(pool.map(run_one, grid, chunksize=16))


def bootstrap_weights() -> np.ndarray:
    rng = np.random.default_rng(cc.BOOTSTRAP_SEED)
    draws = rng.integers(0, NUM_SEEDS, size=(cc.NUM_BOOTSTRAP, NUM_SEEDS))
    return np.stack([np.bincount(d, minlength=NUM_SEEDS) for d in draws])


def curve_summary(group: pd.DataFrame, weights: np.ndarray, prefix: str = "mm") -> tuple:
    """Per-bias cells and the calibration budget of one bias curve."""
    edge = group.pivot(index="calibration_bias", columns="seed",
                       values=f"{prefix}_edge_pnl").to_numpy()
    fills = group.pivot(index="calibration_bias", columns="seed",
                        values=f"{prefix}_fill_count").to_numpy(dtype=float)
    total_bs = (edge @ weights.T) / NUM_SEEDS
    per_contract_bs = 100 * (edge @ weights.T) / np.maximum(fills @ weights.T, 1)
    cells = pd.DataFrame({
        "calibration_bias": BIAS_GRID,
        "edge_per_run": edge.mean(1),
        "edge_per_run_lo": np.percentile(total_bs, 2.5, axis=1),
        "edge_per_run_hi": np.percentile(total_bs, 97.5, axis=1),
        "edge_cents_per_contract": 100 * edge.sum(1) / np.maximum(fills.sum(1), 1),
        "edge_cents_lo": np.percentile(per_contract_bs, 2.5, axis=1),
        "edge_cents_hi": np.percentile(per_contract_bs, 97.5, axis=1),
        "mean_fill_count": fills.mean(1),
    })
    point = min(cc.budget_from_curve(edge.mean(1), 1), cc.budget_from_curve(edge.mean(1), -1))
    reps = np.array([min(cc.budget_from_curve(total_bs[:, k], 1),
                         cc.budget_from_curve(total_bs[:, k], -1))
                     for k in range(cc.NUM_BOOTSTRAP)])
    budget = {"budget": point,
              "budget_lo": np.percentile(reps, 2.5, method="nearest"),
              "budget_hi": np.percentile(reps, 97.5, method="nearest")}
    return cells, budget


def summarise(runs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    weights = bootstrap_weights()
    out = {}
    for part, keys in (("A", ["spread", "informed_fraction", "elasticity"]),
                       ("B", ["informed_fraction", "elasticity", "rival"])):
        cell_frames, budget_rows = [], []
        for key, group in runs[runs["part"] == part].groupby(keys):
            cells, budget = curve_summary(group, weights)
            labels = dict(zip(keys, key))
            if part == "B" and labels["rival"]:
                rival_cells, _ = curve_summary(group, weights, prefix="rival")
                cells["rival_edge_per_run"] = rival_cells["edge_per_run"].to_numpy()
                share = group.groupby("calibration_bias")[["mm_fill_count", "rival_fill_count"]].sum()
                cells["mm_fill_share"] = (share["mm_fill_count"]
                                          / share.sum(axis=1)).to_numpy()
                informed = group.groupby("calibration_bias")["mm_informed_fill_count"].sum()
                cells["mm_informed_share_of_fills"] = (
                    informed / share["mm_fill_count"]).to_numpy()
            cell_frames.append(cells.assign(**labels))
            budget_rows.append({**labels, **budget})
        out[f"{part}_cells"] = pd.concat(cell_frames, ignore_index=True)
        out[f"{part}_budget"] = pd.DataFrame(budget_rows)
    return out


def check_common_random_numbers(runs: pd.DataFrame) -> None:
    """The latent path must not depend on spread, elasticity or the rival."""
    spread = runs.groupby(["seed"])["terminal_probability"].nunique()
    if (spread != 1).any():
        raise RuntimeError("latent path changed across configurations of one seed")
    print("Common random numbers: terminal probability identical across all "
          f"{len(runs) // runs['seed'].nunique()} configurations of every seed.")


def plot_spread(cells: pd.DataFrame, budgets: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    informed = 0.3
    for ax, bias in zip(axes[:2], [0.0, 0.10]):
        for color, marker, k in zip(COLORS, MARKERS, ELASTICITIES):
            sub = cells[np.isclose(cells["informed_fraction"], informed)
                        & np.isclose(cells["elasticity"], k)
                        & np.isclose(cells["calibration_bias"], bias)].sort_values("spread")
            x = 100 * sub["spread"]
            ax.fill_between(x, sub["edge_per_run_lo"], sub["edge_per_run_hi"],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(x, sub["edge_per_run"], color=color, linewidth=2, marker=marker,
                    markersize=6, label=ELASTICITY_LABELS[k])
        ax.axhline(0.0, color=cc.INK_SECONDARY, linewidth=1)
        ax.set_title(f"Bias {100 * bias:.0f}¢, {informed:.0%} informed", color=cc.INK, fontsize=11)
        ax.set_xlabel("Quoted spread (¢)", color=cc.INK)
        ax.set_ylabel("Expected P&L per run (2,000 steps)", color=cc.INK)
        cc.style_axis(ax)
    ax = axes[2]
    for color, marker, k in zip(COLORS, MARKERS, ELASTICITIES):
        sub = budgets[np.isclose(budgets["informed_fraction"], informed)
                      & np.isclose(budgets["elasticity"], k)].sort_values("spread")
        cap = 100 * BIAS_GRID.max()
        x = 100 * sub["spread"]
        ax.fill_between(x, np.minimum(100 * sub["budget_lo"], cap),
                        np.minimum(100 * sub["budget_hi"], cap), color=color, alpha=0.15,
                        linewidth=0)
        ax.plot(x, np.minimum(100 * sub["budget"], cap), color=color, linewidth=2,
                marker=marker, markersize=6, label=ELASTICITY_LABELS[k])
    ax.set_title(f"Calibration budget, {informed:.0%} informed", color=cc.INK, fontsize=11)
    ax.set_xlabel("Quoted spread (¢)", color=cc.INK)
    ax.set_ylabel("Max |bias| with expected P&L ≥ 0 (¢)", color=cc.INK)
    ax.set_ylim(bottom=0)
    cc.style_axis(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("When noise traders care about the spread, widening it stops being free",
                 color=cc.INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_rival(cells: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, informed in zip(axes[:2], INFORMED_B):
        for color, marker, (rival, label) in zip(
                COLORS, MARKERS, [(False, "alone"), (True, "with a calibrated rival")]):
            sub = cells[np.isclose(cells["informed_fraction"], informed)
                        & np.isclose(cells["elasticity"], 0.0)
                        & (cells["rival"] == rival)]
            x = 100 * sub["calibration_bias"]
            ax.fill_between(x, sub["edge_cents_lo"], sub["edge_cents_hi"], color=color,
                            alpha=0.15, linewidth=0)
            ax.plot(x, sub["edge_cents_per_contract"], color=color, linewidth=2,
                    marker=marker, markersize=5, label=label)
        ax.axhline(0.0, color=cc.INK_SECONDARY, linewidth=1)
        ax.set_title(f"4¢ spread, {informed:.0%} informed", color=cc.INK, fontsize=11)
        ax.set_xlabel("Calibration bias of the MM under study (¢)", color=cc.INK)
        ax.set_ylabel("Expected edge per contract (¢)", color=cc.INK)
        cc.style_axis(ax)
    axes[1].legend(frameon=False, fontsize=8, loc="lower center")
    ax = axes[2]
    for color, marker, informed in zip(COLORS, MARKERS, INFORMED_B):
        sub = cells[np.isclose(cells["informed_fraction"], informed)
                    & np.isclose(cells["elasticity"], 0.0) & (cells["rival"])]
        ax.plot(100 * sub["calibration_bias"], 100 * sub["mm_fill_share"], color=color,
                linewidth=2, marker=marker, markersize=5, label=f"{informed:.0%} informed")
    ax.axhline(50, color=cc.INK_SECONDARY, linewidth=1, linestyle=":")
    ax.set_title("Share of all fills that go to the MM under study", color=cc.INK, fontsize=11)
    ax.set_xlabel("Calibration bias of the MM under study (¢)", color=cc.INK)
    ax.set_ylabel("Fill share (%)", color=cc.INK)
    ax.legend(frameon=False, fontsize=8)
    cc.style_axis(ax)
    fig.suptitle("Competing with a calibrated rival: you get filled when you are wrong",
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
    check_common_random_numbers(runs)
    for column in ("mm_settlement", "rival_settlement"):
        values = runs.groupby(["part", "spread", "informed_fraction", "calibration_bias",
                               "elasticity", "rival"])[column]
        z = (values.mean() / (values.std() / np.sqrt(NUM_SEEDS))).abs().max()
        print(f"Settlement mean-zero check ({column}): max |z| = {z:.2f}")

    out = summarise(runs)
    out["A_cells"].to_csv(RESULTS_DIR / "competition_spread.csv", index=False)
    out["A_budget"].to_csv(RESULTS_DIR / "competition_spread_budget.csv", index=False)
    out["B_cells"].to_csv(RESULTS_DIR / "competition_rival.csv", index=False)
    out["B_budget"].to_csv(RESULTS_DIR / "competition_rival_budget.csv", index=False)

    a = out["A_cells"]
    print("\nPart A: expected P&L per run by spread (rows) and elasticity, 30% informed")
    for bias in (0.0, 0.05, 0.10):
        sub = a[np.isclose(a["informed_fraction"], 0.3) & np.isclose(a["calibration_bias"], bias)]
        print(f"bias {100 * bias:.0f}c:")
        print(sub.pivot(index="spread", columns="elasticity", values="edge_per_run")
              .round(1).to_string())
    ab = out["A_budget"]
    print("\nPart A: calibration budget (cents) by spread and elasticity")
    print((ab.pivot_table(index=["informed_fraction", "spread"], columns="elasticity",
                          values="budget") * 100).round(2).to_string())
    bb = out["B_budget"]
    print("\nPart B: calibration budget (cents), alone vs with a calibrated rival")
    print((bb.pivot_table(index=["informed_fraction", "elasticity"], columns="rival",
                          values="budget") * 100).round(2).to_string())
    b = out["B_cells"]
    print("\nPart B: edge per contract (cents) and fill share, k = 0")
    sub = b[np.isclose(b["elasticity"], 0.0)]
    print(sub.pivot_table(index=["informed_fraction", "calibration_bias"], columns="rival",
                          values="edge_cents_per_contract").round(2).to_string())
    print(sub[sub["rival"]].pivot_table(index="calibration_bias", columns="informed_fraction",
                                       values="mm_fill_share").round(3).to_string())

    plot_spread(out["A_cells"], out["A_budget"], RESULTS_DIR / "competition_spread.png")
    plot_rival(out["B_cells"], RESULTS_DIR / "competition_rival.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
