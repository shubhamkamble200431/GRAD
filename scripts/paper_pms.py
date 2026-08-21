#!/usr/bin/env python3
"""
paper_pms.py — PMS tables (GRAD vs 8 reference metrics) + 18 regression plots
====================================================================================
PMS (Profile Monotonicity Score) = R^2 of an OLS fit on the min-max-normalized
B1-B10 bucket trajectory (plot_pms.pms(); TER is sign-flipped since lower TER is
better, same convention used everywhere else in this pipeline).

1. 2 tables (LOW, MEDIUM): rows = 12 pairs, columns = GRAD + 8 reference metrics
   (9 total), each cell "nllb/mbart/m2m100" PMS value.
2. 18 regression plots (9 metrics x 2 tiers): for a given (metric, tier), each
   pair's bucket trajectory (averaged across the 3 models, min-max normalized)
   gets a dashed OLS regression line (12 total, one per pair), plus one solid
   line = OLS fit of the across-pair average trajectory.

Output: results/paper_content/pms/

Usage:
  python scripts/paper_pms.py
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp
from metric_common import ALL_METRICS, LOWER_BETTER
from paper_zeroshot import pair_palette, ALL_PAIRS, PAIR_ORDER, load_all_metrics
from paper_grad import load_grad_scores

ROOT     = pp.ROOT
TIERS    = ["LOW", "MEDIUM", "HIGH"]
MODELS   = pp.MODELS
BUCKETS  = [f"B{i}" for i in range(1, 11)]
OUT_DIR  = ROOT / "results" / "paper_content" / "pms"
PMS_COLS = ["grad"] + ALL_METRICS  # 9 columns


def bucket_series(grad_data, metric_data, metric, tier, pair, model):
    """10 raw bucket values (or None if any missing) for one (metric, tier, pair, model)."""
    if metric == "grad":
        info = grad_data.get((tier, pair), {}).get(model)
        g = info.get("g", []) if info else []
        return g if len(g) == 10 else None
    vals = [metric_data.get((metric, tier, pair, model, b)) for b in BUCKETS]
    return vals if all(v is not None for v in vals) else None


def build_pms_tables(grad_data, metric_data):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for tier in TIERS:
        lines.append("=" * 190)
        lines.append(f"  PMS (Profile Monotonicity Score) — {tier} tier — GRAD vs 8 reference metrics"
                    "  (cell format: nllb/mbart/m2m100)")
        lines.append("=" * 190)
        header = f"  {'Pair':<9}" + "".join(f"{c.upper():>20}" for c in PMS_COLS)
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for pair in PAIR_ORDER:
            row = f"  {pair:<9}"
            for metric in PMS_COLS:
                vals = []
                for model in MODELS:
                    series = bucket_series(grad_data, metric_data, metric, tier, pair, model)
                    if series is None:
                        vals.append(None)
                        continue
                    vals.append(pp.pms(series, is_ter=(metric in LOWER_BETTER)))
                cell = "/".join(f"{v:.3f}" if v is not None else "--" for v in vals)
                row += f"{cell:>20}"
            lines.append(row)
        lines.append("")

    out_path = OUT_DIR / "pms_tables.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


def plot_pms_regressions(grad_data, metric_data):
    plots_dir = OUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    palette = pair_palette(ALL_PAIRS)
    x = np.arange(1, 11, dtype=float)

    for tier in TIERS:
        for metric in PMS_COLS:
            is_ter = metric in LOWER_BETTER
            pair_trajectories = {}  # pair -> normalized 10-vector, averaged across models
            for pair in ALL_PAIRS:
                model_series = []
                for model in MODELS:
                    series = bucket_series(grad_data, metric_data, metric, tier, pair, model)
                    if series is None:
                        continue
                    s = [-v for v in series] if is_ter else list(series)
                    lo, hi = min(s), max(s)
                    norm = [(v - lo) / (hi - lo) if hi > lo else 0.5 for v in s]
                    model_series.append(norm)
                if model_series:
                    pair_trajectories[pair] = np.mean(model_series, axis=0)

            if not pair_trajectories:
                continue

            fig, ax = plt.subplots(figsize=(7, 5.5))
            for pair, traj in pair_trajectories.items():
                y_fit, r2 = pp._ols_line(x, traj)
                ax.plot(x, y_fit, ls="--", lw=1.4, color=palette[pair], alpha=0.85,
                       label=f"{pair} (R²={r2:.2f})")

            avg_traj = np.mean(list(pair_trajectories.values()), axis=0)
            y_fit_avg, r2_avg = pp._ols_line(x, avg_traj)
            ax.plot(x, y_fit_avg, ls="-", lw=3.2, color="black", alpha=0.9,
                   label=f"Average (R²={r2_avg:.2f})")

            ax.set_title(f"PMS regression — {metric.upper()}  [{tier}]", fontsize=11, fontweight="bold")
            ax.set_xlabel("Bucket")
            ax.set_xticks(x)
            ax.set_xticklabels(BUCKETS, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("Min-max normalized score")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.legend(fontsize=6, ncol=2, loc="best")
            fig.tight_layout()
            fpath = plots_dir / f"{tier}_{metric}.png"
            fig.savefig(fpath, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {fpath.relative_to(OUT_DIR)}")


def main():
    print("Loading GRAD scores + 8 reference metrics...")
    grad_data = load_grad_scores()
    metric_data = load_all_metrics()

    print("\n[1/2] PMS tables (2)...")
    build_pms_tables(grad_data, metric_data)

    print("\n[2/2] PMS regression plots (18)...")
    plot_pms_regressions(grad_data, metric_data)

    print(f"\nDone. Output under {OUT_DIR}")


if __name__ == "__main__":
    main()
