#!/usr/bin/env python3
"""
paper_grad.py — GRAD-v3 long table + 24 G-score bucket plots
==================================================================
1. One long table: rows = 3 models, columns = 12 lang pairs (fwd/bwd kept
   adjacent), each cell "LOW/MEDIUM" GRAD-v3 score.
2. 24 G-score plots (12 pairs x 2 tiers): y = G(c,k) bucket score, x = B1-B10,
   3 lines per plot (one per model).

Output: results/paper_content/grad/

Usage:
  python scripts/paper_grad.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp
from paper_zeroshot import PAIR_ORDER

ROOT    = pp.ROOT
TIERS   = ["LOW", "MEDIUM", "HIGH"]
MODELS  = pp.MODELS
MODEL_COLORS = pp.MODEL_COLORS
OUT_DIR = ROOT / "results" / "paper_content" / "grad"


def load_grad_scores():
    """(tier, pair) -> {model: {...}}"""
    out = {}
    for tier in TIERS:
        tdir = ROOT / "results" / "GRAD_RESULTS" / "grad_scores" / tier
        if not tdir.is_dir():
            continue
        for fpath in sorted(tdir.glob("*.txt")):
            pair = fpath.stem
            text = fpath.read_text(encoding="utf-8", errors="replace")
            out[(tier, pair)] = pp.parse_grad_scores(text)
    return out


def build_long_table(data):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cell_label = "/".join(TIERS)
    lines = []
    lines.append("=" * 190)
    lines.append(f"  GRAD-v3 SCORES — all pairs, all models  (cell format: {cell_label})")
    lines.append("=" * 190)
    header = f"  {'Model':<8}" + "".join(f"{p:>19}" for p in PAIR_ORDER)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for model in MODELS:
        row = f"  {model:<8}"
        for pair in PAIR_ORDER:
            vals = []
            for tier in TIERS:
                info = data.get((tier, pair), {}).get(model)
                vals.append(f"{info['grad']:.3f}" if info else "--")
            row += f"{'/'.join(vals):>19}"
        lines.append(row)

    out_path = OUT_DIR / "grad_long_table.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


def plot_g_scores(data):
    plots_dir = OUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    bucket_x = list(range(1, 11))
    bucket_labels = [f"B{i}" for i in range(1, 11)]

    for tier in TIERS:
        for pair in PAIR_ORDER:
            model_data = data.get((tier, pair))
            if not model_data:
                continue
            fig, ax = plt.subplots(figsize=(6.5, 5))
            any_line = False
            for model in MODELS:
                info = model_data.get(model)
                if not info or len(info.get("g", [])) != 10:
                    continue
                ax.plot(bucket_x, info["g"], marker="o", markersize=4, lw=2,
                       color=MODEL_COLORS.get(model), label=model)
                any_line = True
            if not any_line:
                plt.close(fig)
                continue
            ax.set_title(f"GRAD G-score per bucket — {pair}  [{tier}]", fontsize=11, fontweight="bold")
            ax.set_xlabel("Bucket")
            ax.set_xticks(bucket_x)
            ax.set_xticklabels(bucket_labels, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("G(c,k)")
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.legend(fontsize=9, title="Model")
            fig.tight_layout()
            fpath = plots_dir / f"{tier}_{pair}.png"
            fig.savefig(fpath, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {fpath.relative_to(OUT_DIR)}")


def main():
    data = load_grad_scores()
    print("[1/2] GRAD long table...")
    build_long_table(data)
    print("\n[2/2] 24 G-score plots...")
    plot_g_scores(data)
    print(f"\nDone. Output under {OUT_DIR}")


if __name__ == "__main__":
    main()
