#!/usr/bin/env python3
"""
paper_zeroshot.py — paper-ready zero-shot metric bucket plots + aggregated tables
=====================================================================================
Reads all 8 results/<metric>_only/<metric>_scores.tsv files and produces:

  1. 24 bucket-wise plots (3 models x 8 metrics), each B1-B10 on x, metric on y,
     one colored line per language pair (12 pairs). LOW tier (the primary/default
     tier throughout this pipeline — see note in module docstring if MEDIUM or a
     combined view is wanted instead).
  2. 2 tier tables (LOW, MEDIUM): rows = 12 pairs, columns = 8 metrics, each cell
     "nllb/mbart/m2m100" (overall, mean across B1-B10).
  3. 3 model tables (nllb, mbart, m2m100): rows = 12 pairs, columns = 8 metrics,
     each cell "LOW/MEDIUM".

Output: results/paper_content/zeroshot/{plots,tables}/

Usage:
  python scripts/paper_zeroshot.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from metric_common import ROOT, TIERS, MODELS, BUCKETS, ALL_PAIRS, ALL_METRICS
import plot_pms as pp

MODEL_COLORS = pp.MODEL_COLORS

OUT_ROOT   = ROOT / "results" / "paper_content" / "zeroshot"
PLOTS_DIR  = OUT_ROOT / "plots"
TABLES_DIR = OUT_ROOT / "tables"

# fwd/bwd pairs kept adjacent, matching the GRAD long table's pair ordering too
PAIR_ORDER = ["cs-en", "en-cs", "de-en", "en-de", "de-fr", "fr-de",
              "en-ru", "ru-en", "en-hi", "hi-en", "en-fr", "fr-en"]


def pair_palette(pairs):
    cmap = plt.cm.get_cmap("tab20", len(pairs))
    return {p: cmap(i) for i, p in enumerate(pairs)}


def load_all_metrics():
    """(metric, tier, pair, model, bucket) -> value, bucket="ALL" = overall."""
    data = {}
    for m in ALL_METRICS:
        tsv = ROOT / "results" / f"{m}_only" / f"{m}_scores.tsv"
        if not tsv.exists():
            print(f"  [WARN] missing {tsv}, skipping {m}")
            continue
        df = pd.read_csv(tsv, sep="\t")
        for r in df.itertuples():
            data[(m, r.tier, r.pair, r.model, r.bucket)] = getattr(r, m)
    return data


def plot_bucket_curves_by_model(data, tier="LOW"):
    """by_model/<model>/<metric>.png — x=bucket, one colored line per lang pair (12)."""
    out_dir = PLOTS_DIR / "by_model"
    palette = pair_palette(ALL_PAIRS)
    bucket_x = list(range(1, 11))

    for model in MODELS:
        model_dir = out_dir / model
        model_dir.mkdir(parents=True, exist_ok=True)
        for metric in ALL_METRICS:
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            any_line = False
            for pair in ALL_PAIRS:
                ys = [data.get((metric, tier, pair, model, b)) for b in BUCKETS]
                if all(v is None for v in ys):
                    continue
                ax.plot(bucket_x, ys, marker="o", markersize=3, lw=1.6,
                       color=palette[pair], label=pair)
                any_line = True
            if not any_line:
                plt.close(fig)
                continue
            ax.set_title(f"{metric.upper()} per bucket — {model.upper()}  [{tier}]",
                        fontsize=11, fontweight="bold")
            ax.set_xlabel("Bucket")
            ax.set_xticks(bucket_x)
            ax.set_xticklabels(BUCKETS, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel(metric.upper())
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.legend(fontsize=6.5, ncol=2, loc="best", title="Lang pair")
            fig.tight_layout()
            fpath = model_dir / f"{metric}.png"
            fig.savefig(fpath, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"    Saved: {fpath.relative_to(PLOTS_DIR)}")


def plot_bucket_curves_by_pair(data, tier="LOW"):
    """by_pair/<pair>/<metric>.png — x=bucket, one colored line per model (3)."""
    out_dir = PLOTS_DIR / "by_pair"
    bucket_x = list(range(1, 11))

    for pair in ALL_PAIRS:
        pair_dir = out_dir / pair
        pair_dir.mkdir(parents=True, exist_ok=True)
        for metric in ALL_METRICS:
            fig, ax = plt.subplots(figsize=(6.5, 5))
            any_line = False
            for model in MODELS:
                ys = [data.get((metric, tier, pair, model, b)) for b in BUCKETS]
                if all(v is None for v in ys):
                    continue
                ax.plot(bucket_x, ys, marker="o", markersize=4, lw=2,
                       color=MODEL_COLORS.get(model), label=model)
                any_line = True
            if not any_line:
                plt.close(fig)
                continue
            ax.set_title(f"{metric.upper()} per bucket — {pair}  [{tier}]",
                        fontsize=11, fontweight="bold")
            ax.set_xlabel("Bucket")
            ax.set_xticks(bucket_x)
            ax.set_xticklabels(BUCKETS, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel(metric.upper())
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.legend(fontsize=9, title="Model")
            fig.tight_layout()
            fpath = pair_dir / f"{metric}.png"
            fig.savefig(fpath, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"    Saved: {fpath.relative_to(PLOTS_DIR)}")


def build_tier_tables(data):
    """2 tables (LOW, MEDIUM): rows=pairs, cols=metrics, cell='nllb/mbart/m2m100'."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for tier in TIERS:
        lines.append("=" * 130)
        lines.append(f"  ZERO-SHOT METRICS — {tier} tier  (cell format: nllb/mbart/m2m100, overall mean across B1-B10)")
        lines.append("=" * 130)
        header = f"  {'Pair':<9}" + "".join(f"{m.upper():>21}" for m in ALL_METRICS)
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for pair in PAIR_ORDER:
            row = f"  {pair:<9}"
            for metric in ALL_METRICS:
                vals = [data.get((metric, tier, pair, model, "ALL")) for model in MODELS]
                cell = "/".join(f"{v:.2f}" if v is not None else "--" for v in vals)
                row += f"{cell:>21}"
            lines.append(row)
        lines.append("")

    out_path = TABLES_DIR / "zeroshot_by_tier.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Wrote {out_path}")


def build_model_tables(data):
    """3 tables (nllb, mbart, m2m100): rows=pairs, cols=metrics, cell='LOW/MEDIUM/HIGH'."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cell_label = "/".join(TIERS)
    lines = []
    for model in MODELS:
        lines.append("=" * 150)
        lines.append(f"  ZERO-SHOT METRICS — {model.upper()}  (cell format: {cell_label}, overall mean across B1-B10)")
        lines.append("=" * 150)
        header = f"  {'Pair':<9}" + "".join(f"{m.upper():>21}" for m in ALL_METRICS)
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for pair in PAIR_ORDER:
            row = f"  {pair:<9}"
            for metric in ALL_METRICS:
                vals = [data.get((metric, tier, pair, model, "ALL")) for tier in TIERS]
                cell = "/".join(f"{v:.2f}" if v is not None else "--" for v in vals)
                row += f"{cell:>21}"
            lines.append(row)
        lines.append("")

    out_path = TABLES_DIR / "zeroshot_by_model.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Wrote {out_path}")


def main():
    print("Loading all 8 metrics...")
    data = load_all_metrics()

    print("\n[1/4] Bucket-wise plots by model (LOW tier, 24 total)...")
    plot_bucket_curves_by_model(data, tier="LOW")

    print("\n[2/4] Bucket-wise plots by lang pair (LOW tier, 96 total)...")
    plot_bucket_curves_by_pair(data, tier="LOW")

    print("\n[3/4] Tier tables (2)...")
    build_tier_tables(data)

    print("\n[4/4] Model tables (3)...")
    build_model_tables(data)

    print(f"\nDone. Output under {OUT_ROOT}")


if __name__ == "__main__":
    main()
