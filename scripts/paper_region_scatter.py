#!/usr/bin/env python3
"""
paper_region_scatter.py — region scatter plot with B1-B5 / B6-B10 slope windows
=====================================================================================
The original GRAD-v3 pipeline (scripts/calculate_grad_v3.py) computes:
  beta_early = slope of G(c,k) over buckets B1-B6 (overlapping B5-B6 with beta_late)
  beta_late  = slope of G(c,k) over buckets B5-B10
This script recomputes both slopes from the same G-profile (already stored per
bucket in each grad_scores.txt, via parse_grad_scores' 'g' field — no need to
touch calculate_grad_v3.py or recompute GRAD-v3 itself) using a clean, non-
overlapping split instead:
  beta_early_v2 = slope of G(c,k) over buckets B1-B5
  beta_late_v2  = slope of G(c,k) over buckets B6-B10
then reclassifies each (tier, pair, model) point with the same thresholds
plot_pms._classify() already uses, and reports how many points' profile class
changed vs. the original B1-B6/B5-B10 slopes.

Usage:
  python scripts/paper_region_scatter.py
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp
from plot_final_results import MODEL_MARKERS, _draw_region_background
from paper_zeroshot import pair_palette, ALL_PAIRS

ROOT    = pp.ROOT
TIERS   = ["LOW", "MEDIUM", "HIGH"]
MODELS  = pp.MODELS
OUT_DIR = ROOT / "results" / "paper_content" / "region_scatter"


def load_grad_scores():
    """(tier, pair) -> {model: {..., g:[10], beta_early, beta_late, profile}}"""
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


def recompute_slopes(g):
    """g: list of 10 G(c,k) bucket values. Returns (beta_early_v2, beta_late_v2)
    from a clean 5/5 split, same np.polyfit(deg=1) convention as calculate_grad_v3.py."""
    be = float(np.polyfit([1, 2, 3, 4, 5], g[0:5], 1)[0])
    bl = float(np.polyfit([6, 7, 8, 9, 10], g[5:10], 1)[0])
    return be, bl


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grad_data = load_grad_scores()

    points = []  # (tier, pair, model, be_old, bl_old, be_new, bl_new, class_old, class_new)
    for (tier, pair), model_data in grad_data.items():
        for model, info in model_data.items():
            g = info.get("g", [])
            if len(g) != 10:
                continue
            be_old, bl_old = info.get("beta_early", 0.0), info.get("beta_late", 0.0)
            class_old = info.get("profile") or pp._classify(be_old, bl_old)
            be_new, bl_new = recompute_slopes(g)
            class_new = pp._classify(be_new, bl_new)
            points.append((tier, pair, model, be_old, bl_old, be_new, bl_new, class_old, class_new))

    # ── Full region table — all points, new (B1-B5/B6-B10) slopes/classification only ──
    from paper_zeroshot import PAIR_ORDER
    by_key = {(tier, pair, model): (be_n, bl_n, c_n)
              for tier, pair, model, _, _, be_n, bl_n, _, c_n in points}

    report = []
    report.append("=" * 100)
    report.append("  REGION PROFILE TABLE — slopes on B1-B5 / B6-B10")
    report.append("=" * 100)

    # ── Per-tier profile-count summary ──────────────────────────────────────
    for tier in TIERS:
        tier_entries = [(pair, model, c) for (t, pair, model), (_, _, c) in by_key.items() if t == tier]
        counts = {}
        members = {}
        for pair, model, c in tier_entries:
            counts[c] = counts.get(c, 0) + 1
            members.setdefault(c, []).append(f"{pair}({model})")

        report.append(f"\n[{tier}] profile counts ({len(tier_entries)} (pair,model) points)")
        report.append("  " + "-" * 96)
        for c in sorted(counts, key=lambda k: -counts[k]):
            report.append(f"  {c:<12} {counts[c]:>3}   " + ", ".join(sorted(members[c])))

    report.append("")

    # ── Full per-point table ─────────────────────────────────────────────────
    for tier in TIERS:
        report.append(f"\n[{tier}]")
        header = f"  {'Pair':<9}{'Model':<9}{'beta_early':>12}{'beta_late':>12}  {'Profile':<12}"
        report.append(header)
        report.append("  " + "-" * (len(header) - 2))
        for pair in PAIR_ORDER:
            for model in MODELS:
                entry = by_key.get((tier, pair, model))
                if entry is None:
                    continue
                be_n, bl_n, c_n = entry
                report.append(f"  {pair:<9}{model:<9}{be_n:>12.4f}{bl_n:>12.4f}  {c_n:<12}")

    report_path = OUT_DIR / "region_profile_table.txt"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nWrote {report_path}")

    # ── Plot (paper style, one panel per tier, new slopes) ──────────────────
    palette = pair_palette(ALL_PAIRS)
    all_be = [p[5] for p in points]
    all_bl = [p[6] for p in points]
    pad_x = 0.08 * (max(all_be) - min(all_be) + 1e-6)
    pad_y = 0.08 * (max(all_bl) - min(all_bl) + 1e-6)
    xlim = (min(all_be) - pad_x, max(all_be) + pad_x)
    ylim = (min(all_bl) - pad_y, max(all_bl) + pad_y)

    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
                         "axes.linewidth": 0.9})

    for tier in TIERS:
        tier_points = [p for p in points if p[0] == tier]
        if not tier_points:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        _draw_region_background(ax, xlim, ylim)
        ax.axvline(-0.05, color="#999999", lw=1.0, ls="--", zorder=1)
        ax.axvline(0.05,  color="#999999", lw=1.0, ls="--", zorder=1)
        ax.axhline(-0.02, color="#999999", lw=1.0, ls="--", zorder=1)
        ax.axhline(0.02,  color="#999999", lw=1.0, ls="--", zorder=1)
        ax.axvline(0, color="black", lw=0.7, alpha=0.5, zorder=1)
        ax.axhline(0, color="black", lw=0.7, alpha=0.5, zorder=1)

        zone_labels = {
            "MONOTONE":  (xlim[0] + 0.03 * (xlim[1] - xlim[0]), ylim[0] + 0.05 * (ylim[1] - ylim[0])),
            "EARLY":     (xlim[0] + 0.03 * (xlim[1] - xlim[0]), 0.021 if 0.021 < ylim[1] else ylim[1] * 0.5),
            "LATE":      (0.001, ylim[0] + 0.05 * (ylim[1] - ylim[0])),
            "IMPROVING": (xlim[1] - 0.03 * (xlim[1] - xlim[0]), ylim[1] - 0.05 * (ylim[1] - ylim[0])),
            "FLAT":      (-0.045 if -0.045 > xlim[0] else xlim[0] * 0.5, -0.001),
        }
        for cls, (tx, ty) in zone_labels.items():
            if xlim[0] < tx < xlim[1] and ylim[0] < ty < ylim[1]:
                ax.text(tx, ty, cls.title(), fontsize=8, color=pp.PROFILE_COLORS.get(cls, "#333"),
                       alpha=0.85, fontweight="bold", ha="left", va="bottom", zorder=2)

        pairs_plotted, models_plotted = set(), set()
        for _, pair, model, _, _, be_n, bl_n, _, _ in tier_points:
            ax.scatter(be_n, bl_n, s=95, color=palette[pair], marker=MODEL_MARKERS.get(model, "o"),
                      edgecolors="white", linewidths=0.8, alpha=0.92, zorder=5)
            pairs_plotted.add(pair)
            models_plotted.add(model)

        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_title(tier, fontweight="bold")
        ax.set_xlabel(r"$\beta_{early}$  (slope on B1–B5)")
        ax.set_ylabel(r"$\beta_{late}$  (slope on B6–B10)")
        ax.grid(True, alpha=0.25, linestyle=":")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        pair_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=palette[p],
                                   markeredgecolor="white", markersize=9, label=p)
                       for p in ALL_PAIRS if p in pairs_plotted]
        model_handles = [plt.Line2D([0], [0], marker=MODEL_MARKERS[m], color="w",
                                    markerfacecolor="#555555", markeredgecolor="white",
                                    markersize=10, label=m) for m in MODELS if m in models_plotted]
        leg1 = fig.legend(handles=pair_handles, title="Lang pair", loc="upper left",
                          bbox_to_anchor=(1.005, 0.97), fontsize=8, frameon=False)
        fig.add_artist(leg1)
        fig.legend(handles=model_handles, title="Model", loc="upper left",
                  bbox_to_anchor=(1.005, 0.45), frameon=False)

        fig.suptitle(f"Zero-Shot Degradation Profile Classification (B1-B5/B6-B10 slopes) — {tier}",
                    fontweight="bold", y=1.02)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fpath = OUT_DIR / f"{tier}.{ext}"
            fig.savefig(fpath, dpi=300, bbox_inches="tight")
            print(f"    Saved: {fpath.name}")
        plt.close(fig)

    plt.rcParams.update(plt.rcParamsDefault)
    matplotlib.use("Agg")


if __name__ == "__main__":
    main()
