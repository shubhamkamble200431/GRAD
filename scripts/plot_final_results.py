#!/usr/bin/env python3
"""
plot_final_results.py — final paper-ready plots for GRAD_rebuttal
====================================================================
Pure plotting script — reads already-computed results only, computes nothing
new. Run this LAST, after:
  1. run_batch.py                          (zero-shot predictions)
  2. scripts/run_all_grad.py               (results/GRAD_RESULTS/*.txt)
  3. scripts/compute_aggregate_metrics.py  (results/metrices_results/*.json)

Produces five plot types into results/plots/<category>/ — each one purpose-built
to make it immediately legible to a reviewer what's being measured, not just a
raw dump of numbers:

  zeroshot_curves/<TIER>_zeroshot_bleu_lines.png
      One line plot per tier. All 3 models × 12 lang pairs (up to 36 lines)
      on a single axes: x = bucket (B1-B10), y = zero-shot BLEU.
      Colour = lang pair, linestyle = model. Computed directly from the raw
      predictions/zeroshot/<model>/<model>_B*.tsv files (NOT from
      results/SUMMARY/all_pairs_zeroshot_long.tsv, which run_batch.py
      overwrites — not merges — on every invocation, so it only ever
      reflects whichever pairs were processed in the *last* run).

  profile_regions/scatter_profile_regions.png
      Diagnostic version: beta_early vs beta_late scatter with a dense
      per-pixel decision-region background, coloured by GRAD profile class,
      per-point pair+model text labels. Reuses plot_pms.py's existing
      implementation directly rather than re-deriving it. Good for
      exploration, too busy for a paper figure.

  profile_regions/scatter_profile_regions_paper.{pdf,png}
      Paper-ready version of the same classification: small multiples (one
      panel per tier), a soft shaded region background (so the profile-class
      zone a point sits in is readable at a glance, not just via the
      reference lines) plus the exact decision-boundary reference lines,
      each point annotated with its language pair (so a reviewer can tell
      which point is which), colour = profile class, marker shape = model,
      clean two-part legend, publication-scale fonts. Saved as both a
      vector PDF (for \includegraphics in LaTeX) and a 300dpi PNG.

  pms_correlation/<TIER>_grad_vs_metrics_correlation.png
      One line plot per tier that has overlapping GRAD + aggregate-metric
      data. x = reference metric (BLEU, chrF, chrF++, TER, METEOR, COMET,
      BERTScore, BLEURT), y = Spearman correlation between that metric and
      the GRAD-v3 score, computed across the language pairs. One line per
      model. (Metrics with a broken/missing package in compute_aggregate_
      metrics.py show as gaps in the line, not a crash.)

  grad_comparison/grad_comparison_all_tiers.png
      Single figure, one subplot per tier that has GRAD scores. x = the
      language pairs, y = GRAD-v3 score, one line per model.

  pms_comparison/pms_comparison_all_tiers.png
      Same layout as grad_comparison, but for the PMS (Profile Monotonicity
      Score) diagnostic instead of the GRAD-v3 score itself — x = language
      pairs, y = PMS (the "GRAD-v3 (1+2+3)" variant row from *_pms.txt),
      one line per model, one subplot per tier.

Every plot function skips gracefully (with a printed reason) if its
required data isn't there yet — safe to run at any point in the pipeline,
not just once everything is fully complete.

Usage:
  python scripts/plot_final_results.py
  python scripts/plot_final_results.py --tiers LOW MEDIUM
  python scripts/plot_final_results.py --pairs en-hi hi-en fr-en
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp  # reuse load_data / parse_grad_scores / _savefig / scatter-region plot

ROOT         = pp.ROOT
GRAD_RESULTS = pp.GRAD_RESULTS
SUMMARY_TSV  = pp.SUMMARY_TSV
METRICS_DIR  = ROOT / "results" / "metrices_results"

TIERS       = ["LOW", "MEDIUM", "HIGH"]
MODELS      = pp.MODELS
BUCKETS     = pp.BUCKETS
BUCKET_X    = pp.BUCKET_X
BUCKET_LABS = pp.BUCKET_LABS
MODEL_COLORS = pp.MODEL_COLORS
ALL_METRICS  = ["bleu", "chrf", "chrf2", "ter", "meteor", "comet", "bertscore", "bleurt"]

MODEL_LINESTYLE = {"nllb": "-", "mbart": "--", "m2m100": ":"}
MIN_PAIRS_FOR_CORR = 3   # need at least this many lang-pair samples for a meaningful correlation


def spearman_corr(x, y):
    """Spearman rank correlation without scipy (broken in this env) — Pearson on ranks."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float("nan")
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def pair_palette(pairs):
    cmap = plt.get_cmap("tab20")
    n = max(1, len(pairs) - 1)
    return {p: cmap(i / n) for i, p in enumerate(sorted(pairs))}


def load_metrices(tiers_f=None, pairs_f=None):
    """(tier, pair) -> {model: {metric: score, ...}} from compute_aggregate_metrics.py output."""
    out = {}
    if not METRICS_DIR.is_dir():
        return out
    for tier_dir in sorted(METRICS_DIR.iterdir()):
        if not tier_dir.is_dir():
            continue
        tier = tier_dir.name
        if tiers_f and tier not in tiers_f:
            continue
        for fpath in sorted(tier_dir.glob("*_metrics.json")):
            pair = fpath.stem[: -len("_metrics")]
            if pairs_f and pair not in pairs_f:
                continue
            try:
                with open(fpath, encoding="utf-8") as f:
                    out[(tier, pair)] = json.load(f)
            except Exception as e:
                print(f"  [WARN] could not read {fpath}: {e}")
    return out


def find_results_dirs(root, tiers_f=None, pairs_f=None):
    """(tier, pair) -> results_*_zeroshot dir, scanning results/<TIER>/<pair>/ directly."""
    out = {}
    results_root = root / "results"
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        tier_dir = results_root / tier
        if not tier_dir.is_dir():
            continue
        for pair_dir in sorted(tier_dir.iterdir()):
            if not pair_dir.is_dir():
                continue
            pair = pair_dir.name
            if pairs_f and pair not in pairs_f:
                continue
            candidates = sorted(pair_dir.glob("results_*_zeroshot"))
            if candidates:
                out[(tier, pair)] = candidates[0]
    return out


def load_bucket_bleu_from_predictions(root, tiers_f=None, pairs_f=None):
    """
    (tier, pair, model) -> {bucket: BLEU 0-100}, computed fresh from the raw
    predictions/zeroshot/<model>/<model>_B*.tsv files — the ground truth on
    disk right now, not a potentially-stale cached summary.
    """
    import sacrebleu

    out = {}
    for (tier, pair), results_dir in find_results_dirs(root, tiers_f, pairs_f).items():
        zs_dir = results_dir / "predictions" / "zeroshot"
        if not zs_dir.is_dir():
            continue
        for model in MODELS:
            pred_dir = zs_dir / model
            if not pred_dir.is_dir():
                continue
            bscores = {}
            for b in BUCKETS:
                p = pred_dir / f"{model}_{b}.tsv"
                if not p.exists():
                    continue
                try:
                    df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False,
                                     quoting=csv.QUOTE_NONE)
                except Exception:
                    continue
                if df.empty:
                    continue
                hyps = df["hyp"].tolist()
                refs = df["ref"].tolist()
                bscores[b] = sacrebleu.corpus_bleu(hyps, [refs], smooth_method="exp").score
            if bscores:
                out[(tier, pair, model)] = bscores
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT A — zero-shot BLEU line plots: all models × all pairs, one plot per tier
# ══════════════════════════════════════════════════════════════════════════════

def plot_zeroshot_curves(bucket_bleu, out_dir, tiers_f=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    all_pairs = sorted({pair for (_, pair, _) in bucket_bleu})
    if not all_pairs:
        print("  [zeroshot_curves] no prediction TSVs found — skipping")
        return
    palette = pair_palette(all_pairs)

    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        fig, ax = plt.subplots(figsize=(13, 8))
        plotted = False
        for pair in all_pairs:
            for model in MODELS:
                key = (tier, pair, model)
                if key not in bucket_bleu:
                    continue
                bdict = bucket_bleu[key]
                ys = [bdict.get(b, np.nan) for b in BUCKETS]
                if all(np.isnan(v) for v in ys):
                    continue
                ax.plot(BUCKET_X, ys, color=palette[pair], linestyle=MODEL_LINESTYLE[model],
                        linewidth=1.6, marker="o", markersize=3, alpha=0.85)
                plotted = True
        if not plotted:
            plt.close(fig)
            print(f"  [zeroshot_curves] no data for tier {tier} — skipping")
            continue

        ax.set_xticks(BUCKET_X)
        ax.set_xticklabels(BUCKET_LABS, rotation=45, ha="right")
        ax.set_xlabel("Source sentence length bucket")
        ax.set_ylabel("Zero-shot BLEU")
        ax.grid(True, alpha=0.3, linestyle="--")

        pair_handles = [plt.Line2D([0], [0], color=palette[p], lw=2, label=p) for p in all_pairs]
        model_handles = [plt.Line2D([0], [0], color="black", lw=2,
                                    linestyle=MODEL_LINESTYLE[m], label=m) for m in MODELS]
        leg1 = ax.legend(handles=pair_handles, title="Lang pair", fontsize=6,
                         loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.add_artist(leg1)
        ax.legend(handles=model_handles, title="Model", fontsize=8,
                 loc="lower left", bbox_to_anchor=(1.01, 0.0))

        pp._savefig(fig, out_dir / f"{tier}_zeroshot_bleu_lines.png",
                   f"[{tier}] Zero-shot BLEU — {len(MODELS)} models × {len(all_pairs)} language pairs")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT B — profile-region scatter (delegates to plot_pms.py's implementation)
# ══════════════════════════════════════════════════════════════════════════════

def plot_profile_regions(data, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    pp.plot_scatter_profile_regions(data, out_dir)


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT B' — paper-ready profile-region scatter
#  Same underlying data/classification as plot_profile_regions above, but
#  redesigned for print: no dense per-pixel background raster (replaced with
#  a soft shaded region wash + the four exact decision-boundary reference
#  lines — the profile class a point falls in is readable from the region it
#  sits in, not from point colour). No per-point text labels (those got too
#  crowded/overlapping with 12 pairs x 3 models); colour = language pair (12
#  colours, legend), marker shape = model. Faceted by tier as small multiples
#  when more than one tier has data, larger publication-scale fonts, and both
#  a vector PDF (for \includegraphics in LaTeX) and a 300dpi PNG.
# ══════════════════════════════════════════════════════════════════════════════

MODEL_MARKERS = {"nllb": "o", "mbart": "s", "m2m100": "^"}

_CLASS_IDX = {"MONOTONE": 0, "EARLY": 1, "LATE": 2, "IMPROVING": 3, "FLAT": 4}
_IDX_CLASS = {v: k for k, v in _CLASS_IDX.items()}


def _classify_grid(be, bl):
    """Vectorized version of plot_pms.py's _classify — same branching order,
    applied to a 2D meshgrid so the region background can be drawn as a soft
    wash instead of a python double-loop over every pixel."""
    conditions = [
        (be < -0.05) & (bl < -0.02),   # MONOTONE
        (be < -0.05),                   # EARLY
        (bl < -0.02),                   # LATE
        (be > 0.05) | (bl > 0.02),     # IMPROVING
    ]
    return np.select(conditions, [0, 1, 2, 3], default=4)  # 4 = FLAT


def _draw_region_background(ax, xlim, ylim, alpha=0.10, nx=300, ny=300):
    """Soft shaded wash showing which profile-class region each part of the
    (beta_early, beta_late) plane falls into — a lighter-weight, vectorized
    version of the same classification used for the scatter points, so a
    reviewer can read off the region a point sits in without cross-checking
    the reference lines by eye."""
    xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], nx),
                         np.linspace(ylim[0], ylim[1], ny))
    zz = _classify_grid(xx, yy)

    bg_rgba = np.zeros((ny, nx, 4))
    for idx, cls in _IDX_CLASS.items():
        color = pp.PROFILE_COLORS.get(cls, "#AAAAAA")
        r, g, b, _ = matplotlib.colors.to_rgba(color)
        mask = (zz == idx)
        bg_rgba[mask] = (r, g, b, alpha)

    ax.imshow(bg_rgba, extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
             origin="lower", aspect="auto", interpolation="bilinear", zorder=0)


def plot_profile_regions_paper(data, out_dir, tiers_f=None):
    out_dir.mkdir(parents=True, exist_ok=True)

    points = []  # (tier, pair, model, be, bl, profile_class)
    for (tier, pair), model_data in data["grad"].items():
        if tiers_f and tier not in tiers_f:
            continue
        for model, info in model_data.items():
            be = info.get("beta_early", 0.0)
            bl = info.get("beta_late", 0.0)
            pc = info.get("profile") or pp._classify(be, bl)
            points.append((tier, pair, model, be, bl, pc))

    if not points:
        print("  [profile_regions_paper] no beta values found — skipping")
        return

    tiers_present = [t for t in TIERS if any(p[0] == t for p in points)]

    all_be = [p[3] for p in points]
    all_bl = [p[4] for p in points]
    pad_x = 0.08 * (max(all_be) - min(all_be) + 1e-6)
    pad_y = 0.08 * (max(all_bl) - min(all_bl) + 1e-6)
    xlim = (min(all_be) - pad_x, max(all_be) + pad_x)
    ylim = (min(all_bl) - pad_y, max(all_bl) + pad_y)

    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "axes.linewidth": 0.9,
    })

    all_pairs = sorted({p[1] for p in points})
    palette = pair_palette(all_pairs)

    tier_dir = out_dir / "profile_regions_paper"
    tier_dir.mkdir(parents=True, exist_ok=True)

    for tier in tiers_present:
        fig, ax = plt.subplots(figsize=(6.4, 5.4))

        pairs_plotted = set()
        models_plotted = set()

        # Soft shaded region background so a reviewer can read off which
        # profile-class zone a point sits in at a glance.
        _draw_region_background(ax, xlim, ylim)

        # Decision-boundary reference lines (exact thresholds from _classify), no fill.
        ax.axvline(-0.05, color="#999999", lw=1.0, ls="--", zorder=1)
        ax.axvline(0.05,  color="#999999", lw=1.0, ls="--", zorder=1)
        ax.axhline(-0.02, color="#999999", lw=1.0, ls="--", zorder=1)
        ax.axhline(0.02,  color="#999999", lw=1.0, ls="--", zorder=1)
        ax.axvline(0, color="black", lw=0.7, alpha=0.5, zorder=1)
        ax.axhline(0, color="black", lw=0.7, alpha=0.5, zorder=1)

        # Region name labels, placed once each inside their zone.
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

        tier_points = [p for p in points if p[0] == tier]
        for _, pair, model, be, bl, pc in tier_points:
            color = palette[pair]
            marker = MODEL_MARKERS.get(model, "o")
            ax.scatter(be, bl, s=95, color=color, marker=marker,
                      edgecolors="white", linewidths=0.8, alpha=0.92, zorder=5)
            pairs_plotted.add(pair)
            models_plotted.add(model)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(tier, fontweight="bold")
        ax.set_xlabel(r"$\beta_{early}$  (slope on B1–B6)")
        ax.set_ylabel(r"$\beta_{late}$  (slope on B5–B10)")
        ax.grid(True, alpha=0.25, linestyle=":")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        pair_handles = [
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=palette[p],
                      markeredgecolor="white", markersize=9, label=p)
            for p in all_pairs if p in pairs_plotted
        ]
        model_handles = [
            plt.Line2D([0], [0], marker=MODEL_MARKERS[m], color="w", markerfacecolor="#555555",
                      markeredgecolor="white", markersize=10, label=m)
            for m in MODELS if m in models_plotted
        ]

        leg1 = fig.legend(handles=pair_handles, title="Lang pair", loc="upper left",
                          bbox_to_anchor=(1.005, 0.97), fontsize=8, frameon=False)
        fig.add_artist(leg1)
        fig.legend(handles=model_handles, title="Model", loc="upper left",
                  bbox_to_anchor=(1.005, 0.45), frameon=False)

        fig.suptitle(f"Zero-Shot Degradation Profile Classification — {tier}",
                    fontweight="bold", y=1.02)
        fig.tight_layout()

        for ext in ("pdf", "png"):
            fpath = tier_dir / f"{tier}.{ext}"
            fig.savefig(fpath, dpi=300, bbox_inches="tight")
            print(f"    Saved: profile_regions_paper/{fpath.name}")
        plt.close(fig)

    plt.rcParams.update(plt.rcParamsDefault)
    matplotlib.use("Agg")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT C — GRAD vs reference-metric correlation, one line plot per tier
# ══════════════════════════════════════════════════════════════════════════════

def plot_pms_correlation(grad_data, metrices, out_dir, tiers_f=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    if not metrices:
        print("  [pms_correlation] no metrices_results found "
             "(run compute_aggregate_metrics.py first) — skipping")
        return

    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue

        per_model_metric_pts = {m: {met: [] for met in ALL_METRICS} for m in MODELS}
        pairs_used = set()
        for (t, pair), model_grad in grad_data["grad"].items():
            if t != tier:
                continue
            mkey = (tier, pair)
            if mkey not in metrices:
                continue
            for model in MODELS:
                if model not in model_grad or model not in metrices[mkey]:
                    continue
                grad_score = model_grad[model]["grad"]
                model_metrics = metrices[mkey][model]
                overall = model_metrics.get("overall", model_metrics)
                for met in ALL_METRICS:
                    val = overall.get(met)
                    if val is None:
                        continue
                    per_model_metric_pts[model][met].append((grad_score, val))
                    pairs_used.add(pair)

        if not pairs_used:
            print(f"  [pms_correlation] no overlapping GRAD + metrics data for {tier} — skipping")
            continue

        fig, ax = plt.subplots(figsize=(10, 6))
        any_line = False
        for model in MODELS:
            xs, ys = [], []
            for i, met in enumerate(ALL_METRICS):
                pts = per_model_metric_pts[model][met]
                if len(pts) < MIN_PAIRS_FOR_CORR:
                    continue
                g_vals, m_vals = zip(*pts)
                rho = spearman_corr(g_vals, m_vals)
                if np.isnan(rho):
                    continue
                xs.append(i)
                ys.append(rho)
            if not xs:
                continue
            ax.plot(xs, ys, marker="o", color=MODEL_COLORS.get(model), label=model, linewidth=2)
            any_line = True

        if not any_line:
            plt.close(fig)
            print(f"  [pms_correlation] fewer than {MIN_PAIRS_FOR_CORR} pairs per metric "
                 f"for {tier} — skipping")
            continue

        ax.set_xticks(range(len(ALL_METRICS)))
        ax.set_xticklabels([m.upper() for m in ALL_METRICS], rotation=30, ha="right")
        ax.set_ylabel("Spearman ρ (GRAD-v3 vs metric, across lang pairs)")
        ax.axhline(0, color="black", lw=0.8, alpha=0.5)
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(title="Model", fontsize=8)

        pp._savefig(fig, out_dir / f"{tier}_grad_vs_metrics_correlation.png",
                   f"[{tier}] GRAD-v3 vs Reference Metrics — correlation across {len(pairs_used)} lang pairs")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT D — GRAD comparison across all lang pairs, one figure, subplot per tier
# ══════════════════════════════════════════════════════════════════════════════

def plot_grad_comparison(grad_data, out_dir, tiers_f=None, pairs_f=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    avail_tiers = [t for t in TIERS if (not tiers_f or t in tiers_f)
                  and any(tt == t for tt, _ in grad_data["grad"])]
    if not avail_tiers:
        print("  [grad_comparison] no GRAD score data found — skipping")
        return

    all_pairs = sorted({p for (t, p) in grad_data["grad"]
                        if t in avail_tiers and (not pairs_f or p in pairs_f)})
    if not all_pairs:
        print("  [grad_comparison] no pairs matched the filter — skipping")
        return

    tier_dir = out_dir
    tier_dir.mkdir(parents=True, exist_ok=True)

    for tier in avail_tiers:
        fig, ax = plt.subplots(figsize=(7, 6))
        for model in MODELS:
            ys = []
            for pair in all_pairs:
                info = grad_data["grad"].get((tier, pair), {}).get(model)
                ys.append(info["grad"] if info else np.nan)
            ax.plot(range(len(all_pairs)), ys, marker="o", color=MODEL_COLORS.get(model),
                    label=model, linewidth=2)
        ax.set_xticks(range(len(all_pairs)))
        ax.set_xticklabels(all_pairs, rotation=60, ha="right", fontsize=8)
        ax.set_title(tier, fontsize=10, fontweight="bold")
        ax.set_ylabel("GRAD-v3 score")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=7)

        pp._savefig(fig, tier_dir / f"{tier}.png",
                   f"GRAD-v3 Comparison [{tier}] — {len(all_pairs)} language pairs × {len(MODELS)} models")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT E — PMS (Profile Monotonicity Score) comparison across lang pairs,
#  one figure, subplot per tier. Same layout as the GRAD comparison plot
#  above, but for the PMS diagnostic instead of the GRAD-v3 score itself —
#  read from *_pms.txt's "GRAD-v3 (1+2+3)" row (the variant that matches
#  what's actually reported as GRAD-v3 elsewhere).
# ══════════════════════════════════════════════════════════════════════════════

PMS_VARIANT = "GRAD-v3 (1+2+3)"


def plot_pms_comparison(data, out_dir, tiers_f=None, pairs_f=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    avail_tiers = [t for t in TIERS if (not tiers_f or t in tiers_f)
                  and any(tt == t for tt, _ in data["pms"])]
    if not avail_tiers:
        print("  [pms_comparison] no PMS score data found "
             "(run scripts/run_all_grad.py's compute_pms.py step first) — skipping")
        return

    all_pairs = sorted({p for (t, p) in data["pms"]
                        if t in avail_tiers and (not pairs_f or p in pairs_f)})
    if not all_pairs:
        print("  [pms_comparison] no pairs matched the filter — skipping")
        return

    tier_dir = out_dir
    tier_dir.mkdir(parents=True, exist_ok=True)

    any_line_overall = False
    for tier in avail_tiers:
        fig, ax = plt.subplots(figsize=(7, 6))
        any_line = False
        for model in MODELS:
            ys = []
            for pair in all_pairs:
                variant_scores = data["pms"].get((tier, pair), {}).get(PMS_VARIANT, {})
                ys.append(variant_scores.get(model, np.nan))
            if all(np.isnan(y) for y in ys):
                continue
            ax.plot(range(len(all_pairs)), ys, marker="o", color=MODEL_COLORS.get(model),
                    label=model, linewidth=2)
            any_line = True
        ax.set_xticks(range(len(all_pairs)))
        ax.set_xticklabels(all_pairs, rotation=60, ha="right", fontsize=8)
        ax.set_title(tier, fontsize=10, fontweight="bold")
        ax.set_ylabel("PMS  (Profile Monotonicity Score)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=7)

        if not any_line:
            plt.close(fig)
            continue
        any_line_overall = True

        pp._savefig(fig, tier_dir / f"{tier}.png",
                   f"PMS ({PMS_VARIANT}) Comparison [{tier}] — {len(all_pairs)} language pairs × {len(MODELS)} models")

    if not any_line_overall:
        print("  [pms_comparison] no usable PMS values found — skipping")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser(description="Final line/scatter plots for GRAD_rebuttal results")
    pa.add_argument("--root",    default=str(ROOT))
    pa.add_argument("--tiers",   nargs="*", default=None)
    pa.add_argument("--pairs",   nargs="*", default=None)
    pa.add_argument("--out-dir", default=None, help="Default: <root>/results/plots")
    args = pa.parse_args()

    root = Path(args.root)
    out_root = Path(args.out_dir) if args.out_dir else root / "results" / "plots"
    tiers_f = set(args.tiers) if args.tiers else None
    pairs_f = set(args.pairs) if args.pairs else None

    print("Loading GRAD scores (results/GRAD_RESULTS) ...")
    data = pp.load_data(GRAD_RESULTS, SUMMARY_TSV, tiers_f, pairs_f)
    print("Loading aggregate-metrics data (compute_aggregate_metrics.py output) ...")
    metrices = load_metrices(tiers_f, pairs_f)
    print("Computing zero-shot BLEU per bucket directly from prediction TSVs ...")
    bucket_bleu = load_bucket_bleu_from_predictions(root, tiers_f, pairs_f)

    print("\n[1/5] Zero-shot BLEU line plots (per tier, all models × pairs)")
    plot_zeroshot_curves(bucket_bleu, out_root / "zeroshot_curves", tiers_f)

    print("\n[2/5] Profile-region scatter plot (diagnostic + paper-ready versions)")
    plot_profile_regions(data, out_root / "profile_regions")
    plot_profile_regions_paper(data, out_root / "profile_regions", tiers_f)

    print("\n[3/5] GRAD vs reference-metric correlation line plots")
    plot_pms_correlation(data, metrices, out_root / "pms_correlation", tiers_f)

    print("\n[4/5] GRAD comparison across lang pairs")
    plot_grad_comparison(data, out_root / "grad_comparison", tiers_f, pairs_f)

    print("\n[5/5] PMS comparison across lang pairs")
    plot_pms_comparison(data, out_root / "pms_comparison", tiers_f, pairs_f)

    print(f"\nAll plots written under: {out_root}")


if __name__ == "__main__":
    main()
