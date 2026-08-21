#!/usr/bin/env python3
"""
plot_pms.py — PMS & Metric Comparison Plots
============================================
Reads from results/GRAD_RESULTS/*.txt and results/SUMMARY/all_pairs_zeroshot_long.tsv.
All plots are line plots.

Outputs → results/GRAD_RESULTS/plots/
  metric_profiles_{model}.png   — BLEU / chrF / TER / GRAD G per bucket
  pms_metrics_{model}.png       — PMS of each metric across lang pairs
  ablation_g_profiles_{model}.png — G-score profiles: GRAD-v1 vs GRAD-v3
  pms_ablation_{model}.png      — PMS across all GRAD variants
  profile_region_all.png        — all profiles shaded by profile class

Usage:
  python scripts/plot_pms.py [--root <GRAD_rebuttal>] [--tiers LOW] [--pairs cs-en]
"""

import argparse
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Defaults ──────────────────────────────────────────────────────────────────

ROOT         = Path("/media/kpdubey/8.0 TB Volume/Shubham/LCS/GRAD_rebuttal")
GRAD_RESULTS = ROOT / "results" / "GRAD_RESULTS"
SUMMARY_TSV  = ROOT / "results" / "SUMMARY" / "all_pairs_zeroshot_long.tsv"

BUCKETS      = [f"B{i}" for i in range(1, 11)]
BUCKET_X     = list(range(1, 11))
BUCKET_LABS  = ["1-10","11-20","21-30","31-40","41-50",
                "51-60","61-70","71-80","81-90","91+"]
K            = 10
MODELS       = ["nllb", "mbart", "m2m100"]

VARIANT_NAMES = [
    "GRAD-v1", "Fix-1: Adapt.SSC", "Fix-2: Rel.Slope", "Fix-3: CbrtScale",
    "Fix-1+2", "GRAD-v3 (1+2+3)", "Fix-4: LP-Scale", "GRAD-univ (1-5)",
]
VARIANT_SHORT = ["v1", "F1:SSC", "F2:Slp", "F3:Cbt",
                 "F1+2", "v3", "F4:LP", "Univ"]

PROFILE_COLORS = {
    "LATE":      "#E74C3C",
    "EARLY":     "#3498DB",
    "MONOTONE":  "#8E44AD",
    "IMPROVING": "#27AE60",
    "FLAT":      "#E67E22",
}
METRIC_STYLE = {
    "bleu":   dict(color="#2980B9", ls="-",  lw=1.8, label="BLEU",    marker="o"),
    "chrfpp": dict(color="#D35400", ls="-",  lw=1.8, label="chrF++",  marker="s"),
    "ter":    dict(color="#C0392B", ls="--", lw=1.6, label="TER (↓)", marker="^"),
    "grad":   dict(color="#8E44AD", ls="-",  lw=2.2, label="GRAD G",  marker="D"),
}
MODEL_COLORS = {"nllb": "#1ABC9C", "mbart": "#E67E22", "m2m100": "#9B59B6"}
VAR_COLORS   = ["#2C3E50","#E74C3C","#E67E22","#F1C40F",
                "#2ECC71","#9B59B6","#1ABC9C","#3498DB"]


# ══════════════════════════════════════════════════════════════════════════════
#  PMS
# ══════════════════════════════════════════════════════════════════════════════

def pms(scores, is_ter=False):
    scores = list(scores)
    if is_ter:
        scores = [-x for x in scores]
    lo, hi = min(scores), max(scores)
    if abs(hi - lo) < 1e-12:
        return 1.0
    sn = [(s - lo) / (hi - lo) for s in scores]
    x  = np.array([i + 1 for i in range(len(sn))], float)
    y  = np.array(sn, float)
    slope, intercept = np.polyfit(x, y, 1)
    yh = slope * x + intercept
    ss_res = float(np.sum((y - yh) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(max(0.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 1.0


# ══════════════════════════════════════════════════════════════════════════════
#  PARSERS  (matched to exact output formats of the GRAD scripts)
# ══════════════════════════════════════════════════════════════════════════════

def _rows_after(text, header_marker, n_floats=10):
    """Return {name: [float × n_floats]} for data rows after header_marker."""
    lines = text.split('\n')
    start = next((i for i, l in enumerate(lines) if header_marker in l), None)
    if start is None:
        return {}
    result = {}
    past_dashes = False
    for line in lines[start + 1:]:
        s = line.strip()
        if not s:
            continue
        if '══' in s and result:
            break
        if s.startswith('TABLE') and result:
            break
        if '──' in s or '---' in s:
            past_dashes = True
            continue
        if not past_dashes:
            continue
        parts = s.split()
        if not parts:
            continue
        name   = parts[0]
        floats = []
        for p in parts[1:]:
            try:
                floats.append(float(p.rstrip('←◄%')))
            except ValueError:
                break
        if len(floats) >= n_floats:
            result[name] = floats[:n_floats]
    return result


def parse_grad_scores(text):
    """
    Parse TABLE 1 of *_grad_scores.txt.
    Returns {model: {n, grad, pm, pcs, floor, beta_early, beta_late, g: [10 floats], profile}}
    pm/pcs/floor are the three intermediate factors multiplied (after cube-root)
    into the final GRAD-v3 score: GRAD-v3 = (PM x PCS x Floor)^(1/3).
    """
    result = {}
    for line in text.split('\n'):
        parts = line.strip().split()
        # Line format: Rk  System  N  GRAD  PM  PCS  Floor  β_e  β_l  B1..B10  Profile
        if len(parts) < 20:
            continue
        try:
            int(parts[0])       # starts with rank number
        except ValueError:
            continue
        name = parts[1]
        try:
            result[name] = {
                'n':            int(parts[2]),
                'grad':         float(parts[3]),
                'pm':           float(parts[4]),
                'pcs':          float(parts[5]),
                'floor':        float(parts[6]),
                'beta_early':   float(parts[7]),
                'beta_late':    float(parts[8]),
                'g':            [float(parts[9 + k]) for k in range(10)],
                'profile':      parts[-1],
            }
        except (ValueError, IndexError):
            continue
    return result


def parse_ablation_variant_scores(text):
    """
    Parse TABLE 1 of *_ablation.txt — GRAD score per variant per system.
    Returns {system: {variant_name: score}}. Variant names match VARIANT_NAMES.
    """
    result = {}
    lines = text.split('\n')
    start = next((i for i, l in enumerate(lines) if 'TABLE 1' in l and 'GRAD SCORES PER VARIANT' in l), None)
    if start is None:
        return result

    header_line = None
    for l in lines[start + 1:]:
        if l.strip().startswith('System') and any(v in l for v in VARIANT_NAMES):
            header_line = l
            break
    if header_line is None:
        return result

    past_dashes = False
    seen_header = False
    for l in lines[start + 1:]:
        s = l.strip()
        if not s:
            continue
        if s.startswith('TABLE') and result:
            break  # next table started — stop before its rows get misparsed as data
        if '══' in s and result:
            break
        if l is header_line:
            seen_header = True
            continue
        if '──' in s or '---' in s:
            if seen_header:
                past_dashes = True
            continue
        if not past_dashes:
            continue
        parts = s.split()
        if not parts:
            continue
        name = parts[0]
        floats = []
        for p in parts[1:]:
            try:
                floats.append(float(p))
            except ValueError:
                break
        if len(floats) >= len(VARIANT_NAMES):
            result[name] = dict(zip(VARIANT_NAMES, floats[:len(VARIANT_NAMES)]))
    return result


def parse_stats_bleu(text):
    return _rows_after(text, "TABLE 2 — BLEU PER BUCKET", 10)

def parse_stats_chrf(text):
    return _rows_after(text, "TABLE 3 — chrF PER BUCKET", 10)

def parse_stats_g(text):
    return _rows_after(text, "TABLE 4 — G(c,k) PER BUCKET", 10)


def parse_ablation_table5(text):
    """
    Parse TABLE 5 of *_ablation.txt (G per bucket for GRAD-v1 and GRAD-v3).
    Returns {variant_name: {model: [10 G-scores]}}
    """
    result = {}
    lines  = text.split('\n')
    # Find TABLE 5
    start = next((i for i, l in enumerate(lines)
                  if "TABLE 5 — G(c,k) PER BUCKET" in l), None)
    if start is None:
        return result

    current_variant = None
    past_dashes     = False

    for line in lines[start + 1:]:
        s = line.strip()
        if not s:
            continue
        if '══' in s and result:
            break
        if s.startswith('TABLE 6'):
            break
        if s.startswith('Variant:'):
            current_variant = s.split('Variant:')[1].strip()
            result[current_variant] = {}
            past_dashes = False
            continue
        if current_variant is None:
            continue
        if '──' in s or '---' in s:
            past_dashes = True
            continue
        if not past_dashes:
            continue
        parts = s.split()
        if not parts:
            continue
        name   = parts[0]
        floats = []
        for p in parts[1:]:
            try:
                floats.append(float(p))
            except ValueError:
                break
        if len(floats) >= 10:
            result[current_variant][name] = floats[:10]
    return result


def parse_pms_table5(text):
    """
    Parse TABLE 5 of *_pms.txt.
    Returns {variant: {model: pms_value}}
    """
    lines = text.split('\n')
    start = next((i for i, l in enumerate(lines)
                  if "TABLE 5 — FULL PMS MATRIX" in l), None)
    if start is None:
        return {}

    header_models = []
    past_dashes   = False
    result        = {}

    for line in lines[start + 1:]:
        s = line.strip()
        if not s:
            continue
        if '══' in s and result:
            break
        # Header line: "Variant   model1  model2  ...  Mean"
        if 'Variant' in line and any(m in line for m in MODELS):
            parts = line.strip().split()
            header_models = [p for p in parts[1:]
                             if p in MODELS or p.lower() in [m.lower() for m in MODELS]]
            past_dashes = False
            continue
        if '──' in s or '---' in s:
            past_dashes = True
            continue
        if not past_dashes or not header_models:
            continue
        # Variant name is left-aligned in 26 chars: line[2:28]
        if len(line) < 28:
            continue
        variant = line[2:28].strip().rstrip('←◄').strip()
        rest    = line[28:].split()
        floats  = []
        for p in rest:
            try:
                floats.append(float(p.rstrip('←◄')))
            except ValueError:
                break
        if variant and len(floats) >= len(header_models):
            result[variant] = {m: floats[i] for i, m in enumerate(header_models)}
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_data(grad_results_dir, summary_tsv, tiers_f=None, pairs_f=None):
    gdir = Path(grad_results_dir)

    # ── BLEU / chrF / TER from sacrebleu (SUMMARY TSV) ───────────────────────
    # Values are 0-100 scale; we normalise to 0-1 for plotting
    tsv_buckets = {}   # (tier,pair,model,metric) → {bucket: score}
    if Path(summary_tsv).exists():
        df = pd.read_csv(summary_tsv, sep='\t')
        for _, row in df.iterrows():
            tier   = str(row.get('tier','')).upper()
            pair   = str(row.get('pair',''))
            model  = str(row.get('model',''))
            metric = str(row.get('metric','')).lower()
            bucket = str(row.get('eval_bucket',''))
            score  = float(row.get('score', 0.0))
            if tiers_f and tier not in tiers_f: continue
            if pairs_f and pair not in pairs_f: continue
            if metric not in ('bleu','chrfpp','ter'):  continue
            tsv_buckets.setdefault((tier,pair,model,metric), {})[bucket] = score / 100.0
    else:
        print(f"  [WARN] SUMMARY TSV not found: {summary_tsv}")

    # ── Text files from GRAD_RESULTS ──────────────────────────────────────────
    # Layout: <gdir>/<type>/<TIER>/<pair>.txt, one type folder per script
    # (grad_scores/ ablation/ stats/ pms/), tier subfolder inside each.
    grad_scores  = {}   # (tier,pair) → {model: {grad,g,profile,...}}
    ablation     = {}   # (tier,pair) → {variant: {model: [g×10]}}
    pms_scores   = {}   # (tier,pair) → {variant: {model: pms}}
    stats_g      = {}   # (tier,pair) → {model: [g×10]}

    type_to_parser = {
        "grad_scores": (grad_scores, parse_grad_scores),
        "stats":       (stats_g,     parse_stats_g),
        "ablation":    (ablation,    parse_ablation_table5),
        "pms":         (pms_scores,  parse_pms_table5),
    }

    for type_name, (store, parser) in type_to_parser.items():
        type_dir = gdir / type_name
        if not type_dir.is_dir():
            continue
        for tier_dir in sorted(type_dir.iterdir()):
            if not tier_dir.is_dir():
                continue
            tier = tier_dir.name.upper()
            if tiers_f and tier not in tiers_f:
                continue
            for fpath in sorted(tier_dir.glob("*.txt")):
                pair = fpath.stem
                if pairs_f and pair not in pairs_f:
                    continue
                text = fpath.read_text(encoding='utf-8', errors='replace')
                store[(tier, pair)] = parser(text)

    return dict(tsv=tsv_buckets, grad=grad_scores,
                ablation=ablation, pms=pms_scores, stats_g=stats_g)


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _savefig(fig, path, title=None):
    if title:
        fig.suptitle(title, fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {path.name}")


def _ax_style(ax, title="", ylabel="Score", ylim=None):
    ax.set_title(title, fontsize=9, fontweight='bold')
    ax.set_xticks(BUCKET_X)
    ax.set_xticklabels(BUCKET_LABS, rotation=45, ha='right', fontsize=7)
    ax.set_xlabel("Bucket", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--')
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=6, loc='best', ncol=1)


def _subplots(keys, ncols=4):
    n      = len(keys)
    ncols  = min(ncols, n)
    nrows  = (n + ncols - 1) // ncols
    return ncols, nrows


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 1 — METRIC PROFILES PER MODEL
# ══════════════════════════════════════════════════════════════════════════════

def plot_metric_profiles(data, plots_dir):
    """
    Per model, per (tier, pair): BLEU / chrF / TER / GRAD G-score across B1-B10.
    One PNG per (model, tier, pair), saved under metric_profiles/<model>/.
    """
    keys = sorted(set(list(data['grad'].keys()) +
                      [(t,p) for t,p,_,_ in data['tsv']]))
    if not keys:
        print("  No data for metric profiles — skipping.")
        return

    for model in MODELS:
        model_dir = plots_dir / "metric_profiles" / model
        model_dir.mkdir(parents=True, exist_ok=True)

        for tier, pair in keys:
            fig, ax = plt.subplots(figsize=(6, 4.5))

            # BLEU / chrF / TER from SUMMARY TSV (0-1 after /100)
            for metric in ('bleu', 'chrfpp', 'ter'):
                tkey = (tier, pair, model, metric)
                if tkey not in data['tsv']:
                    continue
                bdict  = data['tsv'][tkey]
                scores = [bdict.get(b, np.nan) for b in BUCKETS]
                if any(np.isnan(scores)):
                    continue
                st = METRIC_STYLE[metric]
                ax.plot(BUCKET_X, scores, color=st['color'],
                        ls=st['ls'], lw=st['lw'], marker=st['marker'],
                        markersize=3, label=st['label'])

            # GRAD G-score from grad_scores.txt
            if (tier, pair) in data['grad'] and model in data['grad'][(tier, pair)]:
                gs = data['grad'][(tier, pair)][model].get('g', [])
                if len(gs) == 10:
                    st = METRIC_STYLE['grad']
                    ax.plot(BUCKET_X, gs, color=st['color'],
                            ls=st['ls'], lw=st['lw'], marker=st['marker'],
                            markersize=4, label=st['label'])

            _ax_style(ax, f"{pair} [{tier}]", "Score (0–1)")

            _savefig(fig, model_dir / f"{tier}_{pair}.png",
                     f"Metric Bucket Profile — {model.upper()} — {pair} [{tier}]")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 2 — PMS BY METRIC PER MODEL
# ══════════════════════════════════════════════════════════════════════════════

def plot_pms_metrics(data, plots_dir):
    """
    Per model: PMS of BLEU / chrF / TER / GRAD G-score across lang pairs.
    X = lang pairs, one line per metric.
    """
    keys = sorted(set(list(data['grad'].keys()) +
                      [(t,p) for t,p,_,_ in data['tsv']]))
    if not keys:
        return

    x_pos    = list(range(len(keys)))
    x_labels = [f"{p}\n[{t}]" for t, p in keys]

    for model in MODELS:
        fig, ax = plt.subplots(figsize=(max(8, len(keys) * 1.5), 5))

        # Metrics from SUMMARY TSV
        for metric, is_ter in [('bleu',False),('chrfpp',False),('ter',True)]:
            st = METRIC_STYLE[metric]
            xs, ys = [], []
            for i, (tier, pair) in enumerate(keys):
                tkey = (tier, pair, model, metric)
                if tkey not in data['tsv']:
                    continue
                bdict  = data['tsv'][tkey]
                scores = [bdict.get(b, np.nan) for b in BUCKETS]
                if any(np.isnan(scores)):
                    continue
                xs.append(i)
                ys.append(pms(scores, is_ter=is_ter))
            if xs:
                ax.plot(xs, ys, color=st['color'], ls=st['ls'],
                        lw=st['lw'], marker=st['marker'], markersize=6,
                        label=f"PMS({st['label']})")

        # GRAD G
        st = METRIC_STYLE['grad']
        xs, ys = [], []
        for i, (tier, pair) in enumerate(keys):
            if (tier, pair) not in data['grad']:
                continue
            if model not in data['grad'][(tier, pair)]:
                continue
            gs = data['grad'][(tier, pair)][model].get('g', [])
            if len(gs) == 10:
                xs.append(i); ys.append(pms(gs))
        if xs:
            ax.plot(xs, ys, color=st['color'], ls=st['ls'],
                    lw=st['lw'], marker=st['marker'], markersize=6,
                    label=f"PMS({st['label']})")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=8)
        ax.set_ylabel("PMS", fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("Lang pair / Tier", fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=9)

        _savefig(fig, plots_dir / f"pms_metrics_{model}.png",
                 f"PMS by Metric — {model.upper()}")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 3 — ABLATION G-PROFILES PER MODEL  (GRAD-v1 vs GRAD-v3)
# ══════════════════════════════════════════════════════════════════════════════

def plot_ablation_g_profiles(data, plots_dir):
    """
    Per model, per (tier, pair): GRAD-v1 and GRAD-v3 G-score profiles.
    One PNG per (model, tier, pair), saved under ablation_g_profiles/<model>/.
    """
    keys = sorted(data['ablation'].keys())
    if not keys:
        print("  No ablation data — skipping ablation profile plot.")
        return

    VAR_STYLE = {
        "GRAD-v1":         dict(color="#E74C3C", lw=1.6, ls="--", label="GRAD-v1"),
        "GRAD-v3 (1+2+3)": dict(color="#9B59B6", lw=2.4, ls="-",  label="GRAD-v3"),
    }

    for model in MODELS:
        model_dir = plots_dir / "ablation_g_profiles" / model
        model_dir.mkdir(parents=True, exist_ok=True)

        for tier, pair in keys:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            abl = data['ablation'][(tier, pair)]

            for vn, vstyle in VAR_STYLE.items():
                if vn not in abl or model not in abl[vn]:
                    continue
                gs = abl[vn][model]
                if len(gs) != 10:
                    continue
                ax.plot(BUCKET_X, gs, color=vstyle['color'],
                        lw=vstyle['lw'], ls=vstyle['ls'],
                        marker='o', markersize=3, label=vstyle['label'])

            _ax_style(ax, f"{pair} [{tier}]", "G-score")

            _savefig(fig, model_dir / f"{tier}_{pair}.png",
                     f"GRAD-v1 vs GRAD-v3 G-Profile — {model.upper()} — {pair} [{tier}]")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 4 — PMS ACROSS ABLATION VARIANTS  (per model)
# ══════════════════════════════════════════════════════════════════════════════

def plot_pms_ablation(data, plots_dir):
    """
    Per model: PMS across all 8 GRAD variants.
    X = variants, one line per lang pair.
    """
    keys = sorted(set(list(data['pms'].keys()) + list(data['ablation'].keys())))
    if not keys:
        return

    x_pos = list(range(len(VARIANT_NAMES)))
    cmap  = plt.cm.tab10(np.linspace(0, 1, len(keys)))

    for model in MODELS:
        fig, ax = plt.subplots(figsize=(13, 5))

        for (tier, pair), color in zip(keys, cmap):
            xs, ys = [], []
            for vi, vn in enumerate(VARIANT_NAMES):
                # Try pms.txt first
                p_val = None
                if (tier, pair) in data['pms']:
                    p_val = data['pms'][(tier, pair)].get(vn, {}).get(model)
                # Fall back to computing from ablation TABLE 5 (only v1 and v3)
                if p_val is None and (tier, pair) in data['ablation']:
                    gs = data['ablation'][(tier, pair)].get(vn, {}).get(model, [])
                    if len(gs) == 10:
                        p_val = pms(gs)
                if p_val is not None:
                    xs.append(vi); ys.append(p_val)

            if xs:
                ax.plot(xs, ys, color=color, lw=1.8, marker='o', markersize=5,
                        label=f"{pair}/{tier}")

        # Mark GRAD-v3 position
        v3_idx = VARIANT_NAMES.index("GRAD-v3 (1+2+3)")
        ax.axvline(x=v3_idx, color='gray', ls=':', lw=1.5, alpha=0.7)
        ax.text(v3_idx + 0.1, 0.03, 'GRAD-v3', fontsize=8, color='gray')

        ax.set_xticks(x_pos)
        ax.set_xticklabels(VARIANT_SHORT, fontsize=9)
        ax.set_ylabel("PMS (G-score profile)", fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("GRAD Variant", fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=7, loc='best', ncol=2)

        _savefig(fig, plots_dir / f"pms_ablation_{model}.png",
                 f"PMS Across GRAD Variants — {model.upper()}")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 5 — PROFILE REGION PLOT  (all models × pairs, coloured by class)
# ══════════════════════════════════════════════════════════════════════════════

def plot_profile_regions(data, plots_dir):
    """
    All models × pairs' G-profiles grouped by profile class.
    Shaded region = mean ± std per class.  Individual thin lines per entry.
    Bold line = class mean.
    """
    class_profiles = defaultdict(list)   # class → list of normalised [10]
    class_entries  = defaultdict(list)   # class → label strings

    for (tier, pair), model_data in data['grad'].items():
        for model, info in model_data.items():
            gs      = info.get('g', [])
            profile = info.get('profile', 'N/A')
            if len(gs) != 10:
                continue
            lo, hi = min(gs), max(gs)
            if abs(hi - lo) < 1e-9:
                continue
            norm = [(g - lo) / (hi - lo) for g in gs]
            class_profiles[profile].append(norm)
            class_entries[profile].append(f"{model}/{pair}/{tier}")

    if not class_profiles:
        print("  No profile data — skipping region plot.")
        return

    fig, ax = plt.subplots(figsize=(13, 6))

    for profile_class, profiles in sorted(class_profiles.items()):
        if profile_class not in PROFILE_COLORS:
            continue
        color = PROFILE_COLORS[profile_class]
        arr   = np.array(profiles)         # (N, 10)
        mean  = arr.mean(axis=0)
        std   = arr.std(axis=0)
        n     = len(profiles)

        # Shaded ± std region
        ax.fill_between(BUCKET_X, mean - std, mean + std,
                         alpha=0.12, color=color)

        # Individual thin lines
        for prof in profiles:
            ax.plot(BUCKET_X, prof, color=color, lw=0.6, alpha=0.35)

        # Bold mean line
        ax.plot(BUCKET_X, mean, color=color, lw=2.6,
                label=f"{profile_class}  (n={n})", marker='o', markersize=4)

    ax.set_xticks(BUCKET_X)
    ax.set_xticklabels(BUCKET_LABS, fontsize=9)
    ax.set_xlabel("Sentence Length Bucket", fontsize=11)
    ax.set_ylabel("Normalised G-score", fontsize=11)
    ax.set_ylim(-0.15, 1.15)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=10, loc='best')

    _savefig(fig, plots_dir / f"profile_region_all.png",
             "G-Score Profiles by Class — All Models × Pairs × Tiers")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 6 — BEST MODEL: 4-SUBPLOT COMPARISON (BLEU / chrF / TER / GRAD)
# ══════════════════════════════════════════════════════════════════════════════

def _best_model(data):
    """Return model name with highest mean GRAD across all (tier, pair)."""
    totals = {m: [] for m in MODELS}
    for model_data in data['grad'].values():
        for model, info in model_data.items():
            totals[model].append(info.get('grad', 0.0))
    means = {m: (np.mean(v) if v else 0.0) for m, v in totals.items()}
    return max(means, key=means.get), means


def plot_best_model_4metrics(data, plots_dir):
    """
    Identify the best model (highest avg GRAD).
    4-subplot figure: BLEU / chrF / TER / GRAD.
    Each subplot: one line per lang pair (all 8), x = B1-B10.
    """
    best, means = _best_model(data)
    print(f"    Best model: {best}  "
          f"(avg GRAD={means[best]:.4f}  vs  "
          f"{', '.join(f'{m}={means[m]:.4f}' for m in MODELS if m != best)})")

    keys      = sorted(data['grad'].keys())
    pair_cmap = plt.cm.tab10(np.linspace(0, 1, max(len(keys), 1)))

    out_dir = plots_dir / "best_model_4metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    panels = {
        "bleu":  ("BLEU",    "BLEU (0–1)"),
        "chrfpp": ("chrF++",  "chrF++ (0–1)"),
        "ter":   ("TER (↓)", "TER (0–1, lower=better)"),
        "grad":  ("GRAD G",  "G-score (0–1)"),
    }
    figs = {metric: plt.subplots(figsize=(7, 5))[1] for metric in panels}

    for (tier, pair), color in zip(keys, pair_cmap):
        label = f"{pair} [{tier}]"

        # BLEU / chrF / TER from SUMMARY TSV (0-1 after /100)
        for metric in ('bleu', 'chrfpp', 'ter'):
            tkey = (tier, pair, best, metric)
            if tkey not in data['tsv']:
                continue
            bdict  = data['tsv'][tkey]
            scores = [bdict.get(b, np.nan) for b in BUCKETS]
            if any(np.isnan(scores)):
                continue
            figs[metric].plot(BUCKET_X, scores, color=color, lw=1.8,
                              marker='o', markersize=3, label=label)

        # GRAD G-score
        if (tier, pair) in data['grad'] and best in data['grad'][(tier, pair)]:
            gs = data['grad'][(tier, pair)][best].get('g', [])
            if len(gs) == 10:
                figs['grad'].plot(BUCKET_X, gs, color=color, lw=1.8,
                                  marker='D', markersize=3, label=label)

    for metric, (title, ylabel) in panels.items():
        ax = figs[metric]
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xticks(BUCKET_X)
        ax.set_xticklabels(BUCKET_LABS, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel("Bucket", fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=7, loc='best', ncol=1)

        _savefig(ax.figure, out_dir / f"{best}_{metric}.png",
                 f"Best Model: {best.upper()} — {title}")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 7 — SCATTER PROFILE REGIONS  (β_early vs β_late with region zones)
# ══════════════════════════════════════════════════════════════════════════════

def _classify(be, bl):
    """Profile class from β_early, β_late values."""
    if be < -0.05 and bl < -0.02: return "MONOTONE"
    if be < -0.05:                 return "EARLY"
    if bl < -0.02:                 return "LATE"
    if be >  0.05 or bl >  0.02:  return "IMPROVING"
    return "FLAT"


def plot_scatter_profile_regions(data, plots_dir):
    """
    β_early (x) vs β_late (y) scatter.
    Background: colour-coded region zones from classification thresholds.
    Each dot = (model, pair, tier), labelled and coloured by profile class.
    """
    # Collect all (be, bl, profile_class, label) points
    points = []
    for (tier, pair), model_data in data['grad'].items():
        for model, info in model_data.items():
            be = info.get('beta_early', 0.0)
            bl = info.get('beta_late',  0.0)
            pc = info.get('profile', _classify(be, bl))
            points.append((be, bl, pc, model, pair, tier))

    if not points:
        print("  No β values — skipping scatter region plot.")
        return

    all_be = [p[0] for p in points]
    all_bl = [p[1] for p in points]
    pad    = 0.05
    xlim   = (min(all_be) - pad, max(all_be) + pad)
    ylim   = (min(all_bl) - pad, max(all_bl) + pad)

    # ── Background region map via meshgrid ────────────────────────────────────
    nx, ny = 400, 400
    xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], nx),
                         np.linspace(ylim[0], ylim[1], ny))
    class_to_idx = {"MONOTONE": 0, "EARLY": 1, "LATE": 2, "IMPROVING": 3, "FLAT": 4}
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    zz = np.zeros((ny, nx), dtype=int)
    for iy in range(ny):
        for ix in range(nx):
            zz[iy, ix] = class_to_idx[_classify(xx[iy, ix], yy[iy, ix])]

    # Build RGB image for background
    bg_rgb = np.zeros((ny, nx, 4))
    default_alpha = 0.18
    for idx, cls in idx_to_class.items():
        color = PROFILE_COLORS.get(cls, "#AAAAAA")
        r, g, b, _ = matplotlib.colors.to_rgba(color)
        mask = (zz == idx)
        bg_rgb[mask, 0] = r
        bg_rgb[mask, 1] = g
        bg_rgb[mask, 2] = b
        bg_rgb[mask, 3] = default_alpha

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(bg_rgb, extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
              origin='lower', aspect='auto', interpolation='nearest')

    # ── Region boundary lines ─────────────────────────────────────────────────
    lkw = dict(color='#555555', lw=1.0, ls='--', alpha=0.7)
    ax.axvline(-0.05, **lkw); ax.axvline(0.05, **lkw)
    ax.axhline(-0.02, **lkw); ax.axhline(0.02, **lkw)

    # Region labels (inside each zone)
    zone_labels = {
        "MONOTONE":  (xlim[0] + 0.01, ylim[0] + 0.01),
        "EARLY":     (xlim[0] + 0.01, 0.04),
        "LATE":      (0.01,            ylim[0] + 0.01),
        "IMPROVING": (0.07,            0.04),
        "FLAT":      (-0.04,          -0.01),
    }
    for cls, (tx, ty) in zone_labels.items():
        if xlim[0] < tx < xlim[1] and ylim[0] < ty < ylim[1]:
            ax.text(tx, ty, cls, fontsize=8, color=PROFILE_COLORS.get(cls, '#333'),
                    alpha=0.7, fontweight='bold')

    # ── Scatter dots ──────────────────────────────────────────────────────────
    model_markers = {"nllb": "o", "mbart": "s", "m2m100": "^"}
    plotted_classes = set()

    for be, bl, pc, model, pair, tier in points:
        color  = PROFILE_COLORS.get(pc, "#888888")
        marker = model_markers.get(model, "o")
        lbl    = pc if pc not in plotted_classes else "_"
        plotted_classes.add(pc)
        ax.scatter(be, bl, color=color, marker=marker,
                   s=90, zorder=5, alpha=0.9,
                   edgecolors='white', linewidths=0.6, label=lbl)
        # Pair+model annotation
        ax.annotate(f"{pair}\n{model}", (be, bl),
                    fontsize=6, ha='center', va='bottom',
                    xytext=(0, 6), textcoords='offset points', alpha=0.8)

    # Model marker legend
    for m, mk in model_markers.items():
        ax.scatter([], [], color='gray', marker=mk, s=60, label=f"▸ {m}")

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel("β_early  (slope on B1–B6)", fontsize=11)
    ax.set_ylabel("β_late   (slope on B5–B10)", fontsize=11)
    ax.axvline(0, color='black', lw=0.8, alpha=0.4)
    ax.axhline(0, color='black', lw=0.8, alpha=0.4)
    ax.grid(True, alpha=0.2, linestyle=':')
    ax.legend(fontsize=8, loc='upper right', ncol=2)

    _savefig(fig, plots_dir / "scatter_profile_regions.png",
             "Profile Class Regions — β_early vs β_late  (all models × pairs)")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 8 — CORRELATION + REGRESSION LINES  (justifying PMS)
# ══════════════════════════════════════════════════════════════════════════════

def _ols_line(x, y):
    """Return (y_fit, r2) for OLS fit y ~ x."""
    x = np.array(x, float); y = np.array(y, float)
    slope, intercept = np.polyfit(x, y, 1)
    y_fit = slope * x + intercept
    ss_res = float(np.sum((y - y_fit) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(max(0.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 1.0
    return y_fit, r2


def plot_correlation_regression(data, plots_dir):
    """
    Per model: 4 subplots (BLEU / chrF / TER / GRAD).
    Each subplot shows all lang-pair profiles (solid lines) overlaid with
    their individual OLS regression lines (dashed).
    Legend annotates PMS = R² for each pair — directly showing how well
    the regression fits the profile.
    """
    keys      = sorted(data['grad'].keys())
    pair_cmap = plt.cm.tab10(np.linspace(0, 1, max(len(keys), 1)))

    configs = [
        ('bleu',   'BLEU (0–1)',           False),
        ('chrfpp', 'chrF++ (0–1)',          False),
        ('ter',    'TER (0–1, ↓=better)',  True),
        ('grad',   'GRAD G-score (0–1)',    False),
    ]

    for model in MODELS:
        model_dir = plots_dir / "correlation_regression" / model
        model_dir.mkdir(parents=True, exist_ok=True)

        for metric, ylabel, is_ter in configs:
            fig, ax = plt.subplots(figsize=(7.5, 5.5))

            for (tier, pair), color in zip(keys, pair_cmap):
                # Get bucket scores
                if metric == 'grad':
                    if (tier, pair) not in data['grad']:
                        continue
                    if model not in data['grad'][(tier, pair)]:
                        continue
                    scores = data['grad'][(tier, pair)][model].get('g', [])
                    if len(scores) != 10:
                        continue
                else:
                    tkey = (tier, pair, model, metric)
                    if tkey not in data['tsv']:
                        continue
                    bdict  = data['tsv'][tkey]
                    scores = [bdict.get(b, np.nan) for b in BUCKETS]
                    if any(np.isnan(scores)):
                        continue

                scores = list(scores)
                pms_val = pms(scores, is_ter=is_ter)
                y_fit, r2 = _ols_line(BUCKET_X, scores)

                # Actual profile (solid)
                ax.plot(BUCKET_X, scores, color=color, lw=1.6,
                        marker='o', markersize=3, alpha=0.85,
                        label=f"{pair} PMS={pms_val:.3f}")

                # OLS regression line (dashed, same colour but lighter)
                ax.plot(BUCKET_X, y_fit, color=color, lw=1.8,
                        ls='--', alpha=0.55)

            ax.set_title(f"{ylabel.split(' ')[0]}  (model: {model})",
                         fontsize=10, fontweight='bold')
            ax.set_xticks(BUCKET_X)
            ax.set_xticklabels(BUCKET_LABS, rotation=45, ha='right', fontsize=7)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_xlabel("Bucket", fontsize=8)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(fontsize=6.5, loc='best', ncol=1,
                      title="— solid=profile  -- =OLS fit", title_fontsize=6)

            _savefig(fig, model_dir / f"{metric}.png",
                     f"Bucket Profile + OLS Fit — {model.upper()} — {ylabel.split(' ')[0]}\n"
                     f"PMS = R² of OLS fit on min-max normalised scores")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser(description="PMS & metric comparison plots")
    pa.add_argument("--root",  default=str(ROOT))
    pa.add_argument("--tiers", nargs="*", default=None)
    pa.add_argument("--pairs", nargs="*", default=None)
    args = pa.parse_args()

    root         = Path(args.root)
    grad_results = root / "results" / "GRAD_RESULTS"
    summary_tsv  = root / "results" / "SUMMARY" / "all_pairs_zeroshot_long.tsv"
    plots_dir    = grad_results / "plots"
    plots_dir.mkdir(exist_ok=True)

    tiers_f = set(args.tiers) if args.tiers else None
    pairs_f = set(args.pairs) if args.pairs else None

    print(f"Loading data ...")
    data = load_data(grad_results, summary_tsv, tiers_f, pairs_f)

    n_grad  = len(data['grad'])
    n_tsv   = len(set((t,p) for t,p,_,_ in data['tsv']))
    n_abl   = len(data['ablation'])
    n_pms   = len(data['pms'])
    print(f"  grad_scores  : {n_grad} pair+tier")
    print(f"  SUMMARY TSV  : {n_tsv} pair+tier")
    print(f"  ablation     : {n_abl} pair+tier")
    print(f"  pms          : {n_pms} pair+tier")
    print(f"\nGenerating plots → {plots_dir}\n")

    print("[1/5] Metric profiles per model ...")
    plot_metric_profiles(data, plots_dir)

    print("[2/5] PMS by metric per model ...")
    plot_pms_metrics(data, plots_dir)

    print("[3/5] Ablation G-profiles per model ...")
    plot_ablation_g_profiles(data, plots_dir)

    print("[4/5] PMS across GRAD variants per model ...")
    plot_pms_ablation(data, plots_dir)

    print("[5/5] Profile region plot (line/spaghetti) ...")
    plot_profile_regions(data, plots_dir)

    print("[6/8] Best model 4-metric comparison ...")
    plot_best_model_4metrics(data, plots_dir)

    print("[7/8] Scatter profile regions (β_early vs β_late) ...")
    plot_scatter_profile_regions(data, plots_dir)

    print("[8/8] Correlation + regression lines (justifying PMS) ...")
    plot_correlation_regression(data, plots_dir)

    print(f"\nDone.  All plots saved to {plots_dir}")


if __name__ == "__main__":
    main()
