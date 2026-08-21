#!/usr/bin/env python3
"""
generate_summary.py
===================
Single .txt report combining:
  - Best model ranking
  - Zero-shot scores (BLEU / chrF / TER / GRAD) per pair
  - PMS comparison table per model (BLEU vs chrF vs TER vs GRAD)
  - GRAD ablation PMS table per model
  - Cross-model PMS winner summary

Output → results/GRAD_RESULTS/summary_pms.txt

Usage:
  python scripts/generate_summary.py [--root <GRAD_rebuttal>] [--tiers LOW]
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from plot_pms import (
    load_data, pms,
    MODELS, VARIANT_NAMES, VARIANT_SHORT, BUCKETS, ROOT,
)

# ── Formatting helpers ────────────────────────────────────────────────────────

W2  = "═" * 120
W1  = "─" * 120
W3  = "·" * 120

def box(title):
    return f"\n{W2}\n  {title}\n{W2}"

def section(title):
    return f"\n{W1}\n  {title}\n{W1}"

def _fmt(v, decimals=4, width=10):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return f"{'—':>{width}}"
    return f"{v:>{width}.{decimals}f}"

def _winner(d):
    """Key of dict with highest value."""
    return max(d, key=d.get) if d else "—"


# ── PMS helpers ───────────────────────────────────────────────────────────────

def _pms_from_tsv(tsv, tier, pair, model, metric, is_ter=False):
    key    = (tier, pair, model, metric)
    bdict  = tsv.get(key, {})
    scores = [bdict.get(b, None) for b in BUCKETS]
    if any(s is None for s in scores):
        return None
    return pms(scores, is_ter=is_ter)


def _pms_grad(grad_data, tier, pair, model):
    """PMS of GRAD G-score profile."""
    if (tier, pair) not in grad_data:
        return None
    if model not in grad_data[(tier, pair)]:
        return None
    gs = grad_data[(tier, pair)][model].get('g', [])
    if len(gs) != 10:
        return None
    return pms(gs)


# ── Data aggregators ──────────────────────────────────────────────────────────

def avg_metric(tsv, tier, pair, model, metric):
    """Mean of per-bucket metric score (0-1 scale after /100)."""
    key    = (tier, pair, model, metric)
    bdict  = tsv.get(key, {})
    scores = [bdict.get(b) for b in BUCKETS if bdict.get(b) is not None]
    return float(np.mean(scores)) if scores else None


def _rank_models(data):
    """Return models sorted by avg GRAD descending."""
    totals = {m: [] for m in MODELS}
    for model_data in data['grad'].values():
        for model, info in model_data.items():
            totals[model].append(info.get('grad', 0.0))
    means = {m: (float(np.mean(v)) if v else 0.0) for m, v in totals.items()}
    return sorted(means, key=means.get, reverse=True), means


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

def build_ranking_section(data):
    ranked_models, grad_means = _rank_models(data)
    tsv = data['tsv']

    lines = [box("SECTION 1 — BEST MODEL RANKING  (sorted by avg GRAD)"), ""]

    # Compute per-model averages
    rows = []
    for model in ranked_models:
        bleu_vals = [avg_metric(tsv, t, p, model, 'bleu')
                     for t, p in data['grad'] if model in data['grad'][(t,p)]]
        chrf_vals = [avg_metric(tsv, t, p, model, 'chrfpp')
                     for t, p in data['grad'] if model in data['grad'][(t,p)]]
        ter_vals  = [avg_metric(tsv, t, p, model, 'ter')
                     for t, p in data['grad'] if model in data['grad'][(t,p)]]
        pms_g_vals = [_pms_grad(data['grad'], t, p, model)
                      for t, p in data['grad']]

        bleu_vals  = [v for v in bleu_vals  if v is not None]
        chrf_vals  = [v for v in chrf_vals  if v is not None]
        ter_vals   = [v for v in ter_vals   if v is not None]
        pms_g_vals = [v for v in pms_g_vals if v is not None]

        rows.append({
            'model':    model,
            'grad':     grad_means[model],
            'bleu':     float(np.mean(bleu_vals))  if bleu_vals  else None,
            'chrfpp':   float(np.mean(chrf_vals))  if chrf_vals  else None,
            'ter':      float(np.mean(ter_vals))   if ter_vals   else None,
            'pms_grad': float(np.mean(pms_g_vals)) if pms_g_vals else None,
        })

    hdr = (f"  {'Rank':>4}  {'Model':<10}  {'AvgGRAD':>10}  "
           f"{'AvgBLEU':>9}  {'AvgchrF':>9}  {'AvgTER':>9}  "
           f"{'PMS(GRAD)':>10}  Note")
    lines += [hdr, f"  {'-'*100}"]
    for rk, row in enumerate(rows, 1):
        note = "★ BEST" if rk == 1 else (f"#{rk}")
        lines.append(
            f"  {rk:>4}  {row['model']:<10}"
            f"{_fmt(row['grad'],6,10)}"
            f"{_fmt(row['bleu'],4,9)}"
            f"{_fmt(row['chrfpp'],4,9)}"
            f"{_fmt(row['ter'],4,9)}"
            f"{_fmt(row['pms_grad'],4,10)}"
            f"  {note}")
    lines += [f"  {'-'*100}",
              "  BLEU / chrF / TER: mean of per-bucket sacrebleu scores (0-1 after ÷100).",
              "  PMS(GRAD): profile monotonicity of GRAD G-score across B1-B10."]
    return "\n".join(lines), ranked_models, grad_means


def build_zeroshot_section(data):
    tsv        = data['tsv']
    grad_data  = data['grad']
    ranked, _  = _rank_models(data)
    keys       = sorted(grad_data.keys())

    lines = [box("SECTION 2 — ZERO-SHOT SCORES  (all models, all pairs)"), ""]
    hdr   = (f"  {'Pair':<10}  {'Tier':<7}  {'Model':<8}"
             f"  {'BLEU':>7}  {'chrF++':>7}  {'TER(↓)':>8}"
             f"  {'GRAD':>9}  {'PMS(G)':>8}  Profile")
    lines += [hdr, f"  {'-'*85}"]

    for tier, pair in keys:
        model_rows = []
        for model in ranked:
            bleu  = avg_metric(tsv, tier, pair, model, 'bleu')
            chrf  = avg_metric(tsv, tier, pair, model, 'chrfpp')
            ter   = avg_metric(tsv, tier, pair, model, 'ter')
            if (tier, pair) in grad_data and model in grad_data[(tier, pair)]:
                info    = grad_data[(tier, pair)][model]
                grad_v  = info.get('grad',    None)
                profile = info.get('profile', '—')
                pms_g   = _pms_grad(grad_data, tier, pair, model)
            else:
                grad_v = pms_g = None; profile = '—'
            model_rows.append((model, bleu, chrf, ter, grad_v, pms_g, profile))

        for i, (model, bleu, chrf, ter, grad_v, pms_g, profile) in enumerate(model_rows):
            pair_col = pair if i == 0 else ""
            tier_col = tier if i == 0 else ""
            note     = " ★" if model == ranked[0] else ""
            lines.append(
                f"  {pair_col:<10}  {tier_col:<7}  {model:<8}"
                f"{_fmt(bleu,4,7)}{_fmt(chrf,4,7)}{_fmt(ter,4,8)}"
                f"{_fmt(grad_v,6,9)}{_fmt(pms_g,4,8)}  {profile}{note}")
        lines.append(f"  {'·'*85}")

    lines += ["",
              "  BLEU/chrF/TER: mean of per-bucket sacrebleu scores (0-1 after ÷100).",
              "  TER: lower = better.  ★ = best model per pair."]
    return "\n".join(lines)


def build_pms_section(data, model, rank, is_best):
    tsv       = data['tsv']
    grad_data = data['grad']
    keys      = sorted(grad_data.keys())

    best_tag  = "  ★ BEST" if is_best else f"  #{rank}"
    lines = [section(f"SECTION 3.{rank} — PMS COMPARISON  "
                     f"[MODEL: {model.upper()}{best_tag}]"), ""]
    lines.append(
        "  PMS measures how monotonically a metric's per-bucket score follows "
        "a straight line\n"
        "  across B1-B10.  PMS ≈ 1.0 → smooth / monotonic.  PMS ≈ 0 → oscillating.\n")

    hdr = (f"  {'Pair':<10}  {'Tier':<6}"
           f"  {'PMS(BLEU)':>10}  {'PMS(chrF)':>10}"
           f"  {'PMS(TER)':>10}  {'PMS(GRAD)':>10}  Best")
    lines += [hdr, f"  {'-'*72}"]

    col_vals = defaultdict(list)   # metric → list of pms values
    for tier, pair in keys:
        pb  = _pms_from_tsv(tsv, tier, pair, model, 'bleu')
        pc  = _pms_from_tsv(tsv, tier, pair, model, 'chrfpp')
        pt  = _pms_from_tsv(tsv, tier, pair, model, 'ter', is_ter=True)
        pg  = _pms_grad(grad_data, tier, pair, model)
        d   = {'BLEU': pb, 'chrF': pc, 'TER': pt, 'GRAD': pg}
        best_m = max((k for k, v in d.items() if v is not None),
                     key=lambda k: d[k] or -1, default="—")
        lines.append(
            f"  {pair:<10}  {tier:<6}"
            f"{_fmt(pb,4,10)}{_fmt(pc,4,10)}"
            f"{_fmt(pt,4,10)}{_fmt(pg,4,10)}  {best_m}")
        for k, v in d.items():
            if v is not None:
                col_vals[k].append(v)

    lines.append(f"  {'─'*72}")
    avgs = {k: float(np.mean(v)) if v else None for k, v in col_vals.items()}
    best_avg = max((k for k, v in avgs.items() if v is not None),
                   key=lambda k: avgs[k] or -1, default="—")
    lines.append(
        f"  {'Average':<10}  {'':6}"
        f"{_fmt(avgs.get('BLEU'),4,10)}{_fmt(avgs.get('chrF'),4,10)}"
        f"{_fmt(avgs.get('TER'),4,10)}{_fmt(avgs.get('GRAD'),4,10)}  {best_avg}")

    # GRAD advantage
    other_pms = [avgs[k] for k in ('BLEU','chrF','TER') if avgs.get(k) is not None]
    if other_pms and avgs.get('GRAD') is not None:
        adv = avgs['GRAD'] - max(other_pms)
        sign = '+' if adv >= 0 else ''
        lines.append(f"\n  PMS(GRAD) advantage over best other metric: {sign}{adv:.4f}")

    return "\n".join(lines)


def build_ablation_pms_section(data, model, rank, is_best):
    pms_data  = data['pms']
    abl_data  = data['ablation']
    grad_data = data['grad']
    keys      = sorted(set(list(pms_data.keys()) + list(abl_data.keys())))

    best_tag = "  ★ BEST" if is_best else f"  #{rank}"
    lines = [section(f"SECTION 4.{rank} — GRAD ABLATION PMS  "
                     f"[MODEL: {model.upper()}{best_tag}]"), ""]
    lines.append(
        "  PMS of G-score bucket profile under each GRAD variant.\n"
        "  Higher = more monotonic length-sensitivity curve.\n")

    # Header with short variant labels
    vn_hdr = "  ".join(f"{v:>7}" for v in VARIANT_SHORT)
    lines.append(f"  {'Pair':<10}  {'Tier':<6}  {vn_hdr}  {'Best':>14}  ΔPMSv3-v1")
    lines.append(f"  {'-'*110}")

    col_vals = defaultdict(list)

    for tier, pair in keys:
        row_pms = {}
        for vi, vn in enumerate(VARIANT_NAMES):
            pv = None
            if (tier, pair) in pms_data:
                pv = pms_data[(tier, pair)].get(vn, {}).get(model)
            if pv is None and (tier, pair) in abl_data:
                gs = abl_data[(tier, pair)].get(vn, {}).get(model, [])
                if len(gs) == 10:
                    pv = pms(gs)
            row_pms[vn] = pv
            if pv is not None:
                col_vals[vn].append(pv)

        vals_str = "  ".join(
            _fmt(row_pms.get(vn), 4, 7) for vn in VARIANT_NAMES)
        best_vn  = max((vn for vn, v in row_pms.items() if v is not None),
                       key=lambda k: row_pms[k] or -1, default="—")
        best_sh  = VARIANT_SHORT[VARIANT_NAMES.index(best_vn)] if best_vn != "—" else "—"

        pv1 = row_pms.get("GRAD-v1");    pv3 = row_pms.get("GRAD-v3 (1+2+3)")
        delta = f"{pv3-pv1:+.4f}" if pv1 is not None and pv3 is not None else "—"

        lines.append(f"  {pair:<10}  {tier:<6}  {vals_str}  {best_sh:>14}  {delta:>10}")

    lines.append(f"  {'─'*110}")
    avgs_str = "  ".join(
        _fmt(float(np.mean(col_vals[vn])) if col_vals[vn] else None, 4, 7)
        for vn in VARIANT_NAMES)
    best_avg_vn = max((vn for vn in VARIANT_NAMES if col_vals[vn]),
                      key=lambda k: np.mean(col_vals[k]), default="—")
    best_avg_sh = VARIANT_SHORT[VARIANT_NAMES.index(best_avg_vn)] if best_avg_vn != "—" else "—"
    avg_v1  = float(np.mean(col_vals["GRAD-v1"]))               if col_vals["GRAD-v1"]               else None
    avg_v3  = float(np.mean(col_vals["GRAD-v3 (1+2+3)"]))       if col_vals["GRAD-v3 (1+2+3)"]       else None
    avg_delta = f"{avg_v3-avg_v1:+.4f}" if avg_v1 and avg_v3 else "—"
    lines.append(f"  {'Average':<10}  {'':6}  {avgs_str}  {best_avg_sh:>14}  {avg_delta:>10}")

    lines.append(f"\n  Best variant overall: {best_avg_vn}")
    if avg_v3 is not None and avg_v1 is not None:
        lines.append(f"  GRAD-v3 vs GRAD-v1 avg PMS: {avg_v3:.4f} vs {avg_v1:.4f}"
                     f"  (Δ = {avg_v3-avg_v1:+.4f})")

    return "\n".join(lines)


def build_cross_model_section(data, ranked_models):
    """Which model wins PMS(GRAD) per pair, and which metric has highest PMS."""
    tsv       = data['tsv']
    grad_data = data['grad']
    keys      = sorted(grad_data.keys())

    lines = [box("SECTION 5 — CROSS-MODEL PMS SUMMARY"), ""]
    lines.append("  5a. Best model per pair by PMS(GRAD-v3)\n")

    hdr = (f"  {'Pair':<10}  {'Tier':<6}  "
           + "  ".join(f"{'PMS('+m+')':>12}" for m in ranked_models)
           + f"  {'Winner':>10}")
    lines += [hdr, f"  {'-'*80}"]

    for tier, pair in keys:
        pms_per_model = {}
        for model in ranked_models:
            pms_per_model[model] = _pms_grad(grad_data, tier, pair, model)
        vals  = "  ".join(_fmt(pms_per_model[m], 4, 12) for m in ranked_models)
        wm    = max((m for m, v in pms_per_model.items() if v is not None),
                    key=lambda k: pms_per_model[k] or -1, default="—")
        lines.append(f"  {pair:<10}  {tier:<6}  {vals}  {wm:>10}")

    lines += [f"  {'─'*80}", ""]
    lines.append("  5b. Best metric by PMS per pair (averaged across models)\n")

    hdr2 = (f"  {'Pair':<10}  {'Tier':<6}"
            f"  {'PMS(BLEU)':>10}  {'PMS(chrF)':>10}"
            f"  {'PMS(TER)':>10}  {'PMS(GRAD)':>10}  Best")
    lines += [hdr2, f"  {'-'*75}"]

    for tier, pair in keys:
        pb_list = [_pms_from_tsv(tsv, tier, pair, m, 'bleu')         for m in MODELS]
        pc_list = [_pms_from_tsv(tsv, tier, pair, m, 'chrfpp')       for m in MODELS]
        pt_list = [_pms_from_tsv(tsv, tier, pair, m, 'ter', True)    for m in MODELS]
        pg_list = [_pms_grad(grad_data, tier, pair, m)               for m in MODELS]

        def _avg(lst): return float(np.mean([v for v in lst if v is not None])) if any(v is not None for v in lst) else None

        pb, pc, pt, pg = _avg(pb_list), _avg(pc_list), _avg(pt_list), _avg(pg_list)
        d    = {'BLEU': pb, 'chrF': pc, 'TER': pt, 'GRAD': pg}
        best = max((k for k, v in d.items() if v is not None), key=lambda k: d[k] or -1, default="—")
        lines.append(
            f"  {pair:<10}  {tier:<6}"
            f"{_fmt(pb,4,10)}{_fmt(pc,4,10)}"
            f"{_fmt(pt,4,10)}{_fmt(pg,4,10)}  {best}")

    return "\n".join(lines)


def build_ablation_scores_section(data, ranked_models):
    """GRAD scores (not PMS) per variant per model — TABLE 1 of ablation."""
    abl_data = data['ablation']
    keys     = sorted(abl_data.keys())

    lines = [box("SECTION 6 — GRAD ABLATION SCORES  (scalar GRAD per variant per model)"), ""]
    lines.append(
        "  Scalar GRAD scores under each ablation variant (not PMS).\n"
        "  Directly shows which variant produces the highest GRAD score.\n")

    for model in ranked_models:
        best_tag = " ★ BEST" if model == ranked_models[0] else ""
        lines.append(section(f"Model: {model.upper()}{best_tag}"))
        hdr = (f"  {'Pair':<10}  {'Tier':<6}  "
               + "  ".join(f"{v:>10}" for v in VARIANT_SHORT)
               + f"  {'Best':>12}  ΔGRADv3-v1")
        lines += ["", hdr, f"  {'-'*120}"]
        col_vals = defaultdict(list)

        for tier, pair in keys:
            if (tier, pair) not in abl_data: continue
            row_scores = {}
            # Get GRAD scores from ablation TABLE 5 (only v1 and v3 have per-bucket G)
            # For full variant GRAD scores we need ablation TABLE 1 —
            # fall back to pms.txt ranks if ablation table1 not parsed here
            abl_g = abl_data[(tier, pair)]
            for vn in VARIANT_NAMES:
                # Compute GRAD-style total from G-scores (mean as proxy if available)
                gs = abl_g.get(vn, {}).get(model, [])
                if len(gs) == 10:
                    active = [g for g in gs if g > 0]
                    row_scores[vn] = float(np.mean(active)) if active else 0.0
                else:
                    row_scores[vn] = None
                if row_scores[vn] is not None:
                    col_vals[vn].append(row_scores[vn])

            vals_str = "  ".join(_fmt(row_scores.get(vn), 4, 10) for vn in VARIANT_NAMES)
            valid    = {vn: v for vn, v in row_scores.items() if v is not None}
            best_vn  = max(valid, key=valid.get) if valid else "—"
            best_sh  = VARIANT_SHORT[VARIANT_NAMES.index(best_vn)] if best_vn != "—" else "—"
            v1       = row_scores.get("GRAD-v1");  v3 = row_scores.get("GRAD-v3 (1+2+3)")
            delta    = f"{v3-v1:+.4f}" if v1 is not None and v3 is not None else "—"
            lines.append(f"  {pair:<10}  {tier:<6}  {vals_str}  {best_sh:>12}  {delta:>10}")

        lines.append(f"  {'─'*120}")
        avgs_str = "  ".join(
            _fmt(float(np.mean(col_vals[vn])) if col_vals[vn] else None, 4, 10)
            for vn in VARIANT_NAMES)
        best_avg_vn = max((vn for vn in VARIANT_NAMES if col_vals[vn]),
                          key=lambda k: np.mean(col_vals[k]), default="—")
        best_avg_sh = VARIANT_SHORT[VARIANT_NAMES.index(best_avg_vn)] if best_avg_vn != "—" else "—"
        a1 = float(np.mean(col_vals["GRAD-v1"]))           if col_vals["GRAD-v1"]           else None
        a3 = float(np.mean(col_vals["GRAD-v3 (1+2+3)"])) if col_vals["GRAD-v3 (1+2+3)"] else None
        avg_d = f"{a3-a1:+.4f}" if a1 and a3 else "—"
        lines.append(f"  {'Average':<10}  {'':6}  {avgs_str}  {best_avg_sh:>12}  {avg_d:>10}")
        lines.append(f"  Note: G-score used here = mean of active per-bucket G values "
                     f"(proxy; see *_ablation.txt for full GRAD components).\n")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser(description="Generate single PMS summary .txt")
    pa.add_argument("--root",  default=str(ROOT))
    pa.add_argument("--tiers", nargs="*", default=None)
    pa.add_argument("--pairs", nargs="*", default=None)
    pa.add_argument("--out",   default=None,
                    help="Output path (default: results/GRAD_RESULTS/summary_pms.txt)")
    args = pa.parse_args()

    root         = Path(args.root)
    grad_results = root / "results" / "GRAD_RESULTS"
    summary_tsv  = root / "results" / "SUMMARY" / "all_pairs_zeroshot_long.tsv"
    out_path     = Path(args.out) if args.out else grad_results / "summary_pms.txt"

    tiers_f = set(args.tiers) if args.tiers else None
    pairs_f = set(args.pairs) if args.pairs else None

    print("Loading data ...")
    data = load_data(grad_results, summary_tsv, tiers_f, pairs_f)

    ranked_models, grad_means = _rank_models(data)
    best_model = ranked_models[0]

    # ── Build report ───────────────────────────────────────────────────────────
    parts = []

    # Title
    tiers_str = ', '.join(sorted(set(t for t,_ in data['grad']))) or 'ALL'
    parts.append(
        f"{W2}\n"
        f"  GRAD ZERO-SHOT EVALUATION — PMS SUMMARY REPORT\n"
        f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"  Tiers     : {tiers_str}\n"
        f"  Pairs     : {len(data['grad'])} lang-pair+tier combinations\n"
        f"  Models    : {', '.join(MODELS)}\n"
        f"  Best model: {best_model.upper()}  "
        f"(avg GRAD = {grad_means[best_model]:.4f})\n"
        f"{W2}")

    # Section 1: ranking
    ranking_text, ranked_models, grad_means = build_ranking_section(data)
    parts.append(ranking_text)

    # Section 2: zero-shot scores
    parts.append(build_zeroshot_section(data))

    # Section 3: PMS comparison per model (best first)
    for rank, model in enumerate(ranked_models, 1):
        parts.append(build_pms_section(data, model, rank, model == best_model))

    # Section 4: ablation PMS per model
    for rank, model in enumerate(ranked_models, 1):
        parts.append(build_ablation_pms_section(data, model, rank, model == best_model))

    # Section 5: cross-model summary
    parts.append(build_cross_model_section(data, ranked_models))

    # Section 6: ablation G-scores per variant
    parts.append(build_ablation_scores_section(data, ranked_models))

    # Footer
    parts.append(
        f"\n{W2}\n"
        f"  END OF REPORT\n"
        f"  PMS = R² of OLS fit on min-max normalised bucket scores\n"
        f"  PMS ≈ 1.0 → monotonic profile   PMS ≈ 0 → oscillating profile\n"
        f"  GRAD-v3 = (PM_p2 × PCS × Floor)^(1/3)   "
        f"Buckets: B1(1-10) … B10(91+)\n"
        f"{W2}\n")

    report = "\n".join(parts)

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"Report saved → {out_path}")
    print(f"  {len(report.splitlines())} lines  "
          f"({len(report)//1024} KB)")


if __name__ == "__main__":
    main()
