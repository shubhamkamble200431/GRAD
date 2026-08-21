#!/usr/bin/env python3
"""
generate_paper_tables.py — final numerical-result tables for the paper
=========================================================================
Pure reporting script — reads already-computed results only, computes
nothing new. Run this any time after run_all_grad.py and
compute_aggregate_metrics.py; re-run it again later as more pairs/tiers
finish — it always reflects whatever is complete *right now*.

A (tier, pair) is only included once it has ALL THREE of:
  - GRAD-v3 score            results/GRAD_RESULTS/<pair>_<tier>_grad_scores.txt
  - PMS score                results/GRAD_RESULTS/<pair>_<tier>_pms.txt
  - Aggregate metrics         results/metrices_results/<tier>/<pair>_metrics.json
Partially-finished pairs (e.g. GRAD scored but metrics not computed yet, or
vice versa) are silently left out rather than shown with holes — re-run this
script once they finish and they'll appear automatically.

Produces one text file with four tables, each scoped to only the tiers that
currently have at least one fully-complete pair:

  Table 1 — GRAD-v3 scores            (pair x model, per tier)
  Table 2 — PMS (Profile Monotonicity Score)   (pair x model, per tier)
  Table 3 — Aggregate reference metrics        (pair x model x metric, per tier)
  Table 4 — GRAD-v3 vs reference-metric correlation (Spearman, per tier x model)

Usage:
  python scripts/generate_paper_tables.py
  python scripts/generate_paper_tables.py --tiers LOW
  python scripts/generate_paper_tables.py --out results/paper_tables/my_tables.txt
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp

ROOT         = pp.ROOT
GRAD_RESULTS = pp.GRAD_RESULTS
METRICS_DIR  = ROOT / "results" / "metrices_results"

TIERS       = ["LOW", "MEDIUM", "HIGH"]
MODELS      = pp.MODELS
ALL_PAIRS   = ["cs-en", "de-en", "de-fr", "en-cs", "en-de", "en-ru", "fr-de",
               "ru-en", "en-hi", "hi-en", "en-fr", "fr-en"]
REF_METRICS = ["bleu", "chrf", "chrf2", "ter", "meteor", "comet", "bertscore", "bleurt"]
PMS_VARIANT = "GRAD-v3 (1+2+3)"
MIN_PAIRS_FOR_CORR = 3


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


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_metrices(tiers_f=None):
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
            try:
                with open(fpath, encoding="utf-8") as f:
                    out[(tier, pair)] = json.load(f)
            except Exception as e:
                print(f"  [WARN] could not read {fpath}: {e}")
    return out


def find_complete_pairs(tiers_f=None):
    """(tier, pair) tuples that have grad_scores + pms + metrics all present.
    GRAD_RESULTS layout: <type>/<TIER>/<pair>.txt (grad_scores/ ablation/ stats/ pms/)."""
    complete = {}
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        pairs = []
        for pair in ALL_PAIRS:
            has_grad = (GRAD_RESULTS / "grad_scores" / tier / f"{pair}.txt").exists()
            has_pms  = (GRAD_RESULTS / "pms" / tier / f"{pair}.txt").exists()
            has_met  = (METRICS_DIR / tier / f"{pair}_metrics.json").exists()
            if has_grad and has_pms and has_met:
                pairs.append(pair)
        if pairs:
            complete[tier] = pairs
    return complete


# ══════════════════════════════════════════════════════════════════════════════
#  TABLE BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

SEP  = "-" * 100
DSEP = "=" * 100


def table1_grad_scores(complete, grad_data, out):
    out.append(DSEP)
    out.append("  TABLE 1 — GRAD-v3 Scores")
    out.append(DSEP)
    out.append("  Higher = better average quality with a more stable (non-degrading) profile")
    out.append("  across sentence-length buckets B1-B10.")
    for tier, pairs in complete.items():
        out.append("")
        out.append(f"  [{tier}]")
        out.append(SEP)
        header = f"  {'Pair':<10}" + "".join(f"{m:>12}" for m in MODELS)
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))
        for pair in pairs:
            scores = grad_data.get((tier, pair), {})
            row = f"  {pair:<10}"
            for m in MODELS:
                v = scores.get(m, {}).get("grad")
                row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
            out.append(row)
    out.append("")


def table2_pms(complete, pms_data, out):
    out.append(DSEP)
    out.append("  TABLE 2 — PMS (Profile Monotonicity Score)")
    out.append(DSEP)
    out.append(f"  R-squared of an OLS fit on the per-bucket G-profile ({PMS_VARIANT} variant).")
    out.append("  Range [0, 1] — higher = smoother/more monotonic quality-vs-length profile.")
    for tier, pairs in complete.items():
        out.append("")
        out.append(f"  [{tier}]")
        out.append(SEP)
        header = f"  {'Pair':<10}" + "".join(f"{m:>12}" for m in MODELS)
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))
        for pair in pairs:
            variants = pms_data.get((tier, pair), {})
            row_scores = variants.get(PMS_VARIANT, {})
            row = f"  {pair:<10}"
            for m in MODELS:
                v = row_scores.get(m)
                row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
            out.append(row)
    out.append("")


def table3_ref_metrics(complete, metrices, out):
    out.append(DSEP)
    out.append("  TABLE 3 — Aggregate Reference Metrics (overall, mean across B1-B10)")
    out.append(DSEP)
    out.append("  bleu/chrf/chrf2(chrF++)/meteor/comet/bertscore/bleurt: higher = better.")
    out.append("  ter: lower = better. '--' = metric unavailable (package/model not usable).")
    for tier, pairs in complete.items():
        out.append("")
        out.append(f"  [{tier}]")
        for pair in pairs:
            pair_res = metrices.get((tier, pair), {})
            out.append("")
            out.append(f"  {pair}")
            header = f"    {'Model':<10}" + "".join(f"{m:>10}" for m in REF_METRICS)
            out.append(header)
            out.append("    " + "-" * (len(header) - 4))
            for model in MODELS:
                overall = pair_res.get(model, {}).get("overall", {})
                row = f"    {model:<10}"
                for met in REF_METRICS:
                    v = overall.get(met)
                    row += f"{v:>10.2f}" if v is not None else f"{'--':>10}"
                out.append(row)
    out.append("")


def table4_correlation(complete, grad_data, metrices, out):
    out.append(DSEP)
    out.append("  TABLE 4 — GRAD-v3 vs Reference-Metric Correlation (Spearman rho)")
    out.append(DSEP)
    out.append("  Computed across the language pairs listed in Table 1, per model.")
    out.append("  '--' = fewer than 3 pairs with both scores available for that metric.")
    for tier, pairs in complete.items():
        per_model_metric_pts = {m: {met: [] for met in REF_METRICS} for m in MODELS}
        for pair in pairs:
            grad_scores = grad_data.get((tier, pair), {})
            met_scores  = metrices.get((tier, pair), {})
            for model in MODELS:
                if model not in grad_scores or model not in met_scores:
                    continue
                g = grad_scores[model]["grad"]
                overall = met_scores[model].get("overall", {})
                for met in REF_METRICS:
                    v = overall.get(met)
                    if v is not None:
                        per_model_metric_pts[model][met].append((g, v))

        out.append("")
        out.append(f"  [{tier}]  ({len(pairs)} lang pairs)")
        out.append(SEP)
        header = f"  {'Model':<10}" + "".join(f"{m:>10}" for m in REF_METRICS)
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))
        for model in MODELS:
            row = f"  {model:<10}"
            for met in REF_METRICS:
                pts = per_model_metric_pts[model][met]
                if len(pts) < MIN_PAIRS_FOR_CORR:
                    row += f"{'--':>10}"
                    continue
                g_vals, m_vals = zip(*pts)
                rho = spearman_corr(g_vals, m_vals)
                row += f"{rho:>10.3f}" if not np.isnan(rho) else f"{'--':>10}"
            out.append(row)
    out.append("")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser(description="Generate paper-ready numerical result tables")
    pa.add_argument("--tiers", nargs="*", default=None)
    pa.add_argument("--out", default=None,
                    help="Default: results/paper_tables/results_tables.txt")
    args = pa.parse_args()

    tiers_f = set(args.tiers) if args.tiers else None
    out_path = Path(args.out) if args.out else ROOT / "results" / "paper_tables" / "results_tables.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    complete = find_complete_pairs(tiers_f)
    if not complete:
        print("No (tier, pair) combination is fully complete yet "
             "(needs grad_scores + pms + metrics all present). Nothing to write.")
        sys.exit(0)

    print("Fully-complete pairs (grad_scores + pms + metrics), included below:")
    total = 0
    for tier, pairs in complete.items():
        print(f"  {tier}: {len(pairs)}/{len(ALL_PAIRS)} -> {pairs}")
        total += len(pairs)
    left_out = {t: [p for p in ALL_PAIRS if p not in complete.get(t, [])] for t in TIERS}
    for tier, pairs in left_out.items():
        if pairs and (not tiers_f or tier in tiers_f):
            print(f"  {tier}: {len(pairs)} not yet complete, left out for now -> {pairs}")

    # GRAD_RESULTS layout: <type>/<TIER>/<pair>.txt (grad_scores/ ablation/ stats/ pms/)
    grad_data = {}
    pms_data  = {}
    for type_name, store, parser in [("grad_scores", grad_data, pp.parse_grad_scores),
                                     ("pms", pms_data, pp.parse_pms_table5)]:
        type_dir = GRAD_RESULTS / type_name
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
                text = fpath.read_text(encoding="utf-8", errors="replace")
                store[(tier, pair)] = parser(text)

    metrices = load_metrices(tiers_f)

    out = []
    out.append(DSEP)
    out.append("  GRAD_rebuttal — FINAL NUMERICAL RESULTS")
    out.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    out.append(f"  Scope: {total} (tier, pair) combination(s) fully complete — see console output "
              f"for what's left out")
    out.append(DSEP)
    out.append("")

    table1_grad_scores(complete, grad_data, out)
    table2_pms(complete, pms_data, out)
    table3_ref_metrics(complete, metrices, out)
    table4_correlation(complete, grad_data, metrices, out)

    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
