#!/usr/bin/env python3
"""
grad_criteria.py — FSI / DTI / PDC: three criteria beyond PMS to argue GRAD
is needed alongside (not replaced by) the 8 reference metrics
================================================================================
All three are computed from data already on disk (results/<metric>_only/*.tsv,
results/GRAD_RESULTS/grad_scores/*.txt) — no raw prediction re-scoring, no GPU.

1. FSI (Floor Sensitivity Index)
   Controlled degradation-injection test. For every (tier, pair, model, metric),
   take the real 10-bucket score vector, replace ONE bucket with its
   worst-case value (holding the other 9 fixed), and measure how much the
   metric's OWN aggregation (arithmetic mean for the 8 reference metrics,
   the actual GRAD-v3 formula for GRAD — via grad_formula_ablation.score_variant
   with variant="base") reacts. Higher FSI = more sensitive to a single
   catastrophic bucket = better at not diluting localized failure into a
   flat average. This is metric-agnostic by construction: nothing here uses
   GRAD's formula on the reference metrics, only GRAD's own formula on
   GRAD's own bucket vector, exactly like every other metric.

2. DTI (Discrimination-under-Tie Index)
   For every (tier, pair), for every pair of the 3 models whose BLEU scores
   are tied within --tie-eps, compute every metric's own normalized score
   gap on that same model pair. Average across all near-ties. Formalizes
   the "BLEU-tied but far-apart GRAD" argument from
   results/paper_content/grad/aggregate_metric_blindspot.txt.

3. PDC (Profile Diversity Capture)
   Same BLEU-near-tie pairs as DTI, but split into two subsets using GRAD's
   own profile classification (MONOTONE/EARLY/LATE/IMPROVING/FLAT, read
   straight from grad_scores.txt — this is the "component of GRAD" this
   criterion is required to contain): pairs whose two models have DIFFERENT
   profile classes vs pairs that SHARE a profile class. If a metric's own
   score gap is much larger in the profile-diverse subset than the
   profile-uniform subset, that metric is picking up on degradation SHAPE,
   not just BLEU-adjacent quality. GRAD is expected to show the largest
   diverse-minus-uniform delta; the 8 reference metrics (pure bucket means)
   have no shape-sensitivity mechanism and should show close to zero delta.

Output: results/paper_content/criteria/criteria_report.txt

Usage:
  python scripts/grad_criteria.py
  python scripts/grad_criteria.py --tie-eps 1.5
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp
from metric_common import ALL_METRICS, LOWER_BETTER, BUCKETS
from paper_zeroshot import load_all_metrics, PAIR_ORDER
from paper_grad import load_grad_scores
from grad_formula_ablation import score_variant  # reuse the exact GRAD-v3 "base" aggregation

ROOT    = pp.ROOT
TIERS   = ["LOW", "MEDIUM", "HIGH"]
MODELS  = pp.MODELS
OUT_DIR = ROOT / "results" / "paper_content" / "criteria"
ALL_COLS = ALL_METRICS + ["grad"]  # 9 columns, same convention as PMS_COLS


def _scale(metric):
    return 1.0 if metric == "grad" else 100.0


def _worst_val(metric):
    if metric == "grad":
        return 0.0
    return 100.0 if metric in LOWER_BETTER else 0.0


# ── 1. FSI ──────────────────────────────────────────────────────────────────

def compute_fsi(metric_data, grad_data):
    """metric -> {tier: mean_normalized_delta}; also pooled."""
    deltas = {m: {t: [] for t in TIERS} for m in ALL_COLS}

    for tier in TIERS:
        for pair in PAIR_ORDER:
            for model in MODELS:
                for metric in ALL_METRICS:
                    vals = [metric_data.get((metric, tier, pair, model, b)) for b in BUCKETS]
                    if any(v is None for v in vals):
                        continue
                    base = float(np.mean(vals))
                    worst = _worst_val(metric)
                    for k in range(10):
                        corrupted = list(vals)
                        corrupted[k] = worst
                        cval = float(np.mean(corrupted))
                        deltas[metric][tier].append(abs(base - cval) / _scale(metric))

                info = grad_data.get((tier, pair), {}).get(model)
                g = info.get("g", []) if info else []
                if len(g) == 10:
                    base = score_variant(g, "base")
                    for k in range(10):
                        corrupted = list(g)
                        corrupted[k] = 0.0
                        cval = score_variant(corrupted, "base")
                        deltas["grad"][tier].append(abs(base - cval) / _scale("grad"))

    fsi = {m: {t: (float(np.mean(deltas[m][t])) if deltas[m][t] else None) for t in TIERS} for m in ALL_COLS}
    pooled = {m: float(np.mean([x for t in TIERS for x in deltas[m][t]])) for m in ALL_COLS}
    return fsi, pooled


# ── shared: near-tie pairs on BLEU ──────────────────────────────────────────

def _score(metric_data, grad_data, metric, tier, pair, model):
    if metric == "grad":
        info = grad_data.get((tier, pair), {}).get(model)
        return info.get("grad") if info else None
    return metric_data.get((metric, tier, pair, model, "ALL"))


def find_near_ties(metric_data, grad_data, tie_eps, tie_metric="bleu"):
    """List of (tier, pair, model_a, model_b, profile_a, profile_b) with
    |tie_metric_a - tie_metric_b| < tie_eps, where tie_eps is expressed on a
    0-100-equivalent scale regardless of tie_metric (so eps=2.0 means "2 BLEU
    points" for an 8-reference-metric tie_metric, and "0.02" for tie_metric="grad",
    whose native scale is 0-1) — this keeps eps directly comparable across all
    9 possible tie-defining metrics."""
    native_eps = tie_eps * _scale(tie_metric) / 100.0
    ties = []
    for tier in TIERS:
        for pair in PAIR_ORDER:
            ref = {m: _score(metric_data, grad_data, tie_metric, tier, pair, m) for m in MODELS}
            profiles = {m: grad_data.get((tier, pair), {}).get(m, {}).get("profile") for m in MODELS}
            for i in range(len(MODELS)):
                for j in range(i + 1, len(MODELS)):
                    a, b = MODELS[i], MODELS[j]
                    if ref[a] is None or ref[b] is None:
                        continue
                    if abs(ref[a] - ref[b]) < native_eps:
                        ties.append((tier, pair, a, b, profiles[a], profiles[b]))
    return ties


# ── 2. DTI ──────────────────────────────────────────────────────────────────

def compute_dti(metric_data, grad_data, ties):
    gaps = {m: [] for m in ALL_COLS}
    for tier, pair, a, b, pa, pb in ties:
        for metric in ALL_COLS:
            sa = _score(metric_data, grad_data, metric, tier, pair, a)
            sb = _score(metric_data, grad_data, metric, tier, pair, b)
            if sa is None or sb is None:
                continue
            gaps[metric].append(abs(sa - sb) / _scale(metric))
    dti = {m: (float(np.mean(gaps[m])) if gaps[m] else None) for m in ALL_COLS}
    return dti, gaps


# ── 3. PDC ──────────────────────────────────────────────────────────────────

def compute_pdc(metric_data, grad_data, ties):
    diverse = {m: [] for m in ALL_COLS}
    uniform = {m: [] for m in ALL_COLS}
    for tier, pair, a, b, pa, pb in ties:
        bucket = diverse if (pa is not None and pb is not None and pa != pb) else uniform
        for metric in ALL_COLS:
            sa = _score(metric_data, grad_data, metric, tier, pair, a)
            sb = _score(metric_data, grad_data, metric, tier, pair, b)
            if sa is None or sb is None:
                continue
            bucket[metric].append(abs(sa - sb) / _scale(metric))

    pdc = {}
    for m in ALL_COLS:
        dv = float(np.mean(diverse[m])) if diverse[m] else None
        uv = float(np.mean(uniform[m])) if uniform[m] else None
        delta = (dv - uv) if (dv is not None and uv is not None) else None
        pdc[m] = {"diverse": dv, "uniform": uv, "delta": delta,
                   "n_diverse": len(diverse[m]), "n_uniform": len(uniform[m])}
    return pdc


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--tie-eps", type=float, default=1.0,
                     help="BLEU-point threshold (0-100 scale) below which two models on the "
                          "same pair count as a 'near tie'. Default 1.0.")
    args = pa.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 8 reference metrics + GRAD scores...")
    metric_data = load_all_metrics()
    grad_data = load_grad_scores()

    print("[1/3] FSI (floor sensitivity, degradation injection)...")
    fsi, fsi_pooled = compute_fsi(metric_data, grad_data)

    print("[2/3] Finding BLEU near-ties + DTI...")
    ties = find_near_ties(metric_data, grad_data, args.tie_eps)
    dti, _ = compute_dti(metric_data, grad_data, ties)

    print("[3/3] PDC (profile-diversity split of the same near-ties)...")
    pdc = compute_pdc(metric_data, grad_data, ties)

    lines = []
    A = lines.append
    A("=" * 110)
    A("  GRAD CRITERIA — FSI / DTI / PDC  (beyond PMS)")
    A(f"  tie-eps = {args.tie_eps} BLEU points  |  {len(ties)} near-tied model pairs found across "
      f"{len(TIERS)} tiers x {len(PAIR_ORDER)} pairs x 3 model-pairs/pair")
    A("=" * 110)

    A("\n" + "-" * 110)
    A("  1. FSI — Floor Sensitivity Index  (mean normalized |Δoverall| from single-bucket worst-case injection)")
    A("     Higher = metric reacts more to one catastrophic bucket instead of diluting it into the average.")
    A("-" * 110)
    header = f"  {'Metric':<12}" + "".join(f"{t:>12}" for t in TIERS) + f"{'POOLED':>12}"
    A(header)
    A("  " + "-" * (len(header) - 2))
    for m in sorted(ALL_COLS, key=lambda x: -fsi_pooled[x]):
        row = f"  {m:<12}"
        for t in TIERS:
            v = fsi[m][t]
            row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
        row += f"{fsi_pooled[m]:>12.4f}"
        marker = "  <== GRAD" if m == "grad" else ""
        A(row + marker)

    A("\n" + "-" * 110)
    A("  2. DTI — Discrimination-under-Tie Index  (mean normalized score gap on BLEU-tied model pairs)")
    A("     Higher = metric still separates systems that BLEU says are equal.")
    A("-" * 110)
    header = f"  {'Metric':<12}{'DTI':>12}"
    A(header)
    A("  " + "-" * (len(header) - 2))
    for m in sorted(ALL_COLS, key=lambda x: -(dti[x] or 0)):
        v = dti[m]
        marker = "  <== GRAD" if m == "grad" else ""
        A(f"  {m:<12}" + (f"{v:>12.4f}" if v is not None else f"{'--':>12}") + marker)

    A("\n" + "-" * 110)
    A("  3. PDC — Profile Diversity Capture  (same BLEU-ties, split by GRAD profile-class agreement)")
    A("     'delta' = diverse-subset gap minus uniform-subset gap. Higher = metric is picking up")
    A("     degradation SHAPE (via GRAD's own profile classification), not just BLEU-adjacent quality.")
    A("-" * 110)
    header = f"  {'Metric':<12}{'diverse(n)':>16}{'uniform(n)':>16}{'delta':>12}"
    A(header)
    A("  " + "-" * (len(header) - 2))
    for m in sorted(ALL_COLS, key=lambda x: -(pdc[x]["delta"] or -999)):
        d = pdc[m]
        dv = f"{d['diverse']:.4f}({d['n_diverse']})" if d["diverse"] is not None else "--"
        uv = f"{d['uniform']:.4f}({d['n_uniform']})" if d["uniform"] is not None else "--"
        dl = f"{d['delta']:.4f}" if d["delta"] is not None else "--"
        marker = "  <== GRAD" if m == "grad" else ""
        A(f"  {m:<12}{dv:>16}{uv:>16}{dl:>12}" + marker)

    A("\n" + "=" * 110)

    out_path = OUT_DIR / "criteria_report.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
