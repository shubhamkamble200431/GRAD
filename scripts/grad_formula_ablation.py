#!/usr/bin/env python3
"""
grad_formula_ablation.py — aggregation-formula ablations on GRAD-v3
=====================================================================
Unlike scripts/grad_ablation.py (which changes how G(c,k) itself is built —
SSC raw vs adaptive, absolute vs relative slope, etc. — and therefore
requires recomputing from raw hyp/ref TSVs), the 4 ablations here only
change how the ALREADY-COMPUTED 10 G(c,k) bucket values are aggregated into
one scalar. They're read straight out of the existing
results/GRAD_RESULTS/grad_scores/{tier}/{pair}.txt reports (via
paper_grad.load_grad_scores), so this script is cheap/instant — no raw
prediction re-scoring.

Variants:
  base        GRAD-v3 baseline: (PM_p2 x PCS x Floor)^(1/3), PCS on B1-B6/B5-B10
  pm-p1       PM power-mean exponent p=1 (arithmetic mean) instead of p=2
  pm-pinf     PM power-mean exponent p=inf (= min of active buckets)
  floor-avg2  Floor = mean of the 2 worst buckets, instead of the single worst
  floor-p10   Floor = 10th-percentile bucket value, instead of the single worst
  harmonic    Combine PM/PCS/Floor via harmonic mean instead of geometric mean
  pcs-3way    PCS slopes on a 3-way split (early/mid/late thirds) instead of
              the 2-way B1-B6/B5-B10 split

IMPORTANT CAVEAT (see printed note + report footer): none of these 6 ablations
touch G(c,k) itself, so PMS — which is computed on the raw G(c,k) bucket
trajectory (see paper_pms.bucket_series, metric="grad") — is IDENTICAL across
all of them by construction. PMS cannot distinguish these variants; it is
reported anyway for completeness, and the report instead highlights the
statistics that DO vary: final score, dynamic range, top-gap, and Spearman
rank correlation vs the baseline.

Output: results/paper_content/formula_ablation/

Usage:
  python scripts/grad_formula_ablation.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp
from paper_grad import load_grad_scores
from paper_zeroshot import PAIR_ORDER

ROOT    = pp.ROOT
TIERS   = ["LOW", "MEDIUM", "HIGH"]
MODELS  = pp.MODELS
OUT_DIR = ROOT / "results" / "paper_content" / "formula_ablation"

GAMMA     = 4.0
EPS       = 1e-9
EPS_FLOOR = 1e-3

VARIANT_NAMES = ["base", "pm-p1", "pm-pinf", "floor-avg2", "floor-p10", "harmonic", "pcs-3way"]


# ── PM (power mean) ────────────────────────────────────────────────────────

def _pm(active, p):
    if p == float("inf"):
        return float(min(active))
    return float((np.mean([v ** p for v in active])) ** (1.0 / p))


# ── PCS (profile consistency score) ────────────────────────────────────────

def _pcs_2way(g):
    """Baseline: relative slopes on B1-B6 / B5-B10 (matches calculate_grad_v3._dsp_pcs)."""
    be_r = float(np.polyfit([1, 2, 3, 4, 5, 6], g[:6], 1)[0])
    bl_r = float(np.polyfit([5, 6, 7, 8, 9, 10], g[4:], 1)[0])
    be = float(np.clip(be_r / (float(np.mean(g[:6])) + EPS), -1, 1))
    bl = float(np.clip(bl_r / (float(np.mean(g[4:])) + EPS), -1, 1))
    return np.exp(-GAMMA * abs(be)) * np.exp(-GAMMA * abs(bl))


def _pcs_3way(g):
    """Ablation: relative slopes on early(B1-B3) / mid(B4-B7) / late(B8-B10) thirds."""
    segs = [(list(range(1, 4)), g[0:3]), (list(range(4, 8)), g[3:7]), (list(range(8, 11)), g[7:10])]
    slopes = []
    for xs, ys in segs:
        s_r = float(np.polyfit(xs, ys, 1)[0])
        s = float(np.clip(s_r / (float(np.mean(ys)) + EPS), -1, 1))
        slopes.append(s)
    val = 1.0
    for s in slopes:
        val *= np.exp(-GAMMA * abs(s))
    return float(val)


# ── Floor ───────────────────────────────────────────────────────────────────

def _floor(active, kind):
    a = sorted(active)
    if kind == "worst1":
        return max(a[0], EPS_FLOOR)
    if kind == "avg2":
        k = min(2, len(a))
        return max(float(np.mean(a[:k])), EPS_FLOOR)
    if kind == "p10":
        return max(float(np.percentile(a, 10)), EPS_FLOOR)
    raise ValueError(kind)


# ── Aggregation ───────────────────────────────────────────────────────────

def _agg(pm, pcs, floor, kind):
    if kind == "geometric":
        return (pm * pcs * floor) ** (1.0 / 3.0)
    if kind == "harmonic":
        d = 1.0 / (pm + EPS) + 1.0 / (pcs + EPS) + 1.0 / (floor + EPS)
        return 3.0 / d
    raise ValueError(kind)


def score_variant(g, variant):
    active = [v for v in g if v > 0]
    if not active:
        return 0.0
    pm_p       = {"pm-p1": 1, "pm-pinf": float("inf")}.get(variant, 2)
    floor_kind = {"floor-avg2": "avg2", "floor-p10": "p10"}.get(variant, "worst1")
    agg_kind   = "harmonic" if variant == "harmonic" else "geometric"
    pcs_fn     = _pcs_3way if variant == "pcs-3way" else _pcs_2way

    pm    = _pm(active, pm_p)
    pcs   = pcs_fn(g)
    floor = _floor(active, floor_kind)
    return _agg(pm, pcs, floor, agg_kind)


def _rank_dict(scores):
    return {s: i + 1 for i, s in enumerate(sorted(scores, key=scores.get, reverse=True))}


def _spearman(x, y):
    n = len(x)
    if n < 2:
        return 0.0
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    d2 = float(np.sum((rx - ry) ** 2))
    return 1.0 - 6.0 * d2 / (n * (n ** 2 - 1))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_grad_scores()  # (tier, pair) -> {model: {..., g: [10]}}

    # scores[(tier, pair, variant)] = {model: score}
    scores = {}
    for (tier, pair), model_data in data.items():
        for variant in VARIANT_NAMES:
            d = {}
            for model, info in model_data.items():
                g = info.get("g", [])
                if len(g) != 10:
                    continue
                d[model] = score_variant(g, variant)
            scores[(tier, pair, variant)] = d

    lines = []
    A = lines.append
    A("=" * 200)
    A("  GRAD FORMULA ABLATION — aggregation-level variants (G(c,k) unchanged)")
    A("=" * 200)
    A("")
    A("  NOTE: pm-p1/pm-pinf/floor-avg2/floor-p10/harmonic/pcs-3way only change how the")
    A("  already-computed 10 G(c,k) bucket values are combined into 1 scalar. PMS is")
    A("  computed on G(c,k) itself (see paper_pms.py), so it is IDENTICAL across all 7")
    A("  variants by construction — reported once below, not per-variant.")
    A("")

    for tier in TIERS:
        A(f"\n[{tier}]")
        A("=" * 200)

        # TABLE A — final scores per variant
        A("  TABLE A — GRAD SCORE PER VARIANT  (cell = nllb/mbart/m2m100)")
        header = f"  {'Pair':<9}" + "".join(f"{v:>24}" for v in VARIANT_NAMES)
        A(header)
        A("  " + "-" * (len(header) - 2))
        for pair in PAIR_ORDER:
            row = f"  {pair:<9}"
            for variant in VARIANT_NAMES:
                d = scores.get((tier, pair, variant), {})
                vals = [d.get(m) for m in MODELS]
                cell = "/".join(f"{v:.4f}" if v is not None else "--" for v in vals)
                row += f"{cell:>24}"
            A(row)
        A("")

        # TABLE B — diagnostics that DO vary: dynamic range, top-gap, rank corr vs base
        A("  TABLE B — DIAGNOSTICS vs BASE  (pooled across all pairs x models per tier)")
        A(f"  {'Variant':<14}{'DynRange':>12}{'MeanTopGap':>13}{'SpearmanRho_vs_base':>22}")
        A("  " + "-" * 60)
        base_flat = {(pair, m): scores[(tier, pair, "base")].get(m)
                     for pair in PAIR_ORDER for m in MODELS
                     if scores.get((tier, pair, "base"), {}).get(m) is not None}
        for variant in VARIANT_NAMES:
            flat = {(pair, m): scores[(tier, pair, variant)].get(m)
                    for pair in PAIR_ORDER for m in MODELS
                    if scores.get((tier, pair, variant), {}).get(m) is not None}
            vals = list(flat.values())
            dyn = max(vals) - min(vals) if vals else 0.0
            gaps = []
            for pair in PAIR_ORDER:
                d = scores.get((tier, pair, variant), {})
                v = sorted([d[m] for m in MODELS if m in d], reverse=True)
                if len(v) >= 2:
                    gaps.append(v[0] - v[1])
            mean_gap = float(np.mean(gaps)) if gaps else 0.0
            common_keys = [k for k in base_flat if k in flat]
            rho = _spearman([base_flat[k] for k in common_keys],
                             [flat[k] for k in common_keys]) if common_keys else 1.0
            A(f"  {variant:<14}{dyn:>12.4f}{mean_gap:>13.4f}{rho:>22.4f}")
        A("")

    # PMS reference (identical across variants — computed once from G(c,k))
    A("\n" + "=" * 200)
    A("  PMS ON grad G(c,k) — for reference (identical for every variant above)")
    A("=" * 200)
    for tier in TIERS:
        A(f"\n[{tier}]")
        header = f"  {'Pair':<9}{'nllb':>10}{'mbart':>10}{'m2m100':>10}"
        A(header)
        A("  " + "-" * (len(header) - 2))
        for pair in PAIR_ORDER:
            model_data = data.get((tier, pair), {})
            row = f"  {pair:<9}"
            for model in MODELS:
                info = model_data.get(model)
                g = info.get("g", []) if info else []
                v = pp.pms(g) if len(g) == 10 else None
                row += f"{v:>10.3f}" if v is not None else f"{'--':>10}"
            A(row)

    out_path = OUT_DIR / "formula_ablation_report.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
