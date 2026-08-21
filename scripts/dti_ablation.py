#!/usr/bin/env python3
"""
dti_ablation.py — full sensitivity sweep of DTI (Discrimination-under-Tie Index)
====================================================================================
DTI (see grad_criteria.py) has two free choices baked in: which metric defines
a "tie" (--tie-metric, default BLEU) and how close counts as tied (--tie-eps,
default eps 1.0/2.0 BLEU points). This script sweeps both, plus a per-tier
breakdown, to check whether GRAD's #1 DTI ranking (grad_criteria.py) is a
robust effect or an artifact of one arbitrary threshold/reference-metric
choice.

1. TABLE A — eps sweep (tie_metric=bleu, eps in {0.5,1.0,1.5,2.0,2.5,3.0,4.0,5.0})
   rows = metric, cols = eps, cell = DTI value; last row = GRAD's rank at that eps.
2. TABLE B — tie-metric sweep (eps=2.0, tie_metric in {bleu,chrf,comet,meteor})
   rows = metric, cols = tie_metric, cell = DTI value; last row = GRAD's rank.
3. TABLE C — per-tier DTI (tie_metric=bleu, eps=2.0): LOW / MEDIUM / HIGH separately,
   since grad_criteria.py only reports pooled-across-tiers DTI.

Output: results/paper_content/criteria/dti_ablation_report.txt

Usage:
  python scripts/dti_ablation.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from grad_criteria import (ALL_COLS, TIERS, MODELS, PAIR_ORDER, OUT_DIR,
                            find_near_ties, compute_dti, _score, _scale)
from paper_zeroshot import load_all_metrics
from paper_grad import load_grad_scores

EPS_SWEEP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
TIE_METRIC_SWEEP = ["bleu", "chrf", "comet", "meteor"]


def _rank_of(dti, metric):
    ordered = sorted(ALL_COLS, key=lambda m: -(dti[m] if dti[m] is not None else -1))
    return ordered.index(metric) + 1


def dti_for_tier(metric_data, grad_data, ties, tier):
    tier_ties = [t for t in ties if t[0] == tier]
    return compute_dti(metric_data, grad_data, tier_ties)[0], len(tier_ties)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 8 reference metrics + GRAD scores...")
    metric_data = load_all_metrics()
    grad_data = load_grad_scores()

    lines = []
    A = lines.append
    A("=" * 130)
    A("  DTI ABLATION — sensitivity of Discrimination-under-Tie Index to tie-eps / tie-metric / tier")
    A("=" * 130)

    # ── TABLE A: eps sweep ──────────────────────────────────────────────────
    print("[1/3] eps sweep (tie_metric=bleu)...")
    A("\n" + "-" * 130)
    A("  TABLE A — DTI vs tie-eps  (tie_metric=bleu)")
    A("-" * 130)
    header = f"  {'Metric':<12}" + "".join(f"{f'eps={e}':>12}" for e in EPS_SWEEP)
    A(header)
    A("  " + "-" * (len(header) - 2))
    eps_dti = {}
    eps_n = {}
    for eps in EPS_SWEEP:
        ties = find_near_ties(metric_data, grad_data, eps, "bleu")
        eps_dti[eps], _ = compute_dti(metric_data, grad_data, ties)
        eps_n[eps] = len(ties)
    for m in ALL_COLS:
        row = f"  {m:<12}"
        for eps in EPS_SWEEP:
            v = eps_dti[eps][m]
            row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
        marker = "  <== GRAD" if m == "grad" else ""
        A(row + marker)
    A("  " + "-" * (len(header) - 2))
    A(f"  {'n_ties':<12}" + "".join(f"{eps_n[e]:>12}" for e in EPS_SWEEP))
    A(f"  {'GRAD rank':<12}" + "".join(f"{_rank_of(eps_dti[e], 'grad'):>12}" for e in EPS_SWEEP))

    # ── TABLE B: tie-metric sweep ────────────────────────────────────────────
    print("[2/3] tie-metric sweep (eps=2.0)...")
    A("\n" + "-" * 130)
    A("  TABLE B — DTI vs tie-defining metric  (eps=2.0)")
    A("-" * 130)
    header = f"  {'Metric':<12}" + "".join(f"{tm:>12}" for tm in TIE_METRIC_SWEEP)
    A(header)
    A("  " + "-" * (len(header) - 2))
    tm_dti = {}
    tm_n = {}
    for tm in TIE_METRIC_SWEEP:
        ties = find_near_ties(metric_data, grad_data, 2.0, tm)
        tm_dti[tm], _ = compute_dti(metric_data, grad_data, ties)
        tm_n[tm] = len(ties)
    for m in ALL_COLS:
        row = f"  {m:<12}"
        for tm in TIE_METRIC_SWEEP:
            v = tm_dti[tm][m]
            row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
        marker = "  <== GRAD" if m == "grad" else ""
        A(row + marker)
    A("  " + "-" * (len(header) - 2))
    A(f"  {'n_ties':<12}" + "".join(f"{tm_n[tm]:>12}" for tm in TIE_METRIC_SWEEP))
    A(f"  {'GRAD rank':<12}" + "".join(f"{_rank_of(tm_dti[tm], 'grad'):>12}" for tm in TIE_METRIC_SWEEP))

    # ── TABLE C: per-tier breakdown ──────────────────────────────────────────
    print("[3/3] per-tier breakdown (tie_metric=bleu, eps=2.0)...")
    A("\n" + "-" * 130)
    A("  TABLE C — DTI per tier  (tie_metric=bleu, eps=2.0)")
    A("-" * 130)
    all_ties = find_near_ties(metric_data, grad_data, 2.0, "bleu")
    header = f"  {'Metric':<12}" + "".join(f"{t:>12}" for t in TIERS)
    A(header)
    A("  " + "-" * (len(header) - 2))
    tier_dti = {}
    tier_n = {}
    for tier in TIERS:
        tier_dti[tier], tier_n[tier] = dti_for_tier(metric_data, grad_data, all_ties, tier)
    for m in ALL_COLS:
        row = f"  {m:<12}"
        for tier in TIERS:
            v = tier_dti[tier][m]
            row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
        marker = "  <== GRAD" if m == "grad" else ""
        A(row + marker)
    A("  " + "-" * (len(header) - 2))
    A(f"  {'n_ties':<12}" + "".join(f"{tier_n[t]:>12}" for t in TIERS))
    A(f"  {'GRAD rank':<12}" + "".join(f"{_rank_of(tier_dti[t], 'grad'):>12}" for t in TIERS))

    A("\n" + "=" * 130)
    n_configs = len(EPS_SWEEP) + len(TIE_METRIC_SWEEP) + len(TIERS)
    n_grad_first = (sum(1 for e in EPS_SWEEP if _rank_of(eps_dti[e], "grad") == 1)
                     + sum(1 for tm in TIE_METRIC_SWEEP if _rank_of(tm_dti[tm], "grad") == 1)
                     + sum(1 for t in TIERS if _rank_of(tier_dti[t], "grad") == 1))
    A(f"  SUMMARY: GRAD ranked #1 in {n_grad_first}/{n_configs} configurations across all three sweeps.")
    A("=" * 130)

    out_path = OUT_DIR / "dti_ablation_report.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
