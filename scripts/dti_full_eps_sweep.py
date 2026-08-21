#!/usr/bin/env python3
"""
dti_full_eps_sweep.py — AID for every metric, with every metric taking a
turn as the tie-defining reference R, swept across eps = 0.5 .. 5.0.
=============================================================================
Combines grad_criteria.py's headline AID computation with dti_ablation.py's
eps sweep, but repeats the eps sweep once per R in ALL_COLS (all 9: the 8
reference metrics + GRAD) instead of just R=BLEU. One section per R metric,
each a (measured metric x eps) table, pooled across LOW+MEDIUM+HIGH.

Output: results/paper_content/criteria/dti_full_eps_sweep.txt

Usage:
  python scripts/dti_full_eps_sweep.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from grad_criteria import find_near_ties, compute_dti, ALL_COLS, OUT_DIR
from paper_zeroshot import load_all_metrics
from paper_grad import load_grad_scores

EPS_SWEEP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
DISPLAY = {"bleu": "BLEU", "chrf": "chrF", "chrf2": "chrF++", "ter": "TER",
           "meteor": "METEOR", "comet": "COMET", "bertscore": "BERTScore",
           "bleurt": "BLEURT", "grad": "GRAD-v3"}


def _rank_of(dti, metric):
    ordered = sorted(ALL_COLS, key=lambda m: -(dti[m] if dti[m] is not None else -1))
    return ordered.index(metric) + 1


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 8 reference metrics + GRAD scores...")
    metric_data = load_all_metrics()
    grad_data = load_grad_scores()

    lines = []
    A = lines.append
    A("=" * 150)
    A("  FULL AID EPS SWEEP  —  every metric as tie-defining reference R, eps = 0.5 .. 5.0")
    A("  Cell = AID(measured metric), pooled across LOW+MEDIUM+HIGH. 'grad rank' row = GRAD-v3's rank of 9.")
    A("=" * 150)

    overall_grad_firsts = 0
    overall_configs = 0

    for R in ALL_COLS:
        A(f"\n{'='*150}")
        A(f"  R = {DISPLAY[R]}  (tie-defining metric)")
        A("=" * 150)

        eps_dti, eps_n = {}, {}
        for eps in EPS_SWEEP:
            ties = find_near_ties(metric_data, grad_data, eps, R)
            dti, _ = compute_dti(metric_data, grad_data, ties)
            eps_dti[eps] = dti
            eps_n[eps] = len(ties)

        header = f"  {'Metric':<12}" + "".join(f"{f'eps={e}':>11}" for e in EPS_SWEEP)
        A(header)
        A("  " + "-" * (len(header) - 2))
        for m in ALL_COLS:
            row = f"  {DISPLAY[m]:<12}"
            for eps in EPS_SWEEP:
                v = eps_dti[eps][m]
                row += f"{v:>11.4f}" if v is not None else f"{'--':>11}"
            marker = "  <== GRAD" if m == "grad" else ""
            A(row + marker)
        A("  " + "-" * (len(header) - 2))
        A(f"  {'n_ties':<12}" + "".join(f"{eps_n[e]:>11}" for e in EPS_SWEEP))
        grad_ranks = {e: _rank_of(eps_dti[e], "grad") for e in EPS_SWEEP}
        A(f"  {'GRAD rank':<12}" + "".join(f"{grad_ranks[e]:>11}" for e in EPS_SWEEP))

        firsts = sum(1 for e in EPS_SWEEP if grad_ranks[e] == 1)
        overall_grad_firsts += firsts
        overall_configs += len(EPS_SWEEP)
        A(f"\n  GRAD-v3 ranked #1 in {firsts}/{len(EPS_SWEEP)} eps values under R={DISPLAY[R]}.")

    A(f"\n{'='*150}")
    A(f"  GRAND TOTAL: GRAD-v3 ranked #1 in {overall_grad_firsts}/{overall_configs} "
      f"(R metric x eps) configurations across the full sweep.")
    A("=" * 150)

    out_path = OUT_DIR / "dti_full_eps_sweep.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
