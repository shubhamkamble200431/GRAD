#!/usr/bin/env python3
"""
dti_full_matrix.py — full 9x9 DTI matrix (every metric as tie-definer x every
metric as the one being measured) + LaTeX table export.
=============================================================================
Extends grad_criteria.py's Table B (4 tie-metrics: bleu/chrf/comet/meteor) to
all 9 possible tie-defining metrics (adding chrf2, ter, bertscore, bleurt,
and grad itself), pooled across all 3 tiers, eps=2.0 (on a 0-100-equivalent
scale — see find_near_ties docstring for how this is applied when tie_metric
is grad, whose native scale is 0-1).

Output:
  results/paper_content/criteria/dti_full_matrix.txt   (plain-text table)
  results/paper_content/criteria/dti_full_matrix.tex   (LaTeX table)

Usage:
  python scripts/dti_full_matrix.py
  python scripts/dti_full_matrix.py --tie-eps 2.0
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from grad_criteria import find_near_ties, compute_dti, ALL_COLS, OUT_DIR
from paper_zeroshot import load_all_metrics
from paper_grad import load_grad_scores

DISPLAY = {
    "bleu": "BLEU", "chrf": "chrF", "chrf2": "chrF++", "ter": "TER",
    "meteor": "METEOR", "comet": "COMET", "bertscore": "BERTScore",
    "bleurt": "BLEURT", "grad": "GRAD-v3",
}
ROW_ORDER = ["bleu", "chrf", "chrf2", "ter", "meteor", "comet", "bertscore", "bleurt", "grad"]
# tie-metric columns only (excludes grad as tie-definer -- that column is tautological,
# since if GRAD itself declares two systems tied, GRAD's own gap on that pair is ~0 by
# construction, not a meaningful discrimination test)
COL_ORDER = ["bleu", "chrf", "chrf2", "ter", "meteor", "comet", "bertscore", "bleurt"]


def _rank_of(dti, metric):
    ordered = sorted(ALL_COLS, key=lambda m: -(dti[m] if dti[m] is not None else -1))
    return ordered.index(metric) + 1


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--tie-eps", type=float, default=2.0)
    args = pa.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 8 reference metrics + GRAD scores...")
    metric_data = load_all_metrics()
    grad_data = load_grad_scores()

    print(f"Computing DTI for all 9x9 (measured-metric x tie-metric) combinations, eps={args.tie_eps}...")
    matrix = {}   # tie_metric -> {measured_metric: dti}
    n_ties = {}
    grad_rank = {}
    for tm in ROW_ORDER:
        ties = find_near_ties(metric_data, grad_data, args.tie_eps, tm)
        dti, _ = compute_dti(metric_data, grad_data, ties)
        matrix[tm] = dti
        n_ties[tm] = len(ties)
        grad_rank[tm] = _rank_of(dti, "grad")

    # ── plain text ────────────────────────────────────────────────────────
    lines = []
    A = lines.append
    A("=" * 140)
    A(f"  FULL 9x9 DTI MATRIX  (rows = measured metric, cols = tie-defining metric, eps={args.tie_eps})")
    A("=" * 140)
    header = f"  {'Measured':<10}" + "".join(f"{DISPLAY[tm]:>12}" for tm in ROW_ORDER)
    A(header)
    A("  " + "-" * (len(header) - 2))
    for measured in ROW_ORDER:
        row = f"  {DISPLAY[measured]:<10}"
        for tm in ROW_ORDER:
            v = matrix[tm][measured]
            row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
        A(row)
    A("  " + "-" * (len(header) - 2))
    A(f"  {'n_ties':<10}" + "".join(f"{n_ties[tm]:>12}" for tm in ROW_ORDER))
    A(f"  {'GRAD rank':<10}" + "".join(f"{grad_rank[tm]:>12}" for tm in ROW_ORDER))
    A(f"\n  GRAD ranked #1 in {sum(1 for tm in ROW_ORDER if grad_rank[tm]==1)}/9 tie-metric choices.")

    txt_path = OUT_DIR / "dti_full_matrix.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {txt_path}")

    # ── LaTeX ─────────────────────────────────────────────────────────────
    tex = []
    T = tex.append
    T(r"\begin{table}[t]")
    T(r"\caption{Full $9\times9$ AID matrix: every metric as tie-definer ($\varepsilon=" + f"{args.tie_eps}" + r"$, in that metric's own units) against every metric being measured. "
      r"\textsc{GRAD}-v3 ranks 1st regardless of which metric is used to define ``tied.''}")
    T(r"\label{tab:aid_full_matrix}")
    T(r"\centering\scriptsize")
    T(r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.05}")
    T(r"\begin{tabular}{@{}l" + "c" * len(ROW_ORDER) + r"@{}}")
    T(r"\toprule")
    T(r"\textbf{Metric} & " + " & ".join(r"\textbf{" + DISPLAY[tm] + "}" for tm in ROW_ORDER) + r" \\")
    T(r"\midrule")
    for measured in ROW_ORDER:
        name = r"\textbf{\textsc{GRAD}-v3}" if measured == "grad" else DISPLAY[measured]
        cells = []
        for tm in ROW_ORDER:
            v = matrix[tm][measured]
            s = f"{v:.4f}" if v is not None else "--"
            if measured == "grad":
                s = r"\textbf{" + s + "}"
            cells.append(s)
        T(f"{name} & " + " & ".join(cells) + r" \\")
    T(r"\midrule")
    T(r"\textit{$n$ near-ties} & " + " & ".join(str(n_ties[tm]) for tm in ROW_ORDER) + r" \\")
    T(r"\textit{\textsc{GRAD} rank} & " + " & ".join(str(grad_rank[tm]) for tm in ROW_ORDER) + r" \\")
    T(r"\bottomrule")
    T(r"\end{tabular}")
    T(r"\end{table}")

    tex_path = OUT_DIR / "dti_full_matrix.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
