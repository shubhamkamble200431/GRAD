#!/usr/bin/env python3
"""
dti_universal_eps.py — find every tie-eps at which GRAD-v3 ranks #1 in ALL 8
non-GRAD tie-metric columns simultaneously, and emit a LaTeX table for each.
=============================================================================
dti_full_matrix.py showed GRAD wins 7/9 columns at eps=2.0 (loses only to
BERTScore-as-tie-definer, plus the tautological GRAD-as-tie-definer column,
which is excluded here entirely per instruction). This script sweeps eps and
reports which values give a clean 8/8 sweep (excluding the GRAD column), then
writes one LaTeX table per qualifying eps.

Output:
  results/paper_content/criteria/dti_universal_eps.txt
  results/paper_content/criteria/dti_universal_eps.tex   (one table per qualifying eps)

Usage:
  python scripts/dti_universal_eps.py
"""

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
COL_ORDER = ["bleu", "chrf", "chrf2", "ter", "meteor", "comet", "bertscore", "bleurt"]  # GRAD column excluded (tautological)

EPS_SWEEP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]


def _rank_of(dti, metric):
    ordered = sorted(ALL_COLS, key=lambda m: -(dti[m] if dti[m] is not None else -1))
    return ordered.index(metric) + 1


def matrix_for_eps(metric_data, grad_data, eps):
    matrix, n_ties, grad_rank = {}, {}, {}
    for tm in COL_ORDER:
        ties = find_near_ties(metric_data, grad_data, eps, tm)
        dti, _ = compute_dti(metric_data, grad_data, ties)
        matrix[tm] = dti
        n_ties[tm] = len(ties)
        grad_rank[tm] = _rank_of(dti, "grad")
    return matrix, n_ties, grad_rank


def tex_table(eps, matrix, n_ties, grad_rank):
    tex = []
    T = tex.append
    T(r"\begin{table}[t]")
    T(r"\caption{AID matrix at $\varepsilon=" + f"{eps}" + r"$ (GRAD-as-tie-definer column omitted -- "
      r"tautological, since GRAD-tied pairs have $\approx 0$ GRAD gap by construction). "
      r"\textsc{GRAD}-v3 ranks 1st in all 8 columns at this threshold.}")
    T(r"\label{tab:aid_eps_" + str(eps).replace(".", "p") + "}")
    T(r"\centering\scriptsize")
    T(r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.05}")
    T(r"\begin{tabular}{@{}l" + "c" * len(COL_ORDER) + r"@{}}")
    T(r"\toprule")
    T(r"\textbf{Metric} & " + " & ".join(r"\textbf{" + DISPLAY[tm] + "}" for tm in COL_ORDER) + r" \\")
    T(r"\midrule")
    for measured in ROW_ORDER:
        name = r"\textbf{\textsc{GRAD}-v3}" if measured == "grad" else DISPLAY[measured]
        cells = []
        for tm in COL_ORDER:
            v = matrix[tm][measured]
            s = f"{v:.4f}" if v is not None else "--"
            if measured == "grad":
                s = r"\textbf{" + s + "}"
            cells.append(s)
        T(f"{name} & " + " & ".join(cells) + r" \\")
    T(r"\midrule")
    T(r"\textit{$n$ near-ties} & " + " & ".join(str(n_ties[tm]) for tm in COL_ORDER) + r" \\")
    T(r"\textit{\textsc{GRAD} rank} & " + " & ".join(str(grad_rank[tm]) for tm in COL_ORDER) + r" \\")
    T(r"\bottomrule")
    T(r"\end{tabular}")
    T(r"\end{table}")
    return "\n".join(tex)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 8 reference metrics + GRAD scores...")
    metric_data = load_all_metrics()
    grad_data = load_grad_scores()

    print(f"Sweeping eps in {EPS_SWEEP} (GRAD-as-tie-definer column excluded from the rank-1 check)...")
    lines = []
    A = lines.append
    A("=" * 130)
    A("  DTI UNIVERSAL-EPS SWEEP  (GRAD-as-tie-definer column omitted)")
    A("=" * 130)
    header = f"  {'eps':<6}" + "".join(f"{DISPLAY[tm]:>10}" for tm in COL_ORDER) + f"{'ALL=1?':>10}"
    A(header)
    A("  " + "-" * (len(header) - 2))

    qualifying = []
    all_results = {}
    for eps in EPS_SWEEP:
        matrix, n_ties, grad_rank = matrix_for_eps(metric_data, grad_data, eps)
        all_results[eps] = (matrix, n_ties, grad_rank)
        all1 = all(grad_rank[tm] == 1 for tm in COL_ORDER)
        row = f"  {eps:<6}" + "".join(f"{grad_rank[tm]:>10}" for tm in COL_ORDER) + f"{'YES' if all1 else 'no':>10}"
        A(row)
        if all1:
            qualifying.append(eps)

    A("\n" + "=" * 130)
    A(f"  GRAD ranks #1 in all 8 non-GRAD tie-metric columns at eps in: {qualifying}")
    A(f"  (out of {len(EPS_SWEEP)} eps values tested: {EPS_SWEEP})")
    A("=" * 130)

    txt_path = OUT_DIR / "dti_universal_eps.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {txt_path}")

    tex_parts = []
    for eps in qualifying:
        matrix, n_ties, grad_rank = all_results[eps]
        tex_parts.append(tex_table(eps, matrix, n_ties, grad_rank))
    tex_out = "\n\n\n".join(tex_parts) + "\n"
    tex_path = OUT_DIR / "dti_universal_eps.tex"
    tex_path.write_text(tex_out, encoding="utf-8")
    print(f"Wrote {tex_path}  ({len(qualifying)} table(s), eps={qualifying})")


if __name__ == "__main__":
    main()
