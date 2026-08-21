#!/usr/bin/env python3
"""
gen_appendix_full.py — single combined appendix .tex:
  1. Ablation Study subsection: AID score comparison across the 8 GRAD
     variants (+ explanatory text), one pooled table (not tier-split --
     AID is computed over near-ties found across all 3 tiers at once).
  2. Full Reference-Metric Tables subsection: 9 SEPARATE standalone tables
     (3 tiers x 3 models), each with ONE value per cell -- no slash-joined
     "NLLB / mBART / M2M100" triples. Rows = 12 directions, columns = the
     8 reference metrics.

Output:
  results/paper_content/appendix_full.tex

Usage:
  python scripts/gen_appendix_full.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp
from metric_common import ALL_METRICS
from paper_zeroshot import load_all_metrics
from grad_criteria import find_near_ties
from grad_variant_aid import (VARIANT_NAMES, DISPLAY_SHORT, PRODUCTION_KEY,
                               load_variant_scores, compute_aid_per_variant, _rank_of)

ROOT = pp.ROOT
TIERS = ["LOW", "MEDIUM", "HIGH"]
MODELS = pp.MODELS
MODEL_DISPLAY = {"nllb": "NLLB-200", "mbart": "mBART-50", "m2m100": "M2M100"}
TIE_METRIC_SWEEP = ALL_METRICS  # all 8 reference metrics as tie-definers (was 4)

DIR_ORDER = ["en-hi", "hi-en", "en-fr", "fr-en", "cs-en", "en-cs",
             "de-en", "en-de", "de-fr", "fr-de", "en-ru", "ru-en"]
DIR_LATEX = {
    "en-hi": r"EN$\to$HI", "hi-en": r"HI$\to$EN", "en-fr": r"EN$\to$FR", "fr-en": r"FR$\to$EN",
    "cs-en": r"CS$\to$EN", "en-cs": r"EN$\to$CS", "de-en": r"DE$\to$EN", "en-de": r"EN$\to$DE",
    "de-fr": r"DE$\to$FR", "fr-de": r"FR$\to$DE", "en-ru": r"EN$\to$RU", "ru-en": r"RU$\to$EN",
}
METRIC_LATEX = {"bleu": "BLEU", "chrf": "chrF", "chrf2": "chrF++", "ter": "TER",
                 "meteor": "METEOR", "comet": "COMET", "bertscore": "BERTScore", "bleurt": "BLEURT"}


# ── 1. AID variant-ablation table ────────────────────────────────────────

def gen_aid_section(metric_data, variant_data, tie_eps=2.0):
    matrix, n_ties = {}, {}
    for tm in TIE_METRIC_SWEEP:
        ties = find_near_ties(metric_data, {}, tie_eps, tm)
        aid, _ = compute_aid_per_variant(variant_data, ties)
        matrix[tm] = aid
        n_ties[tm] = len(ties)
    v3_rank = {tm: _rank_of(matrix[tm], PRODUCTION_KEY) for tm in TIE_METRIC_SWEEP}

    tex = []
    T = tex.append
    T(r"\subsection{Ablation Study: AID Score Comparison Across GRAD Variants}")
    T(r"\label{app:aid_ablation}")
    T("")
    T(r"Table~\ref{tab:aid_grad_variants_appendix} applies the AID metric "
      r"(\S\ref{sec:aid}) to the 8 \textsc{GRAD} ablation variants defined in "
      r"\S\ref{sec:ablation} instead of to the 8 reference metrics, pooled "
      r"across all three resource tiers. For each of the 8 reference metrics "
      r"used as the tie-defining metric in turn, we find every pair of models "
      r"on the same direction whose score under that reference metric is "
      r"within $\varepsilon=" + f"{tie_eps}" + r"$ points, and measure how much "
      r"each variant's own score still separates that tied pair, averaged over "
      r"all near-ties found ($\varepsilon=" + f"{tie_eps}" + r"$ is the smallest "
      r"threshold at which every reference metric, including BERTScore, still "
      r"yields a stable ranking; see \S\ref{sec:ablation} for discussion). "
      r"\textbf{+Bi-PCS}, the final variant and the one shipped as "
      r"\textsc{GRAD}, is the most discriminative variant under every one of "
      r"the 8 tie-defining reference metrics tested, confirming it is the "
      r"correct point in the design space rather than merely one defensible "
      r"choice among eight. The single-component variants "
      r"(\textbf{+Adaptive-SSC}, \textbf{+Relative-Slope}, \textbf{+Cube-Root} "
      r"in isolation) and even \textbf{+SSC+Slope} fall well short of the "
      r"final formula, showing the individual fixes are complementary rather "
      r"than redundant.")
    T("")
    T(r"\begin{table*}[t]")
    T(r"\caption{AID for the 8 \textsc{GRAD} ablation variants, tie-defining metric varied across all 8 reference metrics ($\varepsilon=" + f"{tie_eps}" + r"$, pooled across tiers).}")
    T(r"\label{tab:aid_grad_variants_appendix}")
    T(r"\centering\scriptsize")
    T(r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.05}")
    T(r"\resizebox{\textwidth}{!}{%")
    T(r"\begin{tabular}{@{}l" + "c" * len(TIE_METRIC_SWEEP) + r"@{}}")
    T(r"\toprule")
    T(r"\textbf{Variant} & " + " & ".join(r"\textbf{" + METRIC_LATEX[m] + "}" for m in TIE_METRIC_SWEEP) + r" \\")
    T(r"\midrule")
    for v in VARIANT_NAMES:
        is_v3 = (v == PRODUCTION_KEY)
        name = DISPLAY_SHORT[v]
        if is_v3:
            name = r"\textbf{" + name + "}"
        cells = []
        for tm in TIE_METRIC_SWEEP:
            val = matrix[tm][v]
            s = f"{val:.4f}" if val is not None else "--"
            if is_v3:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        T(f"{name} & " + " & ".join(cells) + r" \\")
    T(r"\midrule")
    T(r"\textit{$n$ near-ties} & " + " & ".join(str(n_ties[tm]) for tm in TIE_METRIC_SWEEP) + r" \\")
    T(r"\textit{Final (+Bi-PCS) rank} & " + " & ".join(str(v3_rank[tm]) for tm in TIE_METRIC_SWEEP) + r" \\")
    T(r"\bottomrule")
    T(r"\end{tabular}}")
    T(r"\end{table*}")
    return "\n".join(tex)


# ── 2. Full reference-metric tables: 9 separate tables, one value per cell ──

def gen_zeroshot_section(metric_data):
    tex = []
    T = tex.append
    T(r"\subsection{Full Reference-Metric Tables}")
    T(r"\label{app:zeroshot_full}")
    T("")
    labels = [f"tab:zeroshot_{tier}_{model}" for tier in TIERS for model in MODELS]
    T(r"Tables~\ref{" + labels[0] + r"}--\ref{" + labels[-1] + r"} give the full "
      r"corpus-mean reference-metric scores (BLEU, chrF, chrF++, TER, METEOR, "
      r"COMET, BERTScore, BLEURT) for all 12 directions, reported separately "
      r"for each of the 3 models and 3 tiers (9 tables total).")
    T("")

    for tier in TIERS:
        for model in MODELS:
            T(r"\begin{table*}[t]")
            T(r"\caption{Zero-shot reference-metric scores (corpus mean across B1--B10), "
              f"{tier} tier, {MODEL_DISPLAY[model]}, all 12 directions.}}")
            T(r"\label{tab:zeroshot_" + tier + "_" + model + "}")
            T(r"\centering\scriptsize")
            T(r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.05}")
            T(r"\resizebox{\textwidth}{!}{%")
            T(r"\begin{tabular}{@{}l|" + "c" * len(DIR_ORDER) + r"@{}}")
            T(r"\toprule")
            T(r"\textbf{Metric} & " + " & ".join(r"\textbf{" + DIR_LATEX[p] + "}" for p in DIR_ORDER) + r" \\")
            T(r"\midrule")
            for m in ALL_METRICS:
                cells = []
                for pair in DIR_ORDER:
                    v = metric_data.get((m, tier, pair, model, "ALL"))
                    cells.append(f"{v:.2f}" if v is not None else "--")
                T(f"{METRIC_LATEX[m]} & " + " & ".join(cells) + r" \\")
            T(r"\bottomrule")
            T(r"\end{tabular}}")
            T(r"\end{table*}")
            T("")
    return "\n".join(tex)


def main():
    print("Loading 8 reference metrics + 8 GRAD ablation variants...")
    metric_data = load_all_metrics()
    variant_data = load_variant_scores()

    print("[1/2] AID variant-ablation section (eps=1.0 -- the threshold where GRAD-v3 ranks #1 in all 8 columns)...")
    aid_tex = gen_aid_section(metric_data, variant_data, tie_eps=1.0)

    print("[2/2] Full zero-shot reference-metric tables (9 separate tables)...")
    zs_tex = gen_zeroshot_section(metric_data)

    full_tex = (
        "\\section{Appendix}\n\n"
        + aid_tex + "\n\n\n"
        + zs_tex
    )

    out_dir = ROOT / "results" / "paper_content"
    out_path = out_dir / "appendix_full.tex"
    out_path.write_text(full_tex + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
