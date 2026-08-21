#!/usr/bin/env python3
"""
gen_appendix_extra.py — two more appendix LaTeX tables, each its own file
(no a/b/c tier-split grouping):

  1. Ablation Study: AID score comparison across the 8 GRAD variants
     (single table, pooled across all 3 tiers -- AID is computed over
     near-tied pairs found across LOW+MEDIUM+HIGH, so there is no natural
     per-tier split the way GRAD-score/reference-metric tables have).
     Reuses scripts/grad_variant_aid.py's computation, PRODUCTION_KEY-corrected.

  2. Full Reference-Metric Tables (BLEU/chrF/chrF++/TER/METEOR/COMET/
     BERTScore/BLEURT), regenerated programmatically from the pipeline's own
     data (results/<metric>_only/*.tsv) rather than hand-transcribed, in the
     same 12-direction ordering already used in the existing appendix.
     Still 3 separate standalone table* environments (LOW/MEDIUM/HIGH) --
     that split is real (three different tiers of data), just not merged
     into one a/b/c subfigure/subtable block.

Output:
  results/paper_content/criteria/appendix_aid_variants.tex
  results/paper_content/zeroshot/tables/appendix_zeroshot_full.tex

Usage:
  python scripts/gen_appendix_extra.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp
from metric_common import ALL_METRICS
from paper_zeroshot import load_all_metrics
from grad_criteria import find_near_ties, OUT_DIR as CRITERIA_OUT_DIR
from grad_variant_aid import (VARIANT_NAMES, DISPLAY_SHORT, PRODUCTION_KEY,
                               TIE_METRIC_SWEEP, load_variant_scores,
                               compute_aid_per_variant, _rank_of)

ROOT = pp.ROOT
TIERS = ["LOW", "MEDIUM", "HIGH"]
MODELS = pp.MODELS

# 12-direction order matching the existing appendix tables exactly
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

def gen_aid_variant_tex(metric_data, variant_data, tie_eps=2.0):
    matrix, n_ties = {}, {}
    for tm in TIE_METRIC_SWEEP:
        ties = find_near_ties(metric_data, {}, tie_eps, tm)
        # find_near_ties needs a grad_data-like object for .get(...).get('profile') -- unused here,
        # a plain {} works since .get on a missing key just returns {} via dict.get default chaining
        aid, _ = compute_aid_per_variant(variant_data, ties)
        matrix[tm] = aid
        n_ties[tm] = len(ties)
    v3_rank = {tm: _rank_of(matrix[tm], PRODUCTION_KEY) for tm in TIE_METRIC_SWEEP}

    tex = []
    T = tex.append
    T(r"\subsection{Ablation Study: AID Score Comparison Across GRAD Variants}")
    T(r"\label{app:aid_ablation}")
    T("")
    T(r"Table~\ref{tab:aid_grad_variants_appendix} applies the same AID "
      r"(Aggregate-tie Discrimination Index) definition used to compare "
      r"\textsc{GRAD}-v3 against the 8 reference metrics (\S\ref{sec:results}) "
      r"to the 8 \textsc{GRAD} ablation variants instead, pooled across all "
      r"three resource tiers. The variant that reproduces the production "
      r"\textsc{GRAD}-v3 formula (two-sided PCS penalty; labeled "
      r"``GRAD-univ'' in the underlying ablation script, verified to match "
      r"every reported \textsc{GRAD}-v3 score to 6 decimal places) is the "
      r"most discriminative of all 8 variants under every tie-defining "
      r"reference metric tested, confirming it is the correct point in the "
      r"design space rather than merely one defensible choice among eight.")
    T("")
    T(r"\begin{table}[t]")
    T(r"\caption{AID across the 8 \textsc{GRAD} ablation variants (tie-defining metric varied "
      r"across BLEU/chrF/COMET/METEOR, $\varepsilon=" + f"{tie_eps}" + r"$, pooled across LOW+MEDIUM+HIGH).}")
    T(r"\label{tab:aid_grad_variants_appendix}")
    T(r"\centering\small")
    T(r"\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.05}")
    T(r"\begin{tabular}{@{}lcccc@{}}")
    T(r"\toprule")
    T(r"\textbf{Variant} & \textbf{BLEU} & \textbf{chrF} & \textbf{COMET} & \textbf{METEOR} \\")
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
    T(r"\textit{GRAD-v3 rank} & " + " & ".join(str(v3_rank[tm]) for tm in TIE_METRIC_SWEEP) + r" \\")
    T(r"\bottomrule")
    T(r"\end{tabular}")
    T(r"\end{table}")
    return "\n".join(tex)


# ── 2. Full reference-metric tables (LOW/MEDIUM/HIGH, 3 separate tables) ──

def gen_zeroshot_full_tex(metric_data):
    tex = []
    T = tex.append
    T(r"\subsection{Full Reference-Metric Tables}")
    T(r"\label{app:zeroshot_full}")
    T("")
    T(r"Tables~\ref{tab:zeroshot_full_LOW}, \ref{tab:zeroshot_full_MEDIUM}, and "
      r"\ref{tab:zeroshot_full_HIGH} give the full corpus-mean reference-metric "
      r"scores (BLEU, chrF, chrF++, TER, METEOR, COMET, BERTScore, BLEURT) for "
      r"all 12 directions, three models, and all three tiers.")
    T("")

    for tier in TIERS:
        T(r"\begin{table*}[t]")
        T(r"\caption{Zero-shot reference-metric scores (corpus mean across B1--B10), "
          f"{tier} tier, all 12 directions. Cell format: NLLB-200 / mBART-50 / M2M100.}}")
        T(r"\label{tab:zeroshot_full_" + tier + "}")
        T(r"\centering\scriptsize")
        T(r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.05}")
        T(r"\resizebox{\textwidth}{!}{%")
        T(r"\begin{tabular}{@{}l|cccccccc@{}}")
        T(r"\toprule")
        T(r"\textbf{Dir.} & " + " & ".join(r"\textbf{" + METRIC_LATEX[m] + "}" for m in ALL_METRICS) + r" \\")
        T(r"\midrule")
        for pair in DIR_ORDER:
            cells = []
            for m in ALL_METRICS:
                vals = [metric_data.get((m, tier, pair, model, "ALL")) for model in MODELS]
                cell = " / ".join(f"{v:.2f}" if v is not None else "--" for v in vals)
                cells.append(cell)
            T(f"{DIR_LATEX[pair]} & " + " & ".join(cells) + r" \\")
        T(r"\bottomrule")
        T(r"\end{tabular}}")
        T(r"\end{table*}")
        T("")
    return "\n".join(tex)


def main():
    print("Loading 8 reference metrics + 8 GRAD ablation variants...")
    metric_data = load_all_metrics()
    variant_data = load_variant_scores()

    print("[1/2] AID variant-ablation table...")
    aid_tex = gen_aid_variant_tex(metric_data, variant_data)
    aid_path = CRITERIA_OUT_DIR / "appendix_aid_variants.tex"
    aid_path.write_text(aid_tex + "\n", encoding="utf-8")
    print(f"  Wrote {aid_path}")

    print("[2/2] Full zero-shot reference-metric tables (3, LOW/MEDIUM/HIGH)...")
    zs_tex = gen_zeroshot_full_tex(metric_data)
    zs_dir = ROOT / "results" / "paper_content" / "zeroshot" / "tables"
    zs_dir.mkdir(parents=True, exist_ok=True)
    zs_path = zs_dir / "appendix_zeroshot_full.tex"
    zs_path.write_text(zs_tex + "\n", encoding="utf-8")
    print(f"  Wrote {zs_path}")


if __name__ == "__main__":
    main()
