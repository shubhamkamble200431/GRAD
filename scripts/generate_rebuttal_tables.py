#!/usr/bin/env python3
"""
generate_rebuttal_tables.py — result tables mapped to each reviewer comment
==============================================================================
Pure reporting script — reads already-computed results only (plus one
external comparison against the pre-rebuttal 5-bucket GRAD repo for the
HYmi hyperparameter-sensitivity comment). Produces one text file with a
table for every reviewer comment that needs quantitative support, in the
same order as the drafted rebuttal responses, so each table can be dropped
straight into the corresponding answer.

  Final summary    One row per (tier, pair): best model, GRAD-v3, profile, COMET
  WLHs-1 / HYmi-2a  Full results — 12 directions x 3 tiers x 3 models
  WLHs-2 / SDWW-1d  GRAD-v3 vs reference-metric correlation
  SDWW-1c           Profile-class heterogeneity across models
  HYmi-1            Bucket-granularity sensitivity (5-bucket vs 10-bucket)
  HYmi-2b           GRAD-v3 vs naive BLEU-slope baseline

Usage:
  python scripts/generate_rebuttal_tables.py
  python scripts/generate_rebuttal_tables.py --tiers LOW
  python scripts/generate_rebuttal_tables.py --old-grad-dir /tmp/old_grad_results
"""

import argparse
import csv
import sys
import types
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp

if "torch" not in sys.modules:
    class _Cuda:
        OutOfMemoryError = RuntimeError
        @staticmethod
        def is_available(): return False
    class _StubTorch(types.ModuleType):
        cuda = _Cuda
        class device:
            def __init__(self, *a, **k): pass
        def __getattr__(self, name): return lambda *a, **k: None
    sys.modules["torch"] = _StubTorch("torch")
if "matplotlib" not in sys.modules:
    _mpl = types.ModuleType("matplotlib")
    _mpl.use = lambda *a, **k: None
    sys.modules["matplotlib"] = _mpl
    sys.modules["matplotlib.pyplot"] = types.ModuleType("matplotlib.pyplot")

ROOT         = pp.ROOT
GRAD_RESULTS = pp.GRAD_RESULTS
METRICS_DIR  = ROOT / "results" / "metrices_results"

TIERS       = ["LOW", "MEDIUM", "HIGH"]
MODELS      = pp.MODELS
BUCKETS     = pp.BUCKETS
ALL_PAIRS   = ["cs-en", "de-en", "de-fr", "en-cs", "en-de", "en-ru", "fr-de",
               "ru-en", "en-hi", "hi-en", "en-fr", "fr-en"]
REF_METRICS = ["bleu", "chrf", "chrf2", "ter", "meteor", "comet", "bertscore", "bleurt"]
MIN_PAIRS_FOR_CORR = 3

SEP  = "-" * 100
DSEP = "=" * 100


def spearman_corr(x, y):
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

def load_grad_results(tiers_f=None):
    parsers = {"grad_scores": pp.parse_grad_scores, "pms": pp.parse_pms_table5}
    out = {t: {} for t in parsers}
    for type_name, parser in parsers.items():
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
                out[type_name][(tier, pair)] = parser(text)
    return out["grad_scores"], out["pms"]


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
                import json
                with open(fpath, encoding="utf-8") as f:
                    out[(tier, pair)] = json.load(f)
            except Exception as e:
                print(f"  [WARN] could not read {fpath}: {e}")
    return out


def find_results_dirs(tiers_f=None, pairs_f=None):
    out = {}
    results_root = ROOT / "results"
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        tier_dir = results_root / tier
        if not tier_dir.is_dir():
            continue
        for pair_dir in sorted(tier_dir.iterdir()):
            if not pair_dir.is_dir():
                continue
            pair = pair_dir.name
            if pairs_f and pair not in pairs_f:
                continue
            candidates = sorted(pair_dir.glob("results_*_zeroshot"))
            if candidates:
                out[(tier, pair)] = candidates[0]
    return out


def compute_bleu_slope(tiers_f=None, pairs_f=None):
    """(tier, pair, model) -> (slope, per_bucket_bleu_list) — simple linear fit of
    corpus BLEU across B1..B10, the most direct prior-art length-aware baseline."""
    import sacrebleu
    out = {}
    for (tier, pair), results_dir in find_results_dirs(tiers_f, pairs_f).items():
        zs_dir = results_dir / "predictions" / "zeroshot"
        if not zs_dir.is_dir():
            continue
        for model in MODELS:
            pred_dir = zs_dir / model
            if not pred_dir.is_dir():
                continue
            xs, ys = [], []
            for i, b in enumerate(BUCKETS, 1):
                p = pred_dir / f"{model}_{b}.tsv"
                if not p.exists():
                    continue
                try:
                    df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False,
                                     quoting=csv.QUOTE_NONE)
                except Exception:
                    continue
                if df.empty:
                    continue
                bleu = sacrebleu.corpus_bleu(df["hyp"].tolist(), [df["ref"].tolist()],
                                             smooth_method="exp").score
                xs.append(i)
                ys.append(bleu)
            if len(xs) >= 2:
                slope, _ = np.polyfit(xs, ys, 1)
                out[(tier, pair, model)] = (float(slope), ys)
    return out


def _parse_old_5bucket_table1(text):
    """Parse TABLE 1 of the OLD repo's *_grad_scores.txt (B1-B5 formulation).
    Line format: Rk System N GRAD-v3 PM PCS Floor β_early β_late LSI B1 B2 B3 B4 B5 Profile
    (15 whitespace fields), vs. the new 10-bucket format's 20+ fields — hence a
    dedicated parser rather than reusing plot_pms.parse_grad_scores().
    Returns {model: {n, grad, pm, pcs, floor, beta_early, beta_late, g:[5 floats], profile}}.
    """
    result = {}
    for line in text.split("\n"):
        parts = line.strip().split()
        if len(parts) != 16:
            continue
        try:
            int(parts[0])
        except ValueError:
            continue
        name = parts[1]
        try:
            result[name] = {
                "n":          int(parts[2]),
                "grad":       float(parts[3]),
                "pm":         float(parts[4]),
                "pcs":        float(parts[5]),
                "floor":      float(parts[6]),
                "beta_early": float(parts[7]),
                "beta_late":  float(parts[8]),
                "g":          [float(parts[10 + k]) for k in range(5)],
                "profile":    parts[-1],
            }
        except (ValueError, IndexError):
            continue
    return result


def load_old_5bucket_grad(old_dir: Path):
    """Parse the pre-rebuttal 5-bucket GRAD scores (github/EMNLP/GRAD, calculate_grad_v3.py
    B1-B5 formulation) for the 4 pairs common to both the original submission and this
    revision: en-hi, hi-en, en-fr, fr-en."""
    out = {}
    if not old_dir.is_dir():
        return out
    for fpath in sorted(old_dir.glob("*_grad_scores.txt")):
        stem = fpath.stem  # e.g. "en-hi_eng_hin_grad_scores"
        pair = stem.split("_")[0]
        text = fpath.read_text(encoding="utf-8", errors="replace")
        out[pair] = _parse_old_5bucket_table1(text)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  TABLES
# ══════════════════════════════════════════════════════════════════════════════

def table_final_summary(tiers_f, grad_data, metrices, out):
    out.append(DSEP)
    out.append("  FINAL SUMMARY TABLE")
    out.append("  One row per (tier, pair): best-performing model by GRAD-v3, its score,")
    out.append("  degradation profile, and (if available) its COMET score for a semantic check.")
    out.append(DSEP)
    n_done, n_target = 0, 0
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        out.append("")
        out.append(f"  [{tier}]")
        out.append(SEP)
        header = (f"  {'Pair':<10} {'Best model':<10} {'GRAD-v3':>9}   {'Profile':<10} "
                 f"{'PCS':>7} {'Floor':>7}   {'COMET':>8}")
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))
        for pair in ALL_PAIRS:
            n_target += 1
            scores = grad_data.get((tier, pair), {})
            if not scores:
                out.append(f"  {pair:<10}   [not yet computed]")
                continue
            n_done += 1
            best_model = max(scores, key=lambda m: scores[m]["grad"])
            s = scores[best_model]
            m_data = metrices.get((tier, pair), {}).get(best_model, {})
            overall = m_data.get("overall", m_data)
            comet = overall.get("comet")
            comet_str = f"{comet:>8.4f}" if comet is not None else f"{'--':>8}"
            out.append(f"  {pair:<10} {best_model:<10} {s['grad']:>9.4f}   {s['profile']:<10} "
                      f"{s['pcs']:>7.4f} {s['floor']:>7.4f}   {comet_str}")
    out.append("")
    out.append(f"  Pairs with GRAD-v3 results: {n_done}/{n_target}")
    out.append("")

def table_wlhs1_hymi2a_full_results(tiers_f, grad_data, out):
    out.append(DSEP)
    out.append("  TABLE for WLHs Comment 1 / HYmi Comment 2a")
    out.append('  "12 translation directions x 4 language families x 3 resource tiers x 3 models"')
    out.append(DSEP)
    out.append("  GRAD-v3 score per (pair, tier, model). Higher = better average quality with a")
    out.append("  more stable (non-degrading) profile. Language families: Germanic (en, de),")
    out.append("  Slavic (cs, ru), Romance (fr), Indo-Aryan (hi).")
    n_conditions = 0
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        pairs = sorted({p for (t, p) in grad_data if t == tier})
        if not pairs:
            continue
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
                if v is not None:
                    n_conditions += 1
                row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
            out.append(row)
    out.append("")
    out.append(f"  Total scored (pair, tier, model) conditions so far: {n_conditions} "
              f"(target: {len(ALL_PAIRS)} pairs x {len(TIERS)} tiers x {len(MODELS)} models = "
              f"{len(ALL_PAIRS)*len(TIERS)*len(MODELS)})")
    out.append("")


def table_wlhs2_sdww1d_correlation(tiers_f, grad_data, metrices, out):
    out.append(DSEP)
    out.append("  TABLE for WLHs Comment 2 / SDWW Comment 1d")
    out.append('  "Spearman rank correlation between GRAD-v3 and each reference metric"')
    out.append(DSEP)
    out.append("  Computed across language pairs, per model. '--' = fewer than "
              f"{MIN_PAIRS_FOR_CORR} pairs with both scores available.")
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        overlap_pairs = sorted({p for (t, p) in grad_data if t == tier} &
                               {p for (t, p) in metrices if t == tier})
        if not overlap_pairs:
            continue
        per_model_metric_pts = {m: {met: [] for met in REF_METRICS} for m in MODELS}
        for pair in overlap_pairs:
            gscores = grad_data.get((tier, pair), {})
            mscores = metrices.get((tier, pair), {})
            for model in MODELS:
                if model not in gscores or model not in mscores:
                    continue
                g = gscores[model]["grad"]
                model_data = mscores[model]
                overall = model_data.get("overall", model_data)
                for met in REF_METRICS:
                    v = overall.get(met)
                    if v is not None:
                        per_model_metric_pts[model][met].append((g, v))
        out.append("")
        out.append(f"  [{tier}]  ({len(overlap_pairs)} lang pairs)")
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


def table_sdww1c_profile_heterogeneity(tiers_f, grad_data, out):
    out.append(DSEP)
    out.append("  TABLE for SDWW Comment 1c")
    out.append('  "All models exhibit exactly the same trend" — profile-class heterogeneity')
    out.append(DSEP)
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        pairs = sorted({p for (t, p) in grad_data if t == tier})
        if not pairs:
            continue

        counts = {}
        rows = []
        for pair in pairs:
            scores = grad_data.get((tier, pair), {})
            classes = {m: scores.get(m, {}).get("profile") for m in MODELS}
            for c in classes.values():
                if c:
                    counts[c] = counts.get(c, 0) + 1
            rows.append((pair, classes))

        out.append("")
        out.append(f"  [{tier}]  profile class distribution across "
                  f"{sum(counts.values())} (model, pair) combinations:")
        for cls, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            out.append(f"    {cls:<12} {n}")

        out.append("")
        out.append(f"  Per-pair breakdown, [{tier}]:")
        out.append(SEP)
        header = f"  {'Pair':<10}" + "".join(f"{m:>12}" for m in MODELS) + "   Heterogeneous?"
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))
        for pair, classes in rows:
            vals = [classes.get(m) or "--" for m in MODELS]
            heterogeneous = len(set(v for v in vals if v != "--")) > 1
            row = f"  {pair:<10}" + "".join(f"{v:>12}" for v in vals)
            row += f"   {'YES' if heterogeneous else 'no'}"
            out.append(row)
    out.append("")


def table_hymi1_bucket_sensitivity(old_grad_by_pair, grad_data_10bucket, out):
    out.append(DSEP)
    out.append("  TABLE for HYmi Comment 1")
    out.append('  "Hyperparameter sensitivity" — GRAD score & system ranking under the')
    out.append("  original 5-token/5-bucket scheme (B1-B5) vs the current 10-token/10-bucket")
    out.append("  scheme (B1-B10), for the 4 language pairs common to both.")
    out.append(DSEP)
    if not old_grad_by_pair:
        out.append("")
        out.append("  [No old 5-bucket GRAD results available — run scripts/calculate_grad_v3.py")
        out.append("   from github/EMNLP/GRAD against its own B1-B5 predictions first.]")
        out.append("")
        return

    common_pairs = ["en-hi", "hi-en", "en-fr", "fr-en"]
    out.append("")
    header = (f"  {'Pair':<8} {'Model':<8} {'5-bucket GRAD':>15} {'5-bkt rank':>11}   "
             f"{'10-bkt GRAD (LOW)':>18} {'10-bkt rank':>12}   {'Rank match?':>12}")
    out.append(header)
    out.append("  " + "-" * (len(header) - 2))
    n_match, n_total = 0, 0
    for pair in common_pairs:
        old_scores = old_grad_by_pair.get(pair, {})
        new_scores = grad_data_10bucket.get(("LOW", pair), {})
        if not old_scores or not new_scores:
            out.append(f"  {pair:<8}  [missing data — old={bool(old_scores)} new={bool(new_scores)}]")
            continue
        old_rank = {m: i + 1 for i, (m, _) in enumerate(
            sorted(old_scores.items(), key=lambda kv: -kv[1]["grad"]))}
        new_rank = {m: i + 1 for i, (m, _) in enumerate(
            sorted(new_scores.items(), key=lambda kv: -kv[1]["grad"]))}
        for m in MODELS:
            if m not in old_scores or m not in new_scores:
                continue
            og, nr_old = old_scores[m]["grad"], old_rank[m]
            ng, nr_new = new_scores[m]["grad"], new_rank[m]
            match = nr_old == nr_new
            n_total += 1
            n_match += int(match)
            out.append(f"  {pair:<8} {m:<8} {og:>15.4f} {nr_old:>11}   "
                      f"{ng:>18.4f} {nr_new:>12}   {'YES' if match else 'no':>12}")
    out.append("")
    if n_total:
        out.append(f"  System-ranking agreement across bucket granularities: "
                  f"{n_match}/{n_total} ({100*n_match/n_total:.0f}%)")
    out.append("")


def table_hymi2b_bleu_slope_baseline(tiers_f, grad_data, bleu_slopes, out):
    out.append(DSEP)
    out.append("  TABLE for HYmi Comment 2b")
    out.append('  "Compare with existing length-aware approaches" — GRAD-v3 vs a naive')
    out.append("  linear BLEU-slope baseline (slope of a linear fit to per-bucket BLEU,")
    out.append("  B1-B10), the most direct prior-art comparator for length-stratified")
    out.append("  evaluation. Top-gap = best model's score minus second-best's, on the")
    out.append("  metric's own scale — a proxy for how well each metric discriminates systems.")
    out.append(DSEP)
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        pairs = sorted({p for (t, p, m) in bleu_slopes if t == tier})
        if not pairs:
            continue
        out.append("")
        out.append(f"  [{tier}]")
        out.append(SEP)
        header = f"  {'Pair':<9} {'Model':<8} {'BLEU-slope':>11} {'GRAD-v3':>10}"
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))

        gaps_bleu, gaps_grad = [], []
        for pair in pairs:
            slope_vals, grad_vals = {}, {}
            for m in MODELS:
                sv = bleu_slopes.get((tier, pair, m))
                gv = grad_data.get((tier, pair), {}).get(m, {}).get("grad")
                if sv is not None:
                    slope_vals[m] = sv[0]
                if gv is not None:
                    grad_vals[m] = gv
            for m in MODELS:
                sv = slope_vals.get(m)
                gv = grad_vals.get(m)
                sv_str = f"{sv:>11.4f}" if sv is not None else f"{'--':>11}"
                gv_str = f"{gv:>10.4f}" if gv is not None else f"{'--':>10}"
                out.append(f"  {pair:<9} {m:<8} {sv_str} {gv_str}")
            if len(slope_vals) >= 2:
                sv_sorted = sorted(slope_vals.values(), reverse=True)
                gaps_bleu.append(sv_sorted[0] - sv_sorted[1])
            if len(grad_vals) >= 2:
                gv_sorted = sorted(grad_vals.values(), reverse=True)
                gaps_grad.append(gv_sorted[0] - gv_sorted[1])

        if gaps_bleu and gaps_grad:
            out.append("")
            out.append(f"  Mean top-gap, BLEU-slope: {np.mean(gaps_bleu):.4f}   "
                      f"Mean top-gap, GRAD-v3: {np.mean(gaps_grad):.4f}")
    out.append("")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser(description="Generate reviewer-comment-mapped result tables")
    pa.add_argument("--tiers", nargs="*", default=None)
    pa.add_argument("--old-grad-dir", default="/tmp/old_grad_results",
                    help="Dir with the pre-rebuttal 5-bucket GRAD scores (for HYmi-1)")
    pa.add_argument("--out", default=None, help="Default: results/paper_tables/rebuttal_tables.txt")
    args = pa.parse_args()

    tiers_f = set(args.tiers) if args.tiers else None
    out_path = Path(args.out) if args.out else ROOT / "results" / "paper_tables" / "rebuttal_tables.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading GRAD_RESULTS (grad_scores) ...")
    grad_data, _ = load_grad_results(tiers_f)
    print("Loading aggregate-metrics data ...")
    metrices = load_metrices(tiers_f)
    print("Computing BLEU-slope baseline from prediction TSVs ...")
    bleu_slopes = compute_bleu_slope(tiers_f)
    print(f"Loading old 5-bucket GRAD results from {args.old_grad_dir} ...")
    old_grad = load_old_5bucket_grad(Path(args.old_grad_dir))

    out = []
    out.append(DSEP)
    out.append("  GRAD_rebuttal — RESULT TABLES FOR REVIEWER RESPONSES")
    out.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    out.append(DSEP)
    out.append("")

    table_final_summary(tiers_f, grad_data, metrices, out)
    table_wlhs1_hymi2a_full_results(tiers_f, grad_data, out)
    table_wlhs2_sdww1d_correlation(tiers_f, grad_data, metrices, out)
    table_sdww1c_profile_heterogeneity(tiers_f, grad_data, out)
    table_hymi1_bucket_sensitivity(old_grad, grad_data, out)
    table_hymi2b_bleu_slope_baseline(tiers_f, grad_data, bleu_slopes, out)

    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
