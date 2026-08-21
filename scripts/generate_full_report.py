#!/usr/bin/env python3
"""
generate_full_report.py — single consolidated status + results report
=========================================================================
Pure reporting script — reads already-computed results only, computes
nothing new. Unlike generate_paper_tables.py (which only includes a
(tier, pair) once GRAD scoring + PMS + metrics are ALL fully done, since
that's meant to be pasted straight into the paper), this script reports
EVERYTHING currently on disk — full pipeline status matrix plus whatever
partial numbers exist — so it's a true snapshot of "where things stand
right now" across the whole repo, gaps included.

Sections written to one text file:

  0.  Pipeline status matrix — per tier x pair: zero-shot bucket completion
      (X/10 per model), whether GRAD scoring ran, whether PMS ran, whether
      aggregate metrics ran.
  1.  GRAD-v3 scores — every (tier, pair) that has at least one model scored.
  1b. GRAD-v3 intermediate components — PM (power-mean), PCS (profile
      consistency), Floor, and beta_early/beta_late per pair x model, i.e.
      the three factors GRAD-v3 = (PM x PCS x Floor)^(1/3) is built from.
  2.  PMS (Profile Monotonicity Score) — every (tier, pair) that has it.
  2b. Ablation — GRAD score under all 8 variants (GRAD-v1 through GRAD-v3
      and GRAD-univ), per pair x model, showing the effect of each fix.
  3.  Aggregate reference metrics — every (tier, pair) that has metrics,
      '--' for any individual metric not yet computed.
  4.  GRAD-v3 vs reference-metric correlation — wherever there's enough
      overlapping data (>=3 pairs) to compute it.

Usage:
  python scripts/generate_full_report.py
  python scripts/generate_full_report.py --tiers LOW MEDIUM
  python scripts/generate_full_report.py --out results/full_report.txt
"""

import argparse
import json
import sys
import types
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp

# run_batch.py imports torch/matplotlib at module level, which we don't need
# just to reuse its bucket-completion helpers — stub them out so this report
# can run even in an environment where torch itself is broken.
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

import importlib
_spec = importlib.util.spec_from_file_location("run_batch", str(Path(__file__).parent.parent / "run_batch.py"))
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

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

SEP  = "-" * 100
DSEP = "=" * 100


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

def load_grad_results(tiers_f=None):
    """type_name -> {(tier, pair): parsed_data}, from GRAD_RESULTS/<type>/<TIER>/<pair>.txt"""
    parsers = {
        "grad_scores": pp.parse_grad_scores,
        "pms":         pp.parse_pms_table5,
        "ablation":    pp.parse_ablation_variant_scores,
    }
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
    return out["grad_scores"], out["pms"], out["ablation"]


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


def zero_shot_status(tiers_f=None):
    """(tier, pair) -> {model: 'X/10' bucket string, or 'not started'}"""
    cfg = None
    import yaml
    cfg_path = ROOT / "pairs_config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text())
    status = {}
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        for pair in ALL_PAIRS:
            src3 = tgt3 = None
            if cfg:
                for tier_block in cfg.get("tiers", []):
                    if tier_block["name"] != tier:
                        continue
                    for pcfg in tier_block.get("pairs", []):
                        if pcfg["pair"] == pair:
                            src3 = pcfg["src_lang"][:3].lower()
                            tgt3 = pcfg["tgt_lang"][:3].lower()
            if src3 is None:
                continue
            out_dir = ROOT / "results" / tier / pair / f"results_{src3}_{tgt3}_zeroshot"
            expected = rb.load_bucket_expected_counts(out_dir)
            if expected is None:
                status[(tier, pair)] = {m: "0/10" for m in MODELS}
                continue
            zs_dir = out_dir / "predictions" / "zeroshot"
            per_model = {}
            for mk in MODELS:
                pred_dir = zs_dir / mk
                n_done = sum(1 for b in rb.BUCKET_LABELS
                            if expected.get(b, 0) == 0 or rb.bucket_tsv_valid(pred_dir, mk, b, expected[b]))
                n_total = sum(1 for b in rb.BUCKET_LABELS if expected.get(b, 0) > 0)
                per_model[mk] = f"{n_done}/{n_total}" if n_total else "n/a"
            status[(tier, pair)] = per_model
    return status


# ══════════════════════════════════════════════════════════════════════════════
#  SECTIONS
# ══════════════════════════════════════════════════════════════════════════════

def section0_status_matrix(tiers_f, zs_status, grad_data, pms_data, metrices, out):
    out.append(DSEP)
    out.append("  SECTION 0 — Pipeline Status Matrix")
    out.append(DSEP)
    out.append("  Zero-shot column shows completed-buckets/total-buckets per model (nllb/mbart/m2m100).")
    out.append("  GRAD / PMS / Metrics columns: X = present, . = not yet run.")
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        rows = [(t, p) for (t, p) in zs_status if t == tier]
        if not rows:
            continue
        out.append("")
        out.append(f"  [{tier}]")
        out.append(SEP)
        header = f"  {'Pair':<8} {'Zero-shot (buckets done/total per model)':<42} {'GRAD':>5} {'PMS':>5} {'Metrics':>8}"
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))
        for pair in ALL_PAIRS:
            zs = zs_status.get((tier, pair))
            if zs is None:
                continue
            zs_str = "  ".join(f"{m}:{zs.get(m, '?')}" for m in MODELS)
            has_grad = "X" if (tier, pair) in grad_data else "."
            has_pms  = "X" if (tier, pair) in pms_data else "."
            has_met  = "X" if (tier, pair) in metrices else "."
            out.append(f"  {pair:<8} {zs_str:<42} {has_grad:>5} {has_pms:>5} {has_met:>8}")
    out.append("")


def section1_grad_scores(tiers_f, grad_data, out):
    out.append(DSEP)
    out.append("  SECTION 1 — GRAD-v3 Scores  (every pair with at least one model scored)")
    out.append(DSEP)
    out.append("  Higher = better average quality with a more stable (non-degrading) profile.")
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
                row += f"{v:>12.4f}" if v is not None else f"{'--':>12}"
            out.append(row)
    out.append("")


def section1b_grad_components(tiers_f, grad_data, out):
    out.append(DSEP)
    out.append("  SECTION 1b — GRAD-v3 Intermediate Components")
    out.append(DSEP)
    out.append("  GRAD-v3 = (PM x PCS x Floor)^(1/3). PM = power-mean (p=2) of per-bucket G")
    out.append("  scores; PCS = profile consistency (bidirectional slope penalty, 1.0 = perfectly")
    out.append("  flat); Floor = worst stable-bucket G score. beta_early/beta_late are the raw")
    out.append("  (mean-normalised) slopes PCS is computed from — negative = degrading.")
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        pairs = sorted({p for (t, p) in grad_data if t == tier})
        if not pairs:
            continue
        out.append("")
        out.append(f"  [{tier}]")
        out.append(SEP)
        header = (f"  {'Pair':<9} {'Model':<8} {'N':>6} {'PM':>8} {'PCS':>8} {'Floor':>8} "
                 f"{'B_early':>9} {'B_late':>9}  Profile")
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))
        for pair in pairs:
            scores = grad_data.get((tier, pair), {})
            for m in MODELS:
                d = scores.get(m)
                if d is None:
                    continue
                out.append(f"  {pair:<9} {m:<8} {d.get('n', 0):>6} {d.get('pm', float('nan')):>8.4f} "
                          f"{d.get('pcs', float('nan')):>8.4f} {d.get('floor', float('nan')):>8.4f} "
                          f"{d.get('beta_early', float('nan')):>9.4f} {d.get('beta_late', float('nan')):>9.4f}  "
                          f"{d.get('profile', '?')}")
    out.append("")


def section2_pms(tiers_f, pms_data, out):
    out.append(DSEP)
    out.append(f"  SECTION 2 — PMS  (Profile Monotonicity Score, {PMS_VARIANT} variant)")
    out.append(DSEP)
    out.append("  Range [0, 1] — higher = smoother/more monotonic quality-vs-length profile.")
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        pairs = sorted({p for (t, p) in pms_data if t == tier})
        if not pairs:
            continue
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


def section2b_ablation(tiers_f, ablation_data, out):
    out.append(DSEP)
    out.append("  SECTION 2b — Ablation: GRAD score per variant (8 variants, GRAD-v1 -> GRAD-v3)")
    out.append(DSEP)
    out.append("  Isolates the effect of each fix on top of plain GRAD-v1: Fix-1 adaptive SSC,")
    out.append("  Fix-2 relative slope, Fix-3 cube-root scaling, Fix-1+2 combined, GRAD-v3 = all")
    out.append("  three combined, Fix-4 language-pair-aware SSC scaling, GRAD-univ = all five.")
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        pairs = sorted({p for (t, p) in ablation_data if t == tier})
        if not pairs:
            continue
        for pair in pairs:
            variants = ablation_data.get((tier, pair), {})
            if not variants:
                continue
            out.append("")
            out.append(f"  [{tier}] {pair}")
            header = f"    {'Model':<8}" + "".join(f"{v[:10]:>12}" for v in pp.VARIANT_NAMES)
            out.append(header)
            out.append("    " + "-" * (len(header) - 4))
            for m in MODELS:
                scores = variants.get(m, {})
                row = f"    {m:<8}"
                for v in pp.VARIANT_NAMES:
                    val = scores.get(v)
                    row += f"{val:>12.4f}" if val is not None else f"{'--':>12}"
                out.append(row)
    out.append("")


def section3_ref_metrics(tiers_f, metrices, out):
    out.append(DSEP)
    out.append("  SECTION 3 — Aggregate Reference Metrics  (overall, mean across B1-B10)")
    out.append(DSEP)
    out.append("  bleu/chrf/chrf2(chrF++)/meteor/comet/bertscore/bleurt: higher = better.")
    out.append("  ter: lower = better. '--' = metric not yet computed / unavailable.")
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        pairs = sorted({p for (t, p) in metrices if t == tier})
        if not pairs:
            continue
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
                model_data = pair_res.get(model, {})
                overall = model_data.get("overall", model_data)  # tolerate old flat-format cache
                row = f"    {model:<10}"
                for met in REF_METRICS:
                    v = overall.get(met)
                    row += f"{v:>10.2f}" if v is not None else f"{'--':>10}"
                out.append(row)
    out.append("")


def section4_correlation(tiers_f, grad_data, metrices, out):
    out.append(DSEP)
    out.append("  SECTION 4 — GRAD-v3 vs Reference-Metric Correlation (Spearman rho)")
    out.append(DSEP)
    out.append("  Computed across whatever pairs have both GRAD and metrics data, per model.")
    out.append(f"  '--' = fewer than {MIN_PAIRS_FOR_CORR} pairs with both scores available for that metric.")
    for tier in TIERS:
        if tiers_f and tier not in tiers_f:
            continue
        overlap_pairs = sorted({p for (t, p) in grad_data if t == tier} &
                               {p for (t, p) in metrices if t == tier})
        if not overlap_pairs:
            continue

        per_model_metric_pts = {m: {met: [] for met in REF_METRICS} for m in MODELS}
        for pair in overlap_pairs:
            grad_scores = grad_data.get((tier, pair), {})
            met_scores  = metrices.get((tier, pair), {})
            for model in MODELS:
                if model not in grad_scores or model not in met_scores:
                    continue
                g = grad_scores[model]["grad"]
                model_data = met_scores[model]
                overall = model_data.get("overall", model_data)
                for met in REF_METRICS:
                    v = overall.get(met)
                    if v is not None:
                        per_model_metric_pts[model][met].append((g, v))

        out.append("")
        out.append(f"  [{tier}]  ({len(overlap_pairs)} lang pairs with overlapping data)")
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
    pa = argparse.ArgumentParser(description="Generate a single consolidated status + results report")
    pa.add_argument("--tiers", nargs="*", default=None)
    pa.add_argument("--out", default=None, help="Default: results/full_report.txt")
    args = pa.parse_args()

    tiers_f = set(args.tiers) if args.tiers else None
    out_path = Path(args.out) if args.out else ROOT / "results" / "full_report.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading zero-shot completion status ...")
    zs_status = zero_shot_status(tiers_f)
    print("Loading GRAD_RESULTS (grad_scores + pms + ablation) ...")
    grad_data, pms_data, ablation_data = load_grad_results(tiers_f)
    print("Loading aggregate-metrics data ...")
    metrices = load_metrices(tiers_f)

    out = []
    out.append(DSEP)
    out.append("  GRAD_rebuttal — FULL RESULTS SNAPSHOT (everything done so far, gaps included)")
    out.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    out.append(DSEP)
    out.append("")

    section0_status_matrix(tiers_f, zs_status, grad_data, pms_data, metrices, out)
    section1_grad_scores(tiers_f, grad_data, out)
    section1b_grad_components(tiers_f, grad_data, out)
    section2_pms(tiers_f, pms_data, out)
    section2b_ablation(tiers_f, ablation_data, out)
    section3_ref_metrics(tiers_f, metrices, out)
    section4_correlation(tiers_f, grad_data, metrices, out)

    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
