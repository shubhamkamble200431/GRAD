#!/usr/bin/env python3
"""
compute_aggregate_metrics.py — Bucket-wise + overall MT metrics across all tiers/pairs/models
===============================================================================================
Two sources of numbers, per (tier, pair, model, bucket):

  - bleu / chrf2(chrF++) / ter: run_batch.py already computed these per bucket (B1..B10)
    during zero-shot inference and wrote them to
      <TIER>/<pair>/results_*_zeroshot/zeroshot_scores.tsv
    (wide format: one row per model, columns B1_bleu, B1_chrfpp, B1_ter, ..., B10_ter).
    Read directly — no recomputation, no model loading.

  - chrf / meteor / comet / bertscore / bleurt: not precomputed anywhere, so these are
    computed fresh per bucket from the src/ref/hyp text in each B1..B10 prediction TSV.
    chrf/meteor need no model (sacrebleu/nltk, pure algorithms). comet/bertscore/bleurt
    load a real neural checkpoint once per process (module-level cache) and reuse it for
    every bucket/model/pair in the run — loading fresh on every call was the original
    bottleneck (a single pair took ~40 min); this way it's loaded once total.

"ALL" (overall) for every metric = the arithmetic mean of its 10 per-bucket scores
(buckets are balanced/equal-sized — see bucket_stats.json — so this closely tracks a
true pooled/micro-average, and keeps bleu/chrf2/ter and the freshly-computed metrics
on the same footing instead of mixing pooled-corpus and per-bucket-mean numbers).

Usage
-----
  python scripts/compute_aggregate_metrics.py
  python scripts/compute_aggregate_metrics.py --tiers LOW MEDIUM
  python scripts/compute_aggregate_metrics.py --pairs en-hi hi-en
  python scripts/compute_aggregate_metrics.py --metrics bleu chrf2 comet
  python scripts/compute_aggregate_metrics.py --force   # ignore cached per-pair JSON

Output (in <root>/results/metrices_results/)
-------------------------------------
  <TIER>/<pair>_metrics.json        cached per tier x pair, all models, ALL + B1..B10
  all_pairs_metrics_wide.tsv        one row per tier x pair x model x bucket (bucket="ALL" or "B1".."B10")
  all_pairs_metrics_long.tsv        one row per tier x pair x model x bucket x metric
  summary.txt                       human-readable report: overall table + per-bucket breakdown
"""

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path

# Must be set before tensorflow/protobuf get imported anywhere (BLEURT pulls in
# tensorflow lazily inside metric_bleurt). The protobuf version installed
# alongside BLEURT's tensorflow dependency segfaults using its native/upb
# implementation against TF's precompiled _pb2.py message classes — forcing
# the pure-Python protobuf implementation avoids the native ABI mismatch.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

# TF defaults to grabbing ~all GPU memory the instant it initializes and never
# releasing it back, even while idle — since BLEURT (TF) and COMET (PyTorch)
# share this process/GPU across many pairs, that starves COMET's tiny PyTorch
# allocations later in the same run and OOMs it. Allow-growth makes TF claim
# only what it actually uses.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import pandas as pd
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

ROOT_DEFAULT  = Path(__file__).parent.parent.resolve()  # GRAD_rebuttal/ (this script lives in scripts/)
TIERS_DEFAULT = ["LOW", "MEDIUM", "HIGH"]
BUCKETS       = [f"B{i}" for i in range(1, 11)]
ALL_METRICS   = ["bleu", "chrf", "chrf2", "ter", "meteor", "comet", "bertscore", "bleurt"]
LOWER_BETTER  = {"ter"}  # everything else: higher is better

# zeroshot_scores.tsv already has these 3, precomputed per bucket by run_batch.py.
TSV_METRICS    = {"bleu", "chrf2", "ter"}
TSV_METRIC_COL = {"bleu": "bleu", "chrf2": "chrfpp", "ter": "ter"}
# Everything else is computed fresh, per bucket, from the raw text.
COMPUTE_METRICS = set(ALL_METRICS) - TSV_METRICS

# BLEURT ships a tiny toy checkpoint (bleurt/test_checkpoint) that BleurtScorer()
# silently falls back to when no checkpoint is given — it's the library's own
# unit-test fixture, not a real quality model, and produces meaningless scores.
# bleurt-base-128 is the original paper's standard checkpoint: a real trained
# model, ~390MB, small enough to download once and cache locally.
BLEURT_CHECKPOINT_URL  = "https://storage.googleapis.com/bleurt-oss/bleurt-base-128.zip"
BLEURT_CACHE_DIR       = ROOT_DEFAULT / ".cache" / "bleurt"
BLEURT_CHECKPOINT_NAME = "bleurt-base-128"


# ══════════════════════════════════════════════════════════════════════════════
#  DATA DISCOVERY / LOADING
# ══════════════════════════════════════════════════════════════════════════════

def find_prediction_dirs(root: Path, tiers, pairs_filter):
    """Yield (tier, pair, results_dir) for every pair that has zero-shot results under each tier."""
    for tier in tiers:
        tier_dir = root / "results" / tier
        if not tier_dir.is_dir():
            continue
        for pair_dir in sorted(tier_dir.iterdir()):
            if not pair_dir.is_dir():
                continue
            pair = pair_dir.name
            if pairs_filter and pair not in pairs_filter:
                continue
            results_dirs = sorted(pair_dir.glob("results_*_zeroshot"))
            if not results_dirs:
                continue
            yield tier, pair, results_dirs[0]


def discover_models(results_dir: Path):
    zs_dir = results_dir / "predictions" / "zeroshot"
    if not zs_dir.is_dir():
        return []
    return sorted(p.name for p in zs_dir.iterdir() if p.is_dir())


def count_tsv_rows(p: Path) -> int:
    """Row count of a prediction TSV, minus the header. No parsing — just a line count."""
    if not p.exists():
        return 0
    with open(p, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def load_tsv_bucket_scores(results_dir: Path, model: str, metrics):
    """bleu/chrf2/ter, read directly from zeroshot_scores.tsv (run_batch.py's per-bucket
    scoring) — no computation, no model loading. Returns {bucket: {metric: value}}."""
    wanted = [m for m in metrics if m in TSV_METRICS]
    if not wanted:
        return {}
    scores_path = results_dir / "zeroshot_scores.tsv"
    if not scores_path.exists():
        return {}
    scores_df = pd.read_csv(scores_path, sep="\t")
    row = scores_df[scores_df["model"] == model]
    if row.empty:
        return {}
    row = row.iloc[0]

    bucket_scores = {}
    for b in BUCKETS:
        cols = {f"{b}_{TSV_METRIC_COL[m]}" for m in wanted}
        if not cols.issubset(row.index) or row[[*cols]].isna().any():
            continue
        bucket_scores[b] = {m: float(row[f"{b}_{TSV_METRIC_COL[m]}"]) for m in wanted}
    return bucket_scores


def load_bucket_texts(pred_dir: Path, model: str):
    """
    Load each B1..B10 tsv separately (not pooled) into {bucket: (srcs, refs, hyps)}.
    These TSVs are hand-written as raw tab-joined text (no CSV escaping), and real
    sentences routinely contain literal `"` characters — quoting=csv.QUOTE_NONE
    tells pandas not to interpret those as CSV quote chars (matches how they were written).
    """
    bucket_texts = {}
    for b in tqdm(BUCKETS, desc=f"    {model} B1-B10", unit="bucket", leave=False):
        p = pred_dir / f"{model}_{b}.tsv"
        if not p.exists():
            continue
        df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
        bucket_texts[b] = (df["src"].tolist(), df["ref"].tolist(), df["hyp"].tolist())
    return bucket_texts


# ══════════════════════════════════════════════════════════════════════════════
#  METRICS COMPUTED FRESH (no precomputed source): chrf, meteor, comet, bertscore, bleurt
#  Each takes (srcs, refs, hyps) for ONE bucket and returns a 0-100 float, or raises.
# ══════════════════════════════════════════════════════════════════════════════

def metric_chrf(srcs, refs, hyps):
    """Standard chrF (word_order=0) — distinct from chrF++/chrf2."""
    import sacrebleu
    return round(sacrebleu.corpus_chrf(hyps, [refs]).score, 4)


def metric_meteor(srcs, refs, hyps):
    import nltk
    for pkg, path in [("wordnet", "corpora/wordnet"), ("omw-1.4", "corpora/omw-1.4"),
                      ("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab")]:
        try:
            nltk.data.find(path)
        except (LookupError, OSError):
            # nltk.data.find can raise a plain OSError (not just LookupError) for
            # certain resource-marker lookups (observed for punkt_tab specifically)
            # even when the resource itself is present and usable — download is a
            # safe no-op retry in that case.
            nltk.download(pkg, quiet=True)
    from nltk.tokenize import word_tokenize
    from nltk.translate.meteor_score import meteor_score
    scores = [meteor_score([word_tokenize(r)], word_tokenize(h)) for r, h in zip(refs, hyps)]
    return round(100 * sum(scores) / len(scores), 4) if scores else 0.0


# Neural metric models are loaded once per process and reused across every single
# bucket/model/pair — loading COMET/BERTScore/BLEURT fresh on every call meant
# reloading a ~1-2GB model from disk (or even re-downloading it) dozens of times
# over a single run, which was the original reason a single pair was taking ~40 min.
_COMET_MODEL   = None
_BERTSCORER    = None
_BLEURT_SCORER = None


def _get_comet_model():
    global _COMET_MODEL
    if _COMET_MODEL is None:
        from comet import download_model, load_from_checkpoint
        model_path = download_model("Unbabel/wmt22-comet-da")
        _COMET_MODEL = load_from_checkpoint(model_path)
    return _COMET_MODEL


def metric_comet(srcs, refs, hyps):
    import torch
    model = _get_comet_model()
    data = [{"src": s, "mt": h, "ref": r} for s, r, h in zip(srcs, refs, hyps)]
    out = model.predict(data, batch_size=32, gpus=1 if torch.cuda.is_available() else 0)
    return round(100 * out.system_score, 4)


def _get_bertscorer():
    global _BERTSCORER
    if _BERTSCORER is None:
        import bert_score
        _BERTSCORER = bert_score.BERTScorer(lang="en", rescale_with_baseline=False)
    return _BERTSCORER


def metric_bertscore(srcs, refs, hyps):
    scorer = _get_bertscorer()
    _, _, f1 = scorer.score(hyps, refs)
    return round(100 * f1.mean().item(), 4)


def _ensure_bleurt_checkpoint() -> Path:
    ckpt_dir = BLEURT_CACHE_DIR / BLEURT_CHECKPOINT_NAME
    if (ckpt_dir / "bert_config.json").exists():
        return ckpt_dir
    import urllib.request, zipfile
    BLEURT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = BLEURT_CACHE_DIR / f"{BLEURT_CHECKPOINT_NAME}.zip"
    logger.info(f"Downloading real BLEURT checkpoint ({BLEURT_CHECKPOINT_URL}) -> {zip_path} ...")
    urllib.request.urlretrieve(BLEURT_CHECKPOINT_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(BLEURT_CACHE_DIR)
    zip_path.unlink()
    return ckpt_dir


def _get_bleurt_scorer():
    global _BLEURT_SCORER
    if _BLEURT_SCORER is None:
        from bleurt import score as bleurt_score
        ckpt_dir = _ensure_bleurt_checkpoint()
        _BLEURT_SCORER = bleurt_score.BleurtScorer(str(ckpt_dir))
    return _BLEURT_SCORER


def metric_bleurt(srcs, refs, hyps):
    scorer = _get_bleurt_scorer()
    scores = scorer.score(references=refs, candidates=hyps)
    return round(100 * sum(scores) / len(scores), 4) if scores else 0.0


COMPUTE_METRIC_FNS = {
    "chrf": metric_chrf, "meteor": metric_meteor,
    "comet": metric_comet, "bertscore": metric_bertscore, "bleurt": metric_bleurt,
}


def compute_bucket_metrics(srcs, refs, hyps, metrics):
    """Run every COMPUTE_METRICS-type metric requested, on one bucket's text."""
    result = {}
    wanted = [m for m in metrics if m in COMPUTE_METRICS]
    pbar = tqdm(wanted, desc="      compute", unit="metric", leave=False)
    for m in pbar:
        pbar.set_postfix_str(m)
        try:
            result[m] = COMPUTE_METRIC_FNS[m](srcs, refs, hyps)
        except Exception as e:
            logger.warning(f"      [{m}] unavailable/failed in this environment — skipping "
                           f"({type(e).__name__}: {e})")
            result[m] = None
    return result


def aggregate_overall(bucket_scores: dict, metrics):
    """Overall = mean across buckets — applies uniformly whether the metric came from
    zeroshot_scores.tsv or was freshly computed, so all metrics sit on the same footing."""
    overall = {}
    for m in metrics:
        vals = [bucket_scores[b][m] for b in bucket_scores
                 if bucket_scores[b].get(m) is not None]
        overall[m] = round(sum(vals) / len(vals), 4) if vals else None
    overall["n"] = sum(bucket_scores[b].get("n", 0) for b in bucket_scores)
    return overall


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════

def _format_table(rows, metrics, row_label, row_label_width=12):
    header = f"    {row_label:<{row_label_width}}  {'N':>7}  " + "  ".join(f"{m.upper():>9}" for m in metrics)
    lines = [header, "    " + "-" * (len(header) - 4)]
    for label, n, vals in rows:
        vs = "  ".join(f"{v:>9.2f}" if isinstance(v, (int, float)) and pd.notna(v) else f"{'N/A':>9}" for v in vals)
        lines.append(f"    {label:<{row_label_width}}  {n:>7}  {vs}")
    return lines


def write_summary_txt(wide_df: pd.DataFrame, metrics, out_path: Path):
    lines = []
    A = lines.append
    SEP = "=" * 100

    tsv_m     = [m for m in metrics if m in TSV_METRICS]
    compute_m = [m for m in metrics if m in COMPUTE_METRICS]

    A(SEP)
    A("  MT METRICS SUMMARY")
    A(f"  Read directly from zeroshot_scores.tsv: {tsv_m or '(none)'}")
    A(f"  Computed fresh per bucket             : {compute_m or '(none)'}")
    A("  ALL = mean across B1-B10 buckets.")
    A(SEP)

    tier_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    for tier in sorted(wide_df["tier"].unique(), key=lambda t: tier_order.get(t, 99)):
        tdf = wide_df[wide_df["tier"] == tier]
        A(f"\n{'─'*100}")
        A(f"  TIER: {tier}")
        A(f"{'─'*100}")
        for pair in sorted(tdf["pair"].unique()):
            pdf = tdf[tdf["pair"] == pair]
            A(f"\n  Pair: {pair}")

            overall_df = pdf[pdf["bucket"] == "ALL"].sort_values("model")
            A("    Overall (mean of B1-B10):")
            rows = [(r["model"], int(r["n"]), [r[m] for m in metrics]) for _, r in overall_df.iterrows()]
            for ln in _format_table(rows, metrics, "Model"):
                A("  " + ln)

            A("")
            for m in metrics:
                sub = overall_df[overall_df[m].notna()]
                if sub.empty:
                    continue
                best = sub.sort_values(m, ascending=(m in LOWER_BETTER)).iloc[0]
                A(f"      Best {m.upper():<9}: {best['model']}  ({best[m]:.2f})")

            A("\n    Per-bucket:")
            bdf = pdf[pdf["bucket"] != "ALL"].sort_values(["model", "bucket"], key=lambda s: s if s.name != "bucket" else s.map(lambda b: int(b[1:])))
            rows = [(f"{r['model']}/{r['bucket']}", int(r["n"]), [r[m] for m in metrics]) for _, r in bdf.iterrows()]
            for ln in _format_table(rows, metrics, "Model/Bucket", row_label_width=16):
                A("  " + ln)

    A(f"\n{SEP}")
    A("  Notes")
    A(SEP)
    A("  - bleu/chrf2(chrF++)/ter are read directly from zeroshot_scores.tsv (run_batch.py's")
    A("    per-bucket scoring). chrf/meteor/comet/bertscore/bleurt are computed fresh per")
    A("    bucket by this script (comet/bertscore/bleurt load a real model once and reuse it).")
    A("  - ALL (overall) is the arithmetic mean of the 10 per-bucket scores, for every metric.")
    A("  - TER: lower is better. All other metrics: higher is better.")
    A("  - N/A means that metric was missing/unavailable for that bucket — see the run log.")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser(
        description="Bucket-wise + overall MT metrics: bleu/chrf2/ter read directly from "
                     "zeroshot_scores.tsv, chrf/meteor/comet/bertscore/bleurt computed fresh."
    )
    pa.add_argument("--root",    default=str(ROOT_DEFAULT), help="GRAD_rebuttal repo root directory")
    pa.add_argument("--tiers",   nargs="*", default=TIERS_DEFAULT)
    pa.add_argument("--pairs",   nargs="*", default=None, help="Only these pairs, e.g. en-hi hi-en")
    pa.add_argument("--models",  nargs="*", default=None, help="Only these models, e.g. nllb mbart")
    pa.add_argument("--metrics", nargs="*", default=ALL_METRICS,
                    help=f"Subset of: {ALL_METRICS}")
    pa.add_argument("--out-dir", default=None, help="Default: <root>/results/metrices_results")
    pa.add_argument("--force",   action="store_true", help="Recompute even if a cached per-pair JSON exists")
    args = pa.parse_args()

    unknown = set(args.metrics) - set(ALL_METRICS)
    if unknown:
        pa.error(f"Unknown metric(s) {sorted(unknown)} — only {ALL_METRICS} are available.")

    root    = Path(args.root)
    out_dir = Path(args.out_dir) if args.out_dir else root / "results" / "metrices_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Root    : {root}")
    logger.info(f"Tiers   : {args.tiers}")
    logger.info(f"Metrics : {args.metrics}")
    logger.info(f"  from zeroshot_scores.tsv : {[m for m in args.metrics if m in TSV_METRICS]}")
    logger.info(f"  computed fresh           : {[m for m in args.metrics if m in COMPUTE_METRICS]}")
    logger.info(f"Output  : {out_dir}")

    wide_rows, long_rows = [], []

    work_items = list(find_prediction_dirs(root, args.tiers, args.pairs))
    pair_pbar = tqdm(work_items, desc="Aggregate metrics — tier/pair", unit="pair")
    for tier, pair, results_dir in pair_pbar:
        pair_pbar.set_postfix_str(f"{tier}/{pair}")
        models = discover_models(results_dir)
        if args.models:
            models = [m for m in models if m in args.models]
        if not models:
            continue

        tier_out_dir = out_dir / tier
        tier_out_dir.mkdir(parents=True, exist_ok=True)
        cache_path = tier_out_dir / f"{pair}_metrics.json"

        cached_valid = False
        if not args.force and cache_path.exists():
            with open(cache_path, encoding="utf-8") as f:
                pair_results = json.load(f)
            # Older cache files (pre-bucket-wise rewrite) store {metric: score, ...}
            # flat per model instead of {"overall": ..., "buckets": ...} — detect and
            # treat as stale rather than crashing downstream on res["overall"].
            cached_valid = bool(pair_results) and all(
                isinstance(v, dict) and "overall" in v for v in pair_results.values()
            )
            if cached_valid:
                logger.info(f"[{tier}] {pair} — cached, loading {cache_path.name}")
            else:
                logger.info(f"[{tier}] {pair} — cached JSON is in the old flat format "
                           f"(pre-bucket-wise), recomputing")

        if not cached_valid:
            pair_results = {}
            logger.info(f"[{tier}] {pair} — models: {models}")
            for model in tqdm(models, desc=f"    [{tier}] {pair} — models", unit="model", leave=False):
                pred_dir = results_dir / "predictions" / "zeroshot" / model
                tsv_scores  = load_tsv_bucket_scores(results_dir, model, args.metrics)
                need_texts  = bool(set(args.metrics) & COMPUTE_METRICS)
                bucket_texts = load_bucket_texts(pred_dir, model) if need_texts else {}

                buckets = set(tsv_scores) | set(bucket_texts)
                if not buckets:
                    logger.warning(f"  [{model}] no scores/predictions found — skipping")
                    continue

                bucket_scores = {}
                for b in tqdm(sorted(buckets, key=lambda x: int(x[1:])),
                              desc=f"    {model} — scoring buckets", unit="bucket", leave=False):
                    scores = dict(tsv_scores.get(b, {}))
                    if b in bucket_texts:
                        srcs, refs, hyps = bucket_texts[b]
                        scores.update(compute_bucket_metrics(srcs, refs, hyps, args.metrics))
                        scores["n"] = len(hyps)
                    elif "n" not in scores:
                        scores["n"] = count_tsv_rows(pred_dir / f"{model}_{b}.tsv")
                    bucket_scores[b] = scores

                overall = aggregate_overall(bucket_scores, args.metrics)
                pair_results[model] = {"overall": overall, "buckets": bucket_scores}
                logger.info(f"    -> ALL: {overall}")

            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(pair_results, f, indent=2)

        for model, res in pair_results.items():
            overall = res["overall"]
            row = {"tier": tier, "pair": pair, "model": model, "bucket": "ALL", "n": overall.get("n", 0)}
            row.update({m: overall.get(m) for m in args.metrics})
            wide_rows.append(row)
            for m in args.metrics:
                long_rows.append({"tier": tier, "pair": pair, "model": model, "bucket": "ALL",
                                   "metric": m, "score": overall.get(m), "n": overall.get("n", 0)})

            for b, scores in res["buckets"].items():
                row = {"tier": tier, "pair": pair, "model": model, "bucket": b, "n": scores.get("n", 0)}
                row.update({m: scores.get(m) for m in args.metrics})
                wide_rows.append(row)
                for m in args.metrics:
                    long_rows.append({"tier": tier, "pair": pair, "model": model, "bucket": b,
                                       "metric": m, "score": scores.get(m), "n": scores.get("n", 0)})

    if not wide_rows:
        logger.warning("No zero-shot scores found anywhere under the given tiers/pairs — nothing to summarize.")
        sys.exit(0)

    wide_df = pd.DataFrame(wide_rows)
    long_df = pd.DataFrame(long_rows)
    wide_df.to_csv(out_dir / "all_pairs_metrics_wide.tsv", sep="\t", index=False)
    long_df.to_csv(out_dir / "all_pairs_metrics_long.tsv", sep="\t", index=False)
    logger.info(f"Wrote {out_dir / 'all_pairs_metrics_wide.tsv'}")
    logger.info(f"Wrote {out_dir / 'all_pairs_metrics_long.tsv'}")

    write_summary_txt(wide_df, args.metrics, out_dir / "summary.txt")
    logger.info(f"Wrote {out_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
