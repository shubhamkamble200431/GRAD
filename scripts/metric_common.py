#!/usr/bin/env python3
"""
metric_common.py — shared constants/helpers for the per-metric compute_<metric>_only.py scripts
====================================================================================================
Each compute_<metric>_only.py script (bleu/chrf/chrf2/ter/meteor/comet/bertscore/bleurt) is
standalone and computes exactly one metric for every (tier, pair, model, bucket) in LOW+MEDIUM,
writing to its own results/<metric>_only/ folder. This module holds the bits identical across
all of them: path discovery, CLI scaffolding, and the two-file (tsv + human-readable txt) writer.

generate_metrics_summary_tables.py is the one script that reads all of their outputs back in
and links them into results/metrices_results/*.json (the shared cache the rest of the pipeline —
generate_rebuttal_tables.py, generate_full_report.py, the plot scripts — already reads from).
"""

import argparse
import csv
import os
from pathlib import Path

# Must be set before tensorflow/protobuf get imported ANYWHERE in the process —
# not just in the bleurt script. transformers/pytorch_lightning (pulled in by
# comet and bert_score) probe for TF availability at import time even when
# only doing PyTorch work, which is enough to trigger the same native-protobuf
# ABI segfault BLEURT hit. Since every compute_<metric>_only.py script imports
# this module first, before comet/bert_score/tensorflow, setting it here covers
# all of them.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import pandas as pd

ROOT    = Path(__file__).parent.parent.resolve()
TIERS   = ["LOW", "MEDIUM", "HIGH"]
MODELS  = ["nllb", "mbart", "m2m100"]
BUCKETS = [f"B{i}" for i in range(1, 11)]
ALL_PAIRS = ["cs-en", "de-en", "de-fr", "en-cs", "en-de", "en-ru", "fr-de",
             "ru-en", "en-hi", "hi-en", "en-fr", "fr-en"]

ALL_METRICS = ["bleu", "chrf", "chrf2", "ter", "meteor", "comet", "bertscore", "bleurt"]
LOWER_BETTER = {"ter"}  # everything else: higher is better


def load_done_keys(metric_name: str) -> set:
    """(tier, pair, model) keys that already have a bucket="ALL" row in
    results/<metric_name>_only/<metric_name>_scores.tsv — i.e. jobs already fully scored in
    a prior run. Used to skip already-done work on resume instead of recomputing everything
    in scope every time (the incremental writer only makes re-running safe, not free)."""
    tsv_path = ROOT / "results" / f"{metric_name}_only" / f"{metric_name}_scores.tsv"
    if not tsv_path.exists():
        return set()
    df = pd.read_csv(tsv_path, sep="\t")
    done = df[df["bucket"] == "ALL"]
    return set(zip(done["tier"], done["pair"], done["model"]))


def find_prediction_dirs(tiers, pairs_filter):
    """Yield (tier, pair, results_dir) for every pair with zero-shot predictions under ROOT/results."""
    for tier in tiers:
        tier_dir = ROOT / "results" / tier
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


def build_jobs(tiers_f, pairs_f, models_f, metric_name: str, force: bool = False):
    """(tier, pair, pred_dir, model) for every job in scope, skipping ones that already
    have a complete row in results/<metric_name>_only/ unless force=True. Shared by every
    compute_<metric>_only.py script so resume/skip behavior is identical and DRY across all 8."""
    done = set() if force else load_done_keys(metric_name)
    jobs = []
    skipped = 0
    for tier, pair, results_dir in find_prediction_dirs(tiers_f, pairs_f):
        zs_dir = results_dir / "predictions" / "zeroshot"
        if not zs_dir.is_dir():
            continue
        for model in models_f:
            if (tier, pair, model) in done:
                skipped += 1
                continue
            pred_dir = zs_dir / model
            if pred_dir.is_dir():
                jobs.append((tier, pair, pred_dir, model))
    if skipped:
        print(f"  [RESUME] skipping {skipped} already-complete job(s) (use --force to redo)")
    return jobs


def load_bucket_texts(pred_dir: Path, model: str, bucket: str):
    """(src, ref, hyp) lists for one model/bucket TSV, or None if missing/empty.
    quoting=QUOTE_NONE: these TSVs are hand-written tab-joined text (no CSV escaping),
    and real sentences routinely contain literal '"' characters."""
    p = pred_dir / f"{model}_{bucket}.tsv"
    if not p.exists():
        return None
    df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    if df.empty:
        return None
    return df["src"].tolist(), df["ref"].tolist(), df["hyp"].tolist()


def base_arg_parser(metric_name: str, parallel: bool = False) -> argparse.ArgumentParser:
    pa = argparse.ArgumentParser(description=f"Compute {metric_name} only, for LOW+MEDIUM tiers")
    pa.add_argument("--tiers", nargs="*", default=None, choices=TIERS)
    pa.add_argument("--pairs", nargs="*", default=None)
    pa.add_argument("--models", nargs="*", default=None, choices=MODELS)
    pa.add_argument("--force", action="store_true",
                    help="Recompute even (tier,pair,model) jobs that already have a complete "
                         "row in the output — by default those are skipped (resume behavior).")
    if parallel:
        pa.add_argument("--workers", type=int, default=1,
                        help="Parallel worker processes, one per (tier,pair,model) job — safe "
                             "to set close to core count, this is pure-CPU work with no shared "
                             "model/GPU state to contend over.")
    return pa


def _score_one_job(job_args):
    metric_fn, metric_name, needs_src, tier, pair, pred_dir, model = job_args
    bucket_vals = []
    rows = []
    for b in BUCKETS:
        texts = load_bucket_texts(pred_dir, model, b)
        if texts is None:
            continue
        srcs, refs, hyps = texts
        score = metric_fn(srcs, refs, hyps) if needs_src else metric_fn(refs, hyps)
        bucket_vals.append(score)
        rows.append({"tier": tier, "pair": pair, "model": model, "bucket": b, metric_name: score})
    if bucket_vals:
        overall = round(sum(bucket_vals) / len(bucket_vals), 4)
        rows.append({"tier": tier, "pair": pair, "model": model, "bucket": "ALL", metric_name: overall})
    return tier, pair, model, rows


def run_scoring_jobs(metric_fn, metric_name: str, jobs, workers: int, needs_src: bool = False,
                     incremental: bool = True):
    """jobs: list of (tier, pair, pred_dir, model). metric_fn(refs, hyps) -> score, or
    metric_fn(srcs, refs, hyps) -> score if needs_src=True. Runs every (tier,pair,model)
    job's full B1-B10 scoring in parallel across `workers` processes if workers > 1 (each
    process is single-threaded pure-CPU work, so this is a straightforward core-count scale-up,
    unlike the GPU-bound metrics where parallel processes would contend over one device).

    incremental=True (default): each job's rows are written to disk (merged with whatever's
    already there) as soon as that job finishes, instead of only at the very end — so a crash
    partway through (GPU driver fault, OOM, etc.) loses only the in-flight job, not every pair
    completed so far in this run."""
    job_args = [(metric_fn, metric_name, needs_src, tier, pair, pred_dir, model)
                for (tier, pair, pred_dir, model) in jobs]
    rows = []
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from tqdm import tqdm
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_score_one_job, a) for a in job_args]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="jobs", unit="job"):
                tier, pair, model, job_rows = fut.result()
                rows.extend(job_rows)
                if incremental and job_rows:
                    write_metric_outputs(job_rows, metric_name, [tier], [pair], [model])
    else:
        for a in job_args:
            tier, pair, model = a[3], a[4], a[6]
            print(f"  [{tier}] {pair} {model}")
            _, _, _, job_rows = _score_one_job(a)
            rows.extend(job_rows)
            if incremental and job_rows:
                write_metric_outputs(job_rows, metric_name, [tier], [pair], [model])
    return rows


def _score_one_bucket(task_args):
    metric_fn, metric_name, needs_src, tier, pair, pred_dir, model, bucket = task_args
    texts = load_bucket_texts(pred_dir, model, bucket)
    if texts is None:
        return tier, pair, model, bucket, None
    srcs, refs, hyps = texts
    score = metric_fn(srcs, refs, hyps) if needs_src else metric_fn(refs, hyps)
    return tier, pair, model, bucket, score


def _finalize_job_rows(metric_name, tier, pair, model, scores):
    rows = []
    for b in BUCKETS:
        if b in scores:
            rows.append({"tier": tier, "pair": pair, "model": model, "bucket": b, metric_name: scores[b]})
    if scores:
        overall = round(sum(scores.values()) / len(scores), 4)
        rows.append({"tier": tier, "pair": pair, "model": model, "bucket": "ALL", metric_name: overall})
    return rows


def run_scoring_jobs_by_bucket(metric_fn, metric_name: str, jobs, workers: int, needs_src: bool = False,
                               incremental: bool = True):
    """Same contract as run_scoring_jobs, but parallelizes at (tier,pair,model,BUCKET)
    granularity instead of per-job — for metrics like TER where cost is dominated by a few
    long-sentence buckets (B9/B10). Per-job parallelism leaves workers idle once they finish
    a light job while another worker is still stuck on one slow bucket; per-bucket tasks let
    the pool keep pulling fresh work and balance across all `workers` until everything's done.

    incremental=True (default): since buckets complete out of order, a (tier,pair,model) job's
    rows are written to disk as soon as ALL of its bucket tasks have resolved (whether or not
    every bucket actually had data) — not only at the very end — so a crash partway through
    loses only in-flight jobs, not every pair completed so far in this run."""
    n_buckets_per_job = len(BUCKETS)
    tasks = [(metric_fn, metric_name, needs_src, tier, pair, pred_dir, model, b)
             for (tier, pair, pred_dir, model) in jobs for b in BUCKETS]

    bucket_scores = {}  # (tier, pair, model) -> {bucket: score}
    seen_count = {}     # (tier, pair, model) -> how many of its 10 bucket tasks have resolved

    def _handle_result(tier, pair, model, bucket, score):
        key = (tier, pair, model)
        if score is not None:
            bucket_scores.setdefault(key, {})[bucket] = score
        seen_count[key] = seen_count.get(key, 0) + 1
        if incremental and seen_count[key] == n_buckets_per_job:
            job_rows = _finalize_job_rows(metric_name, tier, pair, model, bucket_scores.get(key, {}))
            if job_rows:
                write_metric_outputs(job_rows, metric_name, [tier], [pair], [model])

    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from tqdm import tqdm
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_score_one_bucket, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="buckets", unit="bucket"):
                tier, pair, model, bucket, score = fut.result()
                _handle_result(tier, pair, model, bucket, score)
    else:
        for t in tasks:
            tier, pair, model, bucket = t[3], t[4], t[6], t[7]
            print(f"  [{tier}] {pair} {model} {bucket}")
            _, _, _, _, score = _score_one_bucket(t)
            _handle_result(tier, pair, model, bucket, score)

    rows = []
    for (tier, pair, model), scores in bucket_scores.items():
        rows.extend(_finalize_job_rows(metric_name, tier, pair, model, scores))
    return rows


def write_metric_outputs(rows, metric_name: str, tiers_f, pairs_f, models_f):
    """rows: list of {tier, pair, model, bucket, <metric_name>: value} dicts, bucket="ALL" = overall.
    Writes results/<metric_name>_only/{<metric_name>_scores.tsv, .txt}.

    MERGES with whatever is already on disk rather than overwriting it: existing rows are
    loaded first, then new rows replace old ones sharing the same (tier, pair, model, bucket)
    key, and everything else (e.g. LOW/MEDIUM computed in an earlier run while this run only
    covers HIGH) is preserved. Without this, running with a --tiers/--pairs/--models filter
    narrower than "everything" would silently wipe out prior tiers/pairs from the file."""
    out_dir = ROOT / "results" / f"{metric_name}_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / f"{metric_name}_scores.tsv"

    new_df = pd.DataFrame(rows)
    key_cols = ["tier", "pair", "model", "bucket"]
    if tsv_path.exists():
        old_df = pd.read_csv(tsv_path, sep="\t")
        if not new_df.empty:
            old_df = old_df[~old_df.set_index(key_cols).index.isin(new_df.set_index(key_cols).index)]
        df_out = pd.concat([old_df, new_df], ignore_index=True) if not new_df.empty else old_df
    else:
        df_out = new_df
    if not df_out.empty:
        df_out = df_out.sort_values(key_cols).reset_index(drop=True)

    df_out.to_csv(tsv_path, sep="\t", index=False)
    print(f"\nWrote {tsv_path} ({len(new_df)} rows updated, {len(df_out)} rows total)")

    txt_path = out_dir / f"{metric_name}_scores.txt"
    lines = [f"{metric_name.upper()} scores (overall, mean across B1-B10)", "=" * 60]
    overall_df = df_out[df_out["bucket"] == "ALL"] if not df_out.empty else df_out
    all_tiers = sorted(overall_df["tier"].unique(), key=lambda t: TIERS.index(t) if t in TIERS else 99) \
                if not overall_df.empty else tiers_f
    all_models = sorted(overall_df["model"].unique()) if not overall_df.empty else models_f
    for tier in all_tiers:
        lines.append(f"\n[{tier}]")
        lines.append(f"  {'Pair':<10}" + "".join(f"{m:>10}" for m in all_models))
        for pair in ALL_PAIRS:
            sub = overall_df[(overall_df["tier"] == tier) & (overall_df["pair"] == pair)]
            if sub.empty:
                continue
            row = f"  {pair:<10}"
            for m in all_models:
                v = sub[sub["model"] == m][metric_name]
                row += f"{v.iloc[0]:>10.4f}" if not v.empty else f"{'--':>10}"
            lines.append(row)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {txt_path}")
    return tsv_path, txt_path
