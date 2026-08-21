#!/usr/bin/env python3
"""
compute_bleurt_only.py — BLEURT score only, LOW+MEDIUM, all pairs/models
==========================================================================
Standalone script: computes BLEURT (bleurt-base-128 checkpoint) per bucket
(B1-B10) and an overall average (mean across buckets) for every (tier, pair,
model), reading directly from the raw prediction TSVs. Does not touch COMET,
BERTScore, or any other metric, and does not read/write the main
metrices_results/*.json cache used by compute_aggregate_metrics.py.

Usage:
  python scripts/compute_bleurt_only.py                    # GPU, one process, batched
  python scripts/compute_bleurt_only.py --tiers LOW
  python scripts/compute_bleurt_only.py --pairs en-hi hi-en
  python scripts/compute_bleurt_only.py --batch-size 128    # tune for GPU memory
  python scripts/compute_bleurt_only.py --cpu --workers 4   # CPU fallback, thread-capped

Output:
  results/bleurt_only/bleurt_scores.tsv   one row per tier x pair x model x bucket ("ALL" = overall)
  results/bleurt_only/bleurt_scores.txt   human-readable summary table (overall only)
"""

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

# Must be set before tensorflow/protobuf get imported anywhere (BLEURT pulls in
# tensorflow lazily). The protobuf version installed alongside BLEURT's
# tensorflow dependency segfaults using its native/upb implementation against
# TF's precompiled _pb2.py message classes — forcing the pure-Python protobuf
# implementation avoids the native ABI mismatch.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
# TF defaults to grabbing ~all GPU memory the instant it initializes and never
# releasing it back, even while idle. Allow-growth makes it claim only what
# it actually uses.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

# GPU discovery needs cuDNN/cuBLAS/etc. on the loader path. The nvidia-*-cu12
# pip packages ship them under site-packages/nvidia/<pkg>/lib, which is not on
# the default search path — and the dynamic linker only reads LD_LIBRARY_PATH
# at process start, so setting os.environ from within a running process has no
# effect. Fix: if it's not already set, build it and re-exec this exact
# process once with the corrected environment.
def _nvidia_lib_dirs():
    import sysconfig
    site_packages = sysconfig.get_paths()["purelib"]
    return sorted(glob.glob(os.path.join(site_packages, "nvidia", "*", "lib")))


if os.environ.get("_BLEURT_LDPATH_FIXED") != "1":
    lib_dirs = _nvidia_lib_dirs()
    if lib_dirs:
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["_BLEURT_LDPATH_FIXED"] = "1"
    os.execve(sys.executable, [sys.executable] + sys.argv, os.environ)

# CPU-fallback thread capping (only used with --cpu; harmless otherwise since
# GPU mode never spawns more than 1 worker). Without a cap, each worker's
# TF/oneDNN thread pool defaults to ~one thread per core, so N parallel CPU
# workers oversubscribe the machine N-fold (measured: 6 uncapped workers
# dropped throughput from ~6 min/job to ~57 min/job on a 28-core box).
# Read --workers directly off argv here since this runs before argparse.
def _workers_from_argv(argv):
    for i, a in enumerate(argv):
        if a == "--workers" and i + 1 < len(argv):
            try:
                return int(argv[i + 1])
            except ValueError:
                return 1
        if a.startswith("--workers="):
            try:
                return int(a.split("=", 1)[1])
            except ValueError:
                return 1
    return 1


_N_WORKERS_HINT = max(1, _workers_from_argv(sys.argv))
_THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // _N_WORKERS_HINT)
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(_THREADS_PER_WORKER))
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS_PER_WORKER))

import pandas as pd
from tqdm import tqdm

ROOT    = Path(__file__).parent.parent.resolve()
TIERS   = ["LOW", "MEDIUM", "HIGH"]
MODELS  = ["nllb", "mbart", "m2m100"]
BUCKETS = [f"B{i}" for i in range(1, 11)]
ALL_PAIRS = ["cs-en", "de-en", "de-fr", "en-cs", "en-de", "en-ru", "fr-de",
             "ru-en", "en-hi", "hi-en", "en-fr", "fr-en"]

BLEURT_CHECKPOINT_URL  = "https://storage.googleapis.com/bleurt-oss/bleurt-base-128.zip"
BLEURT_CACHE_DIR       = ROOT / ".cache" / "bleurt"
BLEURT_CHECKPOINT_NAME = "bleurt-base-128"

_BLEURT_SCORER = None


def _ensure_bleurt_checkpoint() -> Path:
    ckpt_dir = BLEURT_CACHE_DIR / BLEURT_CHECKPOINT_NAME
    if (ckpt_dir / "bert_config.json").exists():
        return ckpt_dir
    import urllib.request, zipfile
    BLEURT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = BLEURT_CACHE_DIR / f"{BLEURT_CHECKPOINT_NAME}.zip"
    print(f"Downloading real BLEURT checkpoint ({BLEURT_CHECKPOINT_URL}) -> {zip_path} ...")
    urllib.request.urlretrieve(BLEURT_CHECKPOINT_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(BLEURT_CACHE_DIR)
    zip_path.unlink()
    return ckpt_dir


def _get_bleurt_scorer():
    global _BLEURT_SCORER
    if _BLEURT_SCORER is None:
        # TF's env-var thread control is inconsistent across versions — set the
        # cap via the Python API too (must happen before any op executes, so
        # right after import, before BleurtScorer builds its graph/session).
        import tensorflow as tf
        try:
            tf.config.threading.set_intra_op_parallelism_threads(_THREADS_PER_WORKER)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            pass  # already configured / TF context already initialized — env vars still apply
        from bleurt import score as bleurt_score
        ckpt_dir = _ensure_bleurt_checkpoint()
        _BLEURT_SCORER = bleurt_score.BleurtScorer(str(ckpt_dir))
    return _BLEURT_SCORER


def _sigmoid_rescale(x):
    """Raw BLEURT is unbounded and routinely negative for bad translations. Map each
    raw score through a sigmoid into the open interval (0, 100) — strictly positive,
    monotonic (preserves ranking / relative ordering), and an average of values in
    (0, 100) is itself always in (0, 100), so bucket and overall means stay bounded too."""
    import math
    return 100.0 / (1.0 + math.exp(-x))


def metric_bleurt(refs, hyps, batch_size=None):
    scorer = _get_bleurt_scorer()
    raw_scores = scorer.score(references=refs, candidates=hyps, batch_size=batch_size)
    if not raw_scores:
        return 0.0
    scaled = [_sigmoid_rescale(s) for s in raw_scores]
    return round(sum(scaled) / len(scaled), 4)


def find_prediction_dirs(tiers, pairs_filter):
    """Yield (tier, pair, results_dir) for every pair with zero-shot predictions."""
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


def _score_job(job):
    """Runs in a worker process: compute BLEURT for every bucket of one (tier, pair, model)."""
    tier, pair, pred_dir, model, batch_size = job
    rows = []
    bucket_scores = []
    for b in BUCKETS:
        p = pred_dir / f"{model}_{b}.tsv"
        if not p.exists():
            continue
        df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
        if df.empty:
            continue
        refs = df["ref"].tolist()
        hyps = df["hyp"].tolist()
        score = metric_bleurt(refs, hyps, batch_size=batch_size)
        bucket_scores.append(score)
        rows.append({"tier": tier, "pair": pair, "model": model, "bucket": b, "bleurt": score})
    if bucket_scores:
        overall = round(sum(bucket_scores) / len(bucket_scores), 4)
        rows.append({"tier": tier, "pair": pair, "model": model, "bucket": "ALL", "bleurt": overall})
    return tier, pair, model, rows


def _write_bleurt_outputs(new_rows, out_dir, tiers_f, models_f):
    """Merge new_rows with whatever's already on disk (rather than overwriting it) and
    rewrite both output files. Called once per completed (tier,pair,model) job so a crash
    partway through a run loses only the in-flight job, not every pair already finished."""
    tsv_path = out_dir / "bleurt_scores.tsv"
    new_df = pd.DataFrame(new_rows)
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
    print(f"    Wrote {tsv_path.name} ({len(new_df)} rows updated, {len(df_out)} rows total)")

    txt_path = out_dir / "bleurt_scores.txt"
    lines = ["BLEURT scores (overall, mean across B1-B10)", "=" * 60]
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
                v = sub[sub["model"] == m]["bleurt"]
                row += f"{v.iloc[0]:>10.4f}" if not v.empty else f"{'--':>10}"
            lines.append(row)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    pa = argparse.ArgumentParser(description="Compute BLEURT only, for LOW+MEDIUM tiers")
    pa.add_argument("--tiers", nargs="*", default=None, choices=TIERS)
    pa.add_argument("--pairs", nargs="*", default=None)
    pa.add_argument("--models", nargs="*", default=None, choices=MODELS)
    pa.add_argument("--cpu", action="store_true",
                    help="Force CPU (hides the GPU from TF). Combine with --workers to "
                         "parallelize across CPU cores.")
    pa.add_argument("--workers", type=int, default=1,
                    help="Parallel worker processes (--cpu mode only — a single GPU process "
                         "already saturates the device via --batch-size; running multiple "
                         "processes against one GPU just makes them contend for its memory)")
    pa.add_argument("--batch-size", type=int, default=256,
                    help="BLEURT batch size. 256 is sized for a 24GB GPU (bleurt-base-128, "
                         "seq_len=128) with headroom; lower this if you see a GPU OOM. "
                         "Ignored in --cpu mode (small batches are fine there).")
    pa.add_argument("--force", action="store_true",
                    help="Recompute even (tier,pair,model) jobs that already have a complete "
                         "row in the output — by default those are skipped (resume behavior).")
    args = pa.parse_args()

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    elif args.workers > 1:
        print("[WARN] --workers > 1 without --cpu: multiple processes will contend for the "
              "same GPU. Did you mean --cpu --workers N? Continuing anyway.")

    tiers_f  = args.tiers or TIERS
    pairs_f  = set(args.pairs) if args.pairs else None
    models_f = args.models or MODELS
    batch_size = None if args.cpu else args.batch_size

    out_dir = ROOT / "results" / "bleurt_only"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip (tier,pair,model) jobs that already have a complete row on disk, unless --force —
    # the incremental writer below makes re-running safe, but not free, without this.
    done = set()
    if not args.force:
        tsv_path = out_dir / "bleurt_scores.tsv"
        if tsv_path.exists():
            existing = pd.read_csv(tsv_path, sep="\t")
            done_rows = existing[existing["bucket"] == "ALL"]
            done = set(zip(done_rows["tier"], done_rows["pair"], done_rows["model"]))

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
                jobs.append((tier, pair, pred_dir, model, batch_size))
    if skipped:
        print(f"  [RESUME] skipping {skipped} already-complete job(s) (use --force to redo)")

    # Written to disk after EACH (tier,pair,model) job, merged with whatever's already
    # there — not accumulated and written only at the end — so a crash partway through
    # (GPU driver fault, OOM, etc.) loses only the in-flight job, not every pair already
    # completed in this run.
    rows = []  # tier, pair, model, bucket, bleurt
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_score_job, job): job for job in jobs}
            for fut in tqdm(as_completed(futures), total=len(jobs), desc="jobs", unit="job"):
                tier, pair, model, job_rows = fut.result()
                if job_rows:
                    _write_bleurt_outputs(job_rows, out_dir, tiers_f, models_f)
                rows.extend(job_rows)
    else:
        for job in tqdm(jobs, desc="jobs", unit="job"):
            tier, pair, pred_dir, model, _ = job
            tqdm.write(f"  [{tier}] {pair} {model}")
            _, _, _, job_rows = _score_job(job)
            if job_rows:
                _write_bleurt_outputs(job_rows, out_dir, tiers_f, models_f)
            rows.extend(job_rows)


if __name__ == "__main__":
    main()
