#!/usr/bin/env python3
"""
compute_comet_only.py — COMET score only, LOW+MEDIUM, all pairs/models
============================================================================
Standalone script: computes COMET (Unbabel/wmt22-comet-da) per bucket (B1-B10),
reading directly from the raw prediction TSVs. Loads the model once per process
and reuses it across every bucket/model/pair. PyTorch-based — GPU used
automatically if available (no ABI issues here, unlike TF/BLEURT).

Usage:
  python scripts/compute_comet_only.py
  python scripts/compute_comet_only.py --tiers LOW --pairs en-hi hi-en
  python scripts/compute_comet_only.py --batch-size 64
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metric_common import (TIERS, MODELS, BUCKETS, build_jobs,
                          load_bucket_texts, base_arg_parser, write_metric_outputs)

METRIC = "comet"
_COMET_MODEL = None


def _get_comet_model():
    global _COMET_MODEL
    if _COMET_MODEL is None:
        from comet import download_model, load_from_checkpoint
        model_path = download_model("Unbabel/wmt22-comet-da")
        _COMET_MODEL = load_from_checkpoint(model_path)
    return _COMET_MODEL


def metric_comet(srcs, refs, hyps, batch_size):
    import gc
    import torch
    model = _get_comet_model()
    data = [{"src": s, "mt": h, "ref": r} for s, r, h in zip(srcs, refs, hyps)]
    out = model.predict(data, batch_size=batch_size, gpus=1 if torch.cuda.is_available() else 0)
    score = round(100 * out.system_score, 4)
    # Each call builds a fresh pytorch_lightning Trainer/DataLoader; without an
    # explicit cleanup pass the intermediate tensors/CUDA caching allocator
    # blocks pile up across repeated predict() calls in the same process,
    # measured to degrade throughput ~10x over just 10 buckets (2.9 -> 0.3 it/s).
    del out, data
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return score


def main():
    pa = base_arg_parser(METRIC)
    pa.add_argument("--batch-size", type=int, default=64,
                    help="COMET (XLM-R large based) batch size — 64 is a safe default for a "
                         "24GB GPU with headroom; lower this if you see a GPU OOM.")
    args = pa.parse_args()

    tiers_f  = args.tiers or TIERS
    pairs_f  = set(args.pairs) if args.pairs else None
    models_f = args.models or MODELS

    # Written to disk after EACH (tier,pair,model) job, merged with whatever's already
    # there — not accumulated and written only at the end — so a crash partway through
    # (GPU driver fault, OOM, etc.) loses only the in-flight job, not every pair already
    # completed in this run.
    rows = []
    jobs = build_jobs(tiers_f, pairs_f, models_f, METRIC, args.force)
    for tier, pair, pred_dir, model in jobs:
        print(f"  [{tier}] {pair} {model}")
        bucket_vals = []
        job_rows = []
        for b in BUCKETS:
            texts = load_bucket_texts(pred_dir, model, b)
            if texts is None:
                continue
            srcs, refs, hyps = texts
            score = metric_comet(srcs, refs, hyps, args.batch_size)
            bucket_vals.append(score)
            job_rows.append({"tier": tier, "pair": pair, "model": model, "bucket": b, METRIC: score})
        if bucket_vals:
            overall = round(sum(bucket_vals) / len(bucket_vals), 4)
            job_rows.append({"tier": tier, "pair": pair, "model": model, "bucket": "ALL", METRIC: overall})
        if job_rows:
            write_metric_outputs(job_rows, METRIC, [tier], [pair], [model])
            rows.extend(job_rows)


if __name__ == "__main__":
    main()
