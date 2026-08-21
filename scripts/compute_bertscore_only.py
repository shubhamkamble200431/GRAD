#!/usr/bin/env python3
"""
compute_bertscore_only.py — BERTScore only, LOW+MEDIUM, all pairs/models
==============================================================================
Standalone script: computes BERTScore (F1, lang="en", no baseline rescaling) per
bucket (B1-B10), reading directly from the raw prediction TSVs. Loads the scorer
once per process and reuses it. PyTorch-based — GPU used automatically if
available.

Usage:
  python scripts/compute_bertscore_only.py
  python scripts/compute_bertscore_only.py --tiers LOW --pairs en-hi hi-en
  python scripts/compute_bertscore_only.py --batch-size 128
  python scripts/compute_bertscore_only.py --cpu   # GPU driver broken/unavailable
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metric_common import (TIERS, MODELS, BUCKETS, build_jobs,
                          load_bucket_texts, base_arg_parser, write_metric_outputs)

METRIC = "bertscore"
_BERTSCORER = None
_DEVICE = None


def _get_bertscorer():
    global _BERTSCORER
    if _BERTSCORER is None:
        import bert_score
        _BERTSCORER = bert_score.BERTScorer(lang="en", rescale_with_baseline=False, device=_DEVICE)
    return _BERTSCORER


def metric_bertscore(refs, hyps, batch_size):
    import gc
    scorer = _get_bertscorer()
    _, _, f1 = scorer.score(hyps, refs, batch_size=batch_size)
    score = round(100 * f1.mean().item(), 4)
    del f1
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return score


def main():
    global _DEVICE
    pa = base_arg_parser(METRIC)
    pa.add_argument("--batch-size", type=int, default=None,
                    help="BERTScore batch size — default 128 on GPU / 16 on --cpu; lower "
                         "this if you see a GPU OOM.")
    pa.add_argument("--cpu", action="store_true",
                    help="Force CPU (use when the GPU driver is unavailable/broken — "
                         "torch.cuda.is_available() can report True even when the driver is "
                         "actually broken, e.g. an NVML driver/library version mismatch after "
                         "an unapplied driver upgrade, and hang or crash on the first real "
                         "CUDA call instead of failing cleanly up front).")
    args = pa.parse_args()

    _DEVICE = "cpu" if args.cpu else None
    batch_size = args.batch_size or (16 if args.cpu else 128)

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
            _, refs, hyps = texts
            score = metric_bertscore(refs, hyps, batch_size)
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
