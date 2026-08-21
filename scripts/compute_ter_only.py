#!/usr/bin/env python3
"""
compute_ter_only.py — TER score only, LOW+MEDIUM, all pairs/models
========================================================================
Standalone script: computes TER per bucket (B1-B10), reading directly from the
raw prediction TSVs and scoring fresh via sacrebleu every time — does NOT read
run_batch.py's zeroshot_scores.tsv cache (that cache can silently hold stale
fallback values for a (pair, tier, model) whose original scoring run errored;
recomputing from the raw src/ref/hyp text sidesteps that entirely). No model,
CPU-only. Overall = mean across buckets.
Note: lower TER is better (edit-distance rate), unlike every other metric here.

sacrebleu's TER cost grows steeply with sentence length (benchmarked: ~1s for
200 sentences at 20 words, ~220s at 150 words) — so cost is dominated by a few
long buckets (B9/B10), not spread evenly. Parallelized at (tier,pair,model,
BUCKET) granularity rather than per-job, so the worker pool keeps pulling
fresh light work instead of idling while one worker is stuck on a slow bucket.
Use --workers close to your core count.

Usage:
  python scripts/compute_ter_only.py --workers 28
  python scripts/compute_ter_only.py --tiers LOW --pairs en-hi hi-en
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metric_common import (TIERS, MODELS, build_jobs,
                          base_arg_parser, write_metric_outputs, run_scoring_jobs_by_bucket)

METRIC = "ter"


def metric_ter(refs, hyps):
    import sacrebleu
    return round(sacrebleu.corpus_ter(hyps, [refs]).score, 4)


def main():
    pa = base_arg_parser(METRIC, parallel=True)
    args = pa.parse_args()

    tiers_f  = args.tiers or TIERS
    pairs_f  = set(args.pairs) if args.pairs else None
    models_f = args.models or MODELS

    jobs = build_jobs(tiers_f, pairs_f, models_f, METRIC, args.force)
    rows = run_scoring_jobs_by_bucket(metric_ter, METRIC, jobs, args.workers)
    write_metric_outputs(rows, METRIC, tiers_f, pairs_f, models_f)


if __name__ == "__main__":
    main()
