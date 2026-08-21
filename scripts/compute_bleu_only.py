#!/usr/bin/env python3
"""
compute_bleu_only.py — BLEU score only, LOW+MEDIUM, all pairs/models
==========================================================================
Standalone script: computes BLEU per bucket (B1-B10), reading directly from the
raw prediction TSVs and scoring fresh via sacrebleu every time — does NOT read
run_batch.py's zeroshot_scores.tsv cache (that cache can silently hold stale
fallback values for a (pair, tier, model) whose original scoring run errored;
recomputing from the raw src/ref/hyp text sidesteps that entirely). No model,
CPU-only, fast. Overall = mean across buckets.

Usage:
  python scripts/compute_bleu_only.py
  python scripts/compute_bleu_only.py --tiers LOW --pairs en-hi hi-en
  python scripts/compute_bleu_only.py --workers 8
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metric_common import (TIERS, MODELS, build_jobs,
                          base_arg_parser, write_metric_outputs, run_scoring_jobs)

METRIC = "bleu"


def metric_bleu(refs, hyps):
    import sacrebleu
    return round(sacrebleu.corpus_bleu(hyps, [refs]).score, 4)


def main():
    pa = base_arg_parser(METRIC, parallel=True)
    args = pa.parse_args()

    tiers_f  = args.tiers or TIERS
    pairs_f  = set(args.pairs) if args.pairs else None
    models_f = args.models or MODELS

    jobs = build_jobs(tiers_f, pairs_f, models_f, METRIC, args.force)
    rows = run_scoring_jobs(metric_bleu, METRIC, jobs, args.workers)
    write_metric_outputs(rows, METRIC, tiers_f, pairs_f, models_f)


if __name__ == "__main__":
    main()
