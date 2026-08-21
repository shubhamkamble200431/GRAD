#!/usr/bin/env python3
"""
compute_chrf_only.py — chrF score only, LOW+MEDIUM, all pairs/models
==========================================================================
Standalone script: computes standard chrF (word_order=0 — distinct from chrF++/
chrf2) per bucket (B1-B10), reading directly from the raw prediction TSVs and
scoring fresh every time. No model, pure sacrebleu algorithm — cheap, CPU-only.
Overall = mean across buckets.

Usage:
  python scripts/compute_chrf_only.py
  python scripts/compute_chrf_only.py --tiers LOW --pairs en-hi hi-en
  python scripts/compute_chrf_only.py --workers 8
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metric_common import (TIERS, MODELS, build_jobs,
                          base_arg_parser, write_metric_outputs, run_scoring_jobs)

METRIC = "chrf"


def metric_chrf(refs, hyps):
    import sacrebleu
    return round(sacrebleu.corpus_chrf(hyps, [refs]).score, 4)


def main():
    pa = base_arg_parser(METRIC, parallel=True)
    args = pa.parse_args()

    tiers_f  = args.tiers or TIERS
    pairs_f  = set(args.pairs) if args.pairs else None
    models_f = args.models or MODELS

    jobs = build_jobs(tiers_f, pairs_f, models_f, METRIC, args.force)
    rows = run_scoring_jobs(metric_chrf, METRIC, jobs, args.workers)
    write_metric_outputs(rows, METRIC, tiers_f, pairs_f, models_f)


if __name__ == "__main__":
    main()
