#!/usr/bin/env python3
"""
compute_meteor_only.py — METEOR score only, LOW+MEDIUM, all pairs/models
==============================================================================
Standalone script: computes METEOR per bucket (B1-B10), reading directly from
the raw prediction TSVs. No model, nltk's tokenizer/meteor_score — CPU-only
(downloads wordnet/omw/punkt data on first run if missing). Overall = mean
across buckets.

Usage:
  python scripts/compute_meteor_only.py
  python scripts/compute_meteor_only.py --tiers LOW --pairs en-hi hi-en
  python scripts/compute_meteor_only.py --workers 8
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metric_common import (TIERS, MODELS, build_jobs,
                          base_arg_parser, write_metric_outputs, run_scoring_jobs)

METRIC = "meteor"


def _ensure_nltk_data():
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


def metric_meteor(refs, hyps):
    _ensure_nltk_data()
    from nltk.tokenize import word_tokenize
    from nltk.translate.meteor_score import meteor_score
    scores = [meteor_score([word_tokenize(r)], word_tokenize(h)) for r, h in zip(refs, hyps)]
    return round(100 * sum(scores) / len(scores), 4) if scores else 0.0


def main():
    pa = base_arg_parser(METRIC, parallel=True)
    args = pa.parse_args()

    tiers_f  = args.tiers or TIERS
    pairs_f  = set(args.pairs) if args.pairs else None
    models_f = args.models or MODELS

    jobs = build_jobs(tiers_f, pairs_f, models_f, METRIC, args.force)
    rows = run_scoring_jobs(metric_meteor, METRIC, jobs, args.workers)
    write_metric_outputs(rows, METRIC, tiers_f, pairs_f, models_f)


if __name__ == "__main__":
    main()
