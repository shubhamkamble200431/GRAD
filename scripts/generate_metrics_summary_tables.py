#!/usr/bin/env python3
"""
generate_metrics_summary_tables.py — link every compute_<metric>_only.py output
into the shared metrices_results cache and rebuild the final summary tables
=====================================================================================
The pipeline now computes each metric independently:
  compute_bleu_only.py / compute_chrf2_only.py / compute_ter_only.py   (read from zeroshot_scores.tsv)
  compute_chrf_only.py / compute_meteor_only.py                       (fresh, CPU)
  compute_comet_only.py / compute_bertscore_only.py / compute_bleurt_only.py  (fresh, GPU-capable)

Each writes results/<metric>_only/<metric>_scores.tsv. This script is the one place
that reads all of those back in, merges them into results/metrices_results/<TIER>/
<pair>_metrics.json (the shared cache generate_rebuttal_tables.py, generate_full_report.py,
and the plot scripts already read from), and rebuilds the top-level summary outputs:

  results/metrices_results/all_pairs_metrics_wide.tsv
  results/metrices_results/all_pairs_metrics_long.tsv
  results/metrices_results/summary.txt

Run this after (re)computing any subset of the 8 per-metric scripts — it only
overwrites the metric fields it actually has fresh data for; every other field
already in metrices_results/*.json (from a metric not in this run) is preserved.

Usage:
  python scripts/generate_metrics_summary_tables.py
  python scripts/generate_metrics_summary_tables.py --metrics bleurt comet
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from metric_common import ROOT, ALL_METRICS, LOWER_BETTER
from compute_aggregate_metrics import write_summary_txt, TSV_METRICS, COMPUTE_METRICS

METRICS_DIR = ROOT / "results" / "metrices_results"


def load_metric_only(metric: str):
    """(tier, pair, model, bucket) -> value, from results/<metric>_only/<metric>_scores.tsv."""
    tsv_path = ROOT / "results" / f"{metric}_only" / f"{metric}_scores.tsv"
    if not tsv_path.exists():
        return {}
    df = pd.read_csv(tsv_path, sep="\t")
    return {(r.tier, r.pair, r.model, r.bucket): getattr(r, metric) for r in df.itertuples()}


def main():
    pa = argparse.ArgumentParser(description="Link per-metric outputs into the shared metrics cache")
    pa.add_argument("--metrics", nargs="*", default=ALL_METRICS, choices=ALL_METRICS,
                    help="Which metrics' *_only/ output to link in (default: all 8)")
    args = pa.parse_args()

    lookups = {m: load_metric_only(m) for m in args.metrics}
    found = {m: len(v) for m, v in lookups.items() if v}
    missing = [m for m in args.metrics if m not in found]
    print("Per-metric rows found:", found)
    if missing:
        print(f"No results/*_only/ output yet for: {missing} — run their compute_*_only.py "
             f"scripts first, or they'll just be skipped this run.")

    # (tier, pair) -> (model -> {"overall": {...}, "buckets": {bucket: {...}}})
    all_pairs_tiers = set()
    for m, lookup in lookups.items():
        for (tier, pair, model, bucket) in lookup:
            all_pairs_tiers.add((tier, pair))

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    updated_files = 0
    for tier, pair in sorted(all_pairs_tiers):
        tier_dir = METRICS_DIR / tier
        tier_dir.mkdir(exist_ok=True)
        fpath = tier_dir / f"{pair}_metrics.json"
        data = {}
        if fpath.exists():
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)

        models = {model for m, lookup in lookups.items()
                 for (t, p, model, b) in lookup if t == tier and p == pair}
        for model in models:
            model_data = data.setdefault(model, {"overall": {}, "buckets": {}})
            overall = model_data.setdefault("overall", {})
            buckets = model_data.setdefault("buckets", {})
            for m, lookup in lookups.items():
                key_all = (tier, pair, model, "ALL")
                if key_all in lookup:
                    overall[m] = lookup[key_all]
                for b in [f"B{i}" for i in range(1, 11)]:
                    key_b = (tier, pair, model, b)
                    if key_b in lookup:
                        buckets.setdefault(b, {})[m] = lookup[key_b]

        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        updated_files += 1

    print(f"\nLinked into {updated_files} metrices_results/*.json files.")

    # Rebuild the top-level wide/long/summary outputs from the now-updated per-pair JSONs.
    wide_rows, long_rows = [], []
    for tier_dir in sorted(METRICS_DIR.iterdir()):
        if not tier_dir.is_dir():
            continue
        tier = tier_dir.name
        for fpath in sorted(tier_dir.glob("*_metrics.json")):
            pair = fpath.stem[: -len("_metrics")]
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
            for model, model_data in data.items():
                overall = model_data.get("overall", {})
                row = {"tier": tier, "pair": pair, "model": model, "bucket": "ALL",
                      "n": overall.get("n", 0)}
                row.update({m: overall.get(m) for m in ALL_METRICS})
                wide_rows.append(row)
                for m in ALL_METRICS:
                    long_rows.append({"tier": tier, "pair": pair, "model": model, "bucket": "ALL",
                                      "metric": m, "score": overall.get(m), "n": overall.get("n", 0)})
                for b, scores in model_data.get("buckets", {}).items():
                    row = {"tier": tier, "pair": pair, "model": model, "bucket": b,
                          "n": scores.get("n", 0)}
                    row.update({m: scores.get(m) for m in ALL_METRICS})
                    wide_rows.append(row)
                    for m in ALL_METRICS:
                        long_rows.append({"tier": tier, "pair": pair, "model": model, "bucket": b,
                                          "metric": m, "score": scores.get(m), "n": scores.get("n", 0)})

    if not wide_rows:
        print("No metrices_results data found anywhere — nothing to summarize.")
        return

    wide_df = pd.DataFrame(wide_rows)
    long_df = pd.DataFrame(long_rows)
    wide_df.to_csv(METRICS_DIR / "all_pairs_metrics_wide.tsv", sep="\t", index=False)
    long_df.to_csv(METRICS_DIR / "all_pairs_metrics_long.tsv", sep="\t", index=False)
    print(f"Wrote {METRICS_DIR / 'all_pairs_metrics_wide.tsv'}")
    print(f"Wrote {METRICS_DIR / 'all_pairs_metrics_long.tsv'}")

    write_summary_txt(wide_df, ALL_METRICS, METRICS_DIR / "summary.txt")
    print(f"Wrote {METRICS_DIR / 'summary.txt'}")


if __name__ == "__main__":
    main()
