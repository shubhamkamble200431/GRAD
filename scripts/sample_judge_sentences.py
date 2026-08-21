#!/usr/bin/env python3
"""
sample_judge_sentences.py — deterministic sample of real (src, ref, hyp)
triples for the LLM-judge adequacy/fluency proxy evaluation.

For each (pair, model, bucket B1-B10), samples up to N=10 rows from the
real HIGH-tier prediction TSVs (results/HIGH/<pair>/*/predictions/zeroshot/
<model>/<model>_B<k>.tsv), seeded for reproducibility.

Output: one CSV per pair, results/paper_content/human_eval/samples/<pair>.csv
columns: pair,model,bucket,row_id,src,ref,hyp

Usage:
  python scripts/sample_judge_sentences.py
"""
import csv
import glob
import random
from pathlib import Path

ROOT = Path("/media/kpdubey/8.0 TB Volume/Shubham/LCS/GRAD_rebuttal")
PAIRS = ["cs-en", "de-en", "de-fr", "en-cs", "en-de", "en-fr",
         "en-hi", "en-ru", "fr-de", "fr-en", "hi-en", "ru-en"]
MODELS = ["nllb", "mbart", "m2m100"]
BUCKETS = list(range(1, 11))
N_PER_BUCKET = 10
SEED = 42

OUT_DIR = ROOT / "results" / "paper_content" / "human_eval" / "samples"


def find_bucket_file(pair, model, bucket):
    pattern = str(ROOT / "results" / "HIGH" / pair / "*" / "predictions" / "zeroshot" / model / f"{model}_B{bucket}.tsv")
    matches = glob.glob(pattern)
    return matches[0] if matches else None


def read_rows(fp):
    with open(fp, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    for pair in PAIRS:
        out_rows = []
        for model in MODELS:
            for bucket in BUCKETS:
                fp = find_bucket_file(pair, model, bucket)
                if fp is None:
                    print(f"  [WARN] missing {pair}/{model}/B{bucket}")
                    continue
                rows = read_rows(fp)
                if not rows:
                    continue
                sample = rng.sample(rows, min(N_PER_BUCKET, len(rows)))
                for r in sample:
                    out_rows.append({
                        "pair": pair, "model": model, "bucket": f"B{bucket}",
                        "row_id": r.get("id", ""),
                        "src": r.get("src", ""), "ref": r.get("ref", ""), "hyp": r.get("hyp", ""),
                    })
        out_path = OUT_DIR / f"{pair}.csv"
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["pair", "model", "bucket", "row_id", "src", "ref", "hyp"])
            writer.writeheader()
            writer.writerows(out_rows)
        print(f"  {pair}: {len(out_rows)} sampled rows -> {out_path}")


if __name__ == "__main__":
    main()
