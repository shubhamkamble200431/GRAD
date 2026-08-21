
"""
WMT Zero-Shot Test Builder

Creates LOW/MEDIUM/HIGH bucketed test sets only, written directly to the
canonical <ROOT>/data/<TIER>/<pair>/ layout that run_batch.py reads
(no intermediate <pair>/<tier> copy — that redundant duplicate-storage
pattern was eliminated when this repo was restructured into GRAD_rebuttal).

Raw source parquet corpora are expected under <ROOT>/data/raw/<pair>/ —
place the shards there before running for a pair not yet built.

Buckets:
B1: 1-10
B2: 11-20
...
B9: 81-90
B10: 91+

Resource sizes:
LOW    = 1000 / bucket (10k total)
MEDIUM = 2000 / bucket (20k total)
HIGH   = 4000 / bucket (40k total)

Policy:
- Count forward and reverse distributions first.
- Generate bucket_statistics.csv
- Generate resource_feasibility.txt
- If pair passes HIGH -> create LOW+MEDIUM+HIGH
- Else if pair passes MEDIUM -> create LOW+MEDIUM
- Else if pair passes LOW -> create LOW
- Else skip.
- Reverse direction is re-bucketed using new source language.
"""

import random
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

ROOT = r"/media/kpdubey/8.0 TB Volume/Shubham/LCS/GRAD_rebuttal"
RAW_DIR   = Path(ROOT) / "data" / "raw"
TIERS_DIR = Path(ROOT) / "data"

LANG_PAIRS = [
    "cs-en", "de-en", "fr-de", "ru-en", "fr-en"
]

# Map internal lang codes to output file extensions
EXT_MAP = {"cs": "cze"}

# Pairs where the parquet file has language keys stored under the wrong label.
# Maps: pair_name -> {intended_lang: actual_parquet_key}
PARQUET_KEY_REMAP = {
    "fr-de": {"fr": "de", "de": "fr"},  # parquet 'de' key holds French, 'fr' holds German
}

SEED = 42
BATCH_SIZE = 50000

RESOURCES = {
    "low": 1000,
    "medium": 2000,
    "high": 4000
}

BUCKETS = [f"B{i}" for i in range(1,11)]

def toklen(x):
    return len(str(x).split())

def bucket(n):
    if n <= 10: return "B1"
    if n <= 20: return "B2"
    if n <= 30: return "B3"
    if n <= 40: return "B4"
    if n <= 50: return "B5"
    if n <= 60: return "B6"
    if n <= 70: return "B7"
    if n <= 80: return "B8"
    if n <= 90: return "B9"
    return "B10"

def iter_rows(parquet_files):
    for pf in parquet_files:
        pfile = pq.ParquetFile(pf)
        for batch in pfile.iter_batches(batch_size=BATCH_SIZE):
            df = batch.to_pandas()

            if "translation" not in df.columns:
                raise RuntimeError(
                    f"{pf} missing translation column"
                )

            for tr in df["translation"]:
                yield tr

def count_direction(files, src, tgt, reverse=False, key_remap=None):
    counts = {b:0 for b in BUCKETS}
    total = 0

    for tr in iter_rows(files):
        src_key = key_remap.get(src, src) if key_remap else src
        tgt_key = key_remap.get(tgt, tgt) if key_remap else tgt
        s = tr[tgt_key] if reverse else tr[src_key]
        counts[bucket(toklen(s))] += 1
        total += 1

    return counts, total

def pass_level(counts, threshold):
    return all(v >= threshold for v in counts.values())

def collect_examples(files, src, tgt, required, reverse=False, key_remap=None):

    random.seed(SEED)

    store = {b:[] for b in BUCKETS}

    for tr in iter_rows(files):

        src_key = key_remap.get(src, src) if key_remap else src
        tgt_key = key_remap.get(tgt, tgt) if key_remap else tgt
        s = tr[tgt_key] if reverse else tr[src_key]
        t = tr[src_key] if reverse else tr[tgt_key]

        b = bucket(toklen(s))

        if len(store[b]) < required:
            store[b].append((s,t))

        if all(len(v) >= required for v in store.values()):
            break

    return store

def write_test(store, outdir, src_lang, tgt_lang):

    outdir.mkdir(parents=True, exist_ok=True)

    rows = []

    for b in BUCKETS:
        rows.extend(store[b])

    random.shuffle(rows)

    src_ext = EXT_MAP.get(src_lang, src_lang)
    tgt_ext = EXT_MAP.get(tgt_lang, tgt_lang)

    with open(outdir / f"test.{src_ext}", "w", encoding="utf-8") as fs, \
         open(outdir / f"test.{tgt_ext}", "w", encoding="utf-8") as ft:

        for s,t in rows:
            fs.write(str(s).strip() + "\n")
            ft.write(str(t).strip() + "\n")

def create_resource_set(files, src, tgt, resource, reverse=False, key_remap=None):

    required = RESOURCES[resource]

    store = collect_examples(
        files,
        src,
        tgt,
        required,
        reverse,
        key_remap,
    )

    return store

def main():

    stats = []
    accepted = []

    print("PHASE 1: COUNTING")

    for pair in LANG_PAIRS:

        src, tgt = pair.split("-")

        files = list((RAW_DIR/pair).glob("*.parquet"))

        if not files:
            continue

        key_remap = PARQUET_KEY_REMAP.get(pair)

        f_counts, total = count_direction(
            files, src, tgt, False, key_remap
        )

        low_pass = pass_level(f_counts, 1000)
        medium_pass = pass_level(f_counts, 2000)
        high_pass = pass_level(f_counts, 4000)

        stats.append({
            "pair": pair,
            "direction": "forward",
            **f_counts,
            "total": total,
            "low_pass": low_pass,
            "medium_pass": medium_pass,
            "high_pass": high_pass
        })

        accepted.append(
            (pair, low_pass, medium_pass, high_pass)
        )

        r_counts, total = count_direction(
            files, src, tgt, True, key_remap
        )

        stats.append({
            "pair": f"{tgt}-{src}",
            "direction": "reverse",
            **r_counts,
            "total": total,
            "low_pass": pass_level(r_counts,1000),
            "medium_pass": pass_level(r_counts,2000),
            "high_pass": pass_level(r_counts,4000)
        })

    pd.DataFrame(stats).to_csv(
        "bucket_statistics.csv",
        index=False
    )

    with open(
        "resource_feasibility.txt",
        "w",
        encoding="utf-8"
    ) as f:

        for pair,low,med,high in accepted:
            f.write(f"{pair}\n")
            f.write(f"LOW    : {low}\n")
            f.write(f"MEDIUM : {med}\n")
            f.write(f"HIGH   : {high}\n")
            f.write("-"*50 + "\n")

    print("PHASE 2: BUILDING TEST SETS")

    for pair, low, med, high in accepted:

        if not low:
            print(f"Skipping {pair}")
            continue

        src, tgt = pair.split("-")

        files = list((RAW_DIR/pair).glob("*.parquet"))

        levels = []

        if high:
            levels = ["low","medium","high"]
        elif med:
            levels = ["low","medium"]
        else:
            levels = ["low"]

        print(f"{pair} -> {levels}")

        key_remap = PARQUET_KEY_REMAP.get(pair)

        for level in levels:

            forward_store = create_resource_set(
                files, src, tgt, level, False, key_remap
            )

            write_test(
                forward_store,
                TIERS_DIR/level.upper()/pair,
                src,
                tgt
            )

            reverse_store = create_resource_set(
                files, src, tgt, level, True, key_remap
            )

            write_test(
                reverse_store,
                TIERS_DIR/level.upper()/f"{tgt}-{src}",
                tgt,
                src
            )

    print("DONE")

if __name__ == "__main__":
    main()
