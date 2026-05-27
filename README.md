# GRAD: Gradient of Representational Adequacy with Degradation for NMT

Evaluation framework for assessing Neural Machine Translation quality across sentence-length buckets using the GRAD-v3 metric.

## Repository Structure

```
GRAD/
├── data/
│   ├── en-fr/          # English–French parallel data (train/val/test)
│   └── en-hi/          # English–Hindi parallel data (train/val/test)
├── results/
│   ├── results_eng_fre/predictions/zeroshot/<model>/   # EN→FR predictions
│   ├── results_eng_hin/predictions/zeroshot/<model>/   # EN→HI predictions
│   ├── results_fre_eng/predictions/zeroshot/<model>/   # FR→EN predictions
│   └── results_hin_eng/predictions/zeroshot/<model>/   # HI→EN predictions
├── scripts/
│   ├── run_zeroshot.py         # Zero-shot NMT evaluation pipeline
│   ├── calculate_grad_v3.py    # GRAD-v3 score computation
│   ├── grad_ablation.py        # Ablation study across 8 metric variants
│   ├── grad_stats.py           # Statistical analysis (BLEU/chrF/significance)
│   └── run_all_grad.py         # Batch runner for all directions × scripts
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+.

## Data Format

Parallel text files: one sentence per line. Prediction TSV files must have the header:

```
id  bucket  role  src  ref  hyp  src_len
```

Bucket assignments: B1 (1–5 tokens), B2 (6–10), B3 (11–15), B4 (16–20), B5 (21+).

## Scripts

### `run_zeroshot.py` — Zero-shot NMT Evaluation

Runs zero-shot translation across all five sentence-length buckets for one or more models. Interactive wizard collects language pair, model selection, data paths, and output directory at runtime.

**Models supported:** `nllb`, `mbart`, `mt5`, `m2m100`, `longt5`

```bash
python scripts/run_zeroshot.py
```

Outputs per model:
- `predictions/zeroshot/<model>/<model>_B{1-5}.tsv` — source/reference/hypothesis rows
- `zeroshot_<model>.json` — BLEU/chrF++/TER scores per bucket
- `zeroshot_scores.tsv`, `zeroshot_long.tsv` — aggregated score tables
- `plots/zeroshot_<metric>.png` — bar charts per metric

### `calculate_grad_v3.py` — GRAD-v3 Score

Computes GRAD-v3 scores from B1–B5 prediction TSV files and ranks systems.

```bash
python scripts/calculate_grad_v3.py \
    --model-dirs results/results_eng_hin/predictions/zeroshot/nllb \
                 results/results_eng_hin/predictions/zeroshot/mbart \
    --lang-pair en-hi --split eng_hin --out-dir grad_results

python scripts/calculate_grad_v3.py \
    --root results/ --lang-pair en-hi --split eng_hin --out-dir grad_results
```

Output: `<out-dir>/<lang_pair>_<split>_grad_scores.txt`

### `grad_ablation.py` — Ablation Study

Tests 8 metric variants (GRAD-v1 through GRAD-univ) to isolate the effect of each fix (adaptive SSC, relative slope, cube-root scaling, LP-aware scale, bidirectional PCS).

```bash
python scripts/grad_ablation.py \
    --model-dirs results/results_eng_hin/predictions/zeroshot/nllb \
                 results/results_eng_hin/predictions/zeroshot/mbart \
    --lang-pair en-hi --split eng_hin --out-dir grad_results
```

Output: `<out-dir>/<lang_pair>_<split>_ablation.txt`

### `grad_stats.py` — Statistical Analysis

Computes BLEU/chrF per bucket, Spearman/Kendall rank correlations between GRAD and BLEU/chrF, pairwise bootstrap significance tests, and Wilcoxon signed-rank tests.

```bash
python scripts/grad_stats.py \
    --model-dirs results/results_eng_hin/predictions/zeroshot/nllb \
                 results/results_eng_hin/predictions/zeroshot/mbart \
    --lang-pair en-hi --split eng_hin --out-dir grad_results
```

Output: `<out-dir>/<lang_pair>_<split>_stats.txt`

### `run_all_grad.py` — Batch Runner

Runs all three analysis scripts across all four translation directions (EN↔HI, EN↔FR) using the existing prediction files in `results/`.

```bash
python scripts/run_all_grad.py
```

Outputs go to `grad_results/`. Already-completed files are skipped.

## GRAD-v3 Formula

```
GRAD = (PowerMean_p=2 × PCS × Floor)^(1/3)
```

- **PowerMean**: quadratic mean of per-bucket G-scores
- **PCS** (Profile Consistency Score): bidirectional slope penalty — penalises both degrading and improving length profiles
- **Floor**: minimum per-bucket G-score (stability anchor)
- **G(c,k)**: weighted harmonic mean of PFD, SSC (adaptive n-gram), and MSD for bucket k
- **LSI** (Length Sensitivity Index): diagnostic — `(G_B5 − G_B1) / max(|G_B5|, |G_B1|)`

## Language Pair SSC Scaling

| Target morphology | B1–B2 | B3   | B4–B5 |
|-------------------|-------|------|-------|
| Analytic (EN/FR/HI) | ×1.0 | ×1.0 | ×1.0 |
| Complex/agglutinative (Sanskrit etc.) | ×1.0 | ×1.5 | ×2.5 |
