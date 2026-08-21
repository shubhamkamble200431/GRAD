# GRAD: Gradient of Representational Adequacy with Degradation

**A length-stratified evaluation framework for measuring zero-shot Neural Machine
Translation quality degradation across sentence-length buckets.**

This repository accompanies the rebuttal materials for GRAD and contains the full
data-construction, zero-shot-inference, and scoring pipeline used to produce all
reported numbers: bucketed test-set builders, the multi-model zero-shot batch
runner, the GRAD-v3/PMS scoring scripts, and corpus-level reference-metric
computation (BLEU, chrF, chrF++, TER, METEOR, COMET, BERTScore, BLEURT).

---

## 1. Motivation

Standard corpus-level MT metrics (BLEU, chrF, COMET, ...) report a single scalar
per system, which hides a translation model's most policy-relevant failure mode:
**quality collapsing as sentences get longer.** A system that translates 10-token
sentences well but degrades sharply past 60 tokens can have the same aggregate
BLEU as a system with flat, gracefully-degrading quality — but the two are not
equivalent for deployment. GRAD is designed to separate them.

GRAD partitions each language pair's test set into ten equal-width sentence-length
buckets (**B1**: 1–10 tokens ... **B10**: 91+ tokens), scores a system per bucket
using a blend of three complementary sentence-level signals, and combines the
per-bucket scores into a single number that rewards both *high average quality*
and a *stable (non-degrading) quality profile* across the length spectrum.

## 2. The GRAD-v3 metric

For each bucket *k* and system *c*, GRAD-v3 computes three normalized, 0–1
component scores per sentence, averaged over the bucket:

| Component | What it measures |
|---|---|
| **PFD** (Positional Fidelity Density) | token-level bag overlap between hypothesis and reference, position-aware via reference tri-section |
| **SSC** (Segment Structural Coverage) | n-gram coverage of the hypothesis against reference thirds, with n adapted by bucket (n=3 for short buckets, dropping to n=1 for long ones — short buckets are scored on tighter local structure, long buckets on looser coverage) |
| **MSD** (Minimum String Divergence) | 1 − normalized character-level Levenshtein distance |

These are combined per bucket via a **weighted harmonic mean** *G(c, k)*, with
weights set adaptively from the relative variance of each component (falls back
to equal weighting when a bucket has too few stable samples, `MIN_STABLE = 20`).

The ten per-bucket scores *G(c, 1..10)* are then combined into the final score:

```
GRAD-v3(c) = ( PowerMean_{p=2}(G) × PCS(G) × Floor(G) ) ^ (1/3)
```

- **PowerMean** (p=2): quadratic mean of the active per-bucket scores — rewards
  high average quality, penalizes weak buckets more than a plain mean would.
- **PCS** (Profile Consistency Score): `exp(−γ·|β_early|) × exp(−γ·|β_late|)`,
  γ=4.0, where β_early/β_late are the (mean-normalized) linear-fit slopes of
  *G* over the first 60% and last 60% of buckets (B1–B6 / B5–B10) respectively.
  PCS is **bidirectional** — it penalizes both a *degrading* profile (quality
  falling off with length, the classic failure mode) and an *improving* profile
  (also a form of profile instability, and often a zero-shot domain artifact).
- **Floor**: the minimum *G* score among buckets with enough samples to be
  statistically stable — a single catastrophic bucket bounds the whole score.
- The final **cube-root** rescaling spreads the combined score back into a
  human-interpretable range while preserving system rankings.

Buckets B1–B10 (10-token bins) are a 2× generalization of the original 5-bucket
(5-token-bin) GRAD-v1 formulation, with the SSC n-gram schedule and PCS slope
windows proportionally rescaled to preserve the same "short buckets scored
tightly, long buckets scored loosely, first/last 60% used for slope" structure.

`scripts/compute_pms.py` reports the Profile Monotonicity Score (R² of an OLS
fit on the per-bucket G-profile) as an independent smoothness diagnostic.

## 3. Repository structure

```
GRAD/
├── data/
│   ├── LOW/<pair>/test.<src>, test.<tgt>      1,000 sentences / bucket  (10k total)
│   ├── MEDIUM/<pair>/test.<src>, test.<tgt>   2,000 sentences / bucket  (20k total)
│   └── HIGH/<pair>/test.<src>, test.<tgt>     4,000 sentences / bucket  (40k total)
│
├── results/
│   └── LOW|MEDIUM|HIGH/<pair>/results_<src3>_<tgt3>_zeroshot/
│       └── predictions/zeroshot/<model>/<model>_B1..B10.tsv   (id, bucket, role, src, ref, hyp, src_len)
│
├── scripts/
│   ├── calculate_grad_v3.py         GRAD-v3 score + ranking
│   ├── compute_pms.py               Profile Monotonicity Score
│   ├── compute_bleu_only.py         corpus-level BLEU
│   ├── compute_chrf_only.py         corpus-level chrF
│   ├── compute_chrf2_only.py        corpus-level chrF++
│   ├── compute_ter_only.py          corpus-level TER
│   ├── compute_meteor_only.py       corpus-level METEOR
│   ├── compute_comet_only.py        corpus-level COMET
│   ├── compute_bertscore_only.py    corpus-level BERTScore
│   ├── compute_bleurt_only.py       corpus-level BLEURT
│   └── metric_common.py             shared I/O helpers for the compute_*_only scripts
│
├── pairs_config.yaml            per-pair, per-tier language/model configuration
├── run_batch.py                 zero-shot batch runner (resume-safe, OOM-safe)
├── preprocess_all.py            WMT parquet → bucketed LOW/MEDIUM/HIGH test-set builder
└── resume_dgx.sh                SLURM job to fill in incomplete runs on a DGX A100
```

Only the raw prediction TSVs (`<model>_B1..B10.tsv`) are kept under `results/` —
per-run scores, JSON dumps, plots, and aggregated/ablation/report outputs are
not checked in. They are cheap to regenerate from the predictions with the
scripts in §7 and are intentionally left out to keep the repo lean.

Bucket size targets (LOW=1000, MEDIUM=2000, HIGH=4000 per bucket) follow a
strict feasibility policy: a pair is only built at a tier if *every* one of its
10 buckets can hit that count from the source corpus (with one documented
exception — `en-hi`'s HIGH tier, where B9 is capped at 3,062 instead of 4,000
since the IITB source corpus has no more 81–90-token examples available).

## 4. Language pairs and data sources

| Pairs | Source |
|---|---|
| cs-en, de-en, de-fr, en-cs, en-de, en-ru, fr-de, ru-en | WMT19 (`wmt/wmt19` parquet, `translation` struct) |
| en-hi, hi-en | IITB English–Hindi parallel corpus (1.4M pairs) |
| en-fr, fr-en | WMT15 (`wmt/wmt15`, config `fr-en`, 40.8M pairs — Europarl + Common Crawl + News Commentary + UN Corpus + Giga-FrEn) |

All test sets are built by bucketing on the **source-side** token count (10
buckets of 10 tokens, B10 = 91+) and sampling without replacement, seed 42.
Reverse directions (e.g. `hi-en` from `en-hi`'s source) are re-bucketed by the
new source language, not simply mirrored.

## 5. Models evaluated (zero-shot)

| Key | Model |
|---|---|
| `nllb` | facebook/nllb-200-distilled-600M |
| `mbart` | facebook/mbart-large-50-many-to-many-mmt |
| `m2m100` | facebook/m2m100_418M |

(`mt5`/`longt5` are supported by `run_batch.py` but disabled by default in
`pairs_config.yaml`.) Inference: batch size 32 (auto-halved on CUDA OOM, resets
per model/pair), 5 beams, max 400 new tokens, greedy resume from any prior
partial run.

## 6. Setup

```bash
pip install torch transformers sacrebleu pandas numpy pyarrow pyyaml tqdm
# optional, for the extra reference metrics (compute_meteor_only.py, compute_comet_only.py,
# compute_bertscore_only.py, compute_bleurt_only.py):
pip install nltk unbabel-comet bert-score bleurt
```

## 7. Reproducing the pipeline

```bash
# 1. Build bucketed test sets from raw parquet/text sources (see preprocess_all.py
#    docstring — raw corpora are expected under data/raw/<pair>/, fetched fresh
#    from the sources in §4; they are not kept in this repo after tiers are built)
python preprocess_all.py

# 2. Run zero-shot inference for every model × pair × tier
python run_batch.py                              # everything
python run_batch.py --pairs en-hi hi-en           # scope to specific pairs
python run_batch.py --tiers LOW MEDIUM            # scope to specific tiers

# 3. Score with GRAD-v3, per pair (reads predictions/zeroshot/<model>/*.tsv under --root)
python scripts/calculate_grad_v3.py --root results/LOW/en-hi/results_eng_hin_zeroshot --lang-pair en-hi
python scripts/compute_pms.py       --root results/LOW/en-hi/results_eng_hin_zeroshot --lang-pair en-hi

# 4. Corpus-level reference metrics, run individually (default: all tiers/pairs/models)
python scripts/compute_bleu_only.py
python scripts/compute_chrf_only.py
python scripts/compute_chrf2_only.py
python scripts/compute_ter_only.py
python scripts/compute_meteor_only.py
python scripts/compute_comet_only.py
python scripts/compute_bertscore_only.py
python scripts/compute_bleurt_only.py
# each accepts --tiers / --pairs / --models / --workers to scope the run, e.g.:
python scripts/compute_bleu_only.py --tiers LOW --pairs en-hi hi-en
```

`calculate_grad_v3.py` and `compute_pms.py` take a `--root` pointing at a
`results_*_zeroshot/` directory (or explicit `--model-dirs`) and write a
`<lang-pair>_<split>_grad_scores.txt` / PMS report into `--out-dir`
(`./grad_results` by default). The `compute_*_only.py` scripts read directly
from `results/<TIER>/<pair>/results_*_zeroshot/predictions/zeroshot/<model>/*.tsv`
and write their own `<metric>_scores.txt` / `.tsv` output — pass `--help` to
any of them for the full flag list.

`run_batch.py` is resume-safe by default: every individual `<model>_B1..B10.tsv`
is checked before re-running inference, so a killed/OOM'd/interrupted job picks
up exactly where it left off with `--force` the only way to force a clean rerun.

## 8. Citation

If you use this evaluation framework, please cite the GRAD paper (rebuttal
version — citation details to be finalized on acceptance).
