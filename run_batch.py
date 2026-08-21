#!/usr/bin/env python3
"""
run_batch.py  —  Adaptive Segmentation NMT  |  Multi-Pair Batch Runner
=======================================================================
Reads pairs_config.yaml and runs zero-shot evaluation for every language
pair, tier by tier (LOW → MEDIUM → HIGH), pair by pair within each tier.

Usage
-----
  # Run everything:
  python run_batch.py

  # Custom config file:
  python run_batch.py --config my_pairs.yaml

  # Dry-run (print what would run, no inference):
  python run_batch.py --dry-run

  # Run only specific tiers:
  python run_batch.py --tiers LOW MEDIUM

  # Run only specific pairs (any tier):
  python run_batch.py --pairs de-en en-de ru-en

  # Force re-run even if output already exists (also disables bucket-level resume):
  python run_batch.py --force

Resume behavior (default, always on unless --force)
-----------------------------------------------------
  - Pair-level fast-skip: a pair is skipped entirely only after verifying every
    model x every individual B1..B10 prediction TSV on disk has the expected row
    count (see all_buckets_done) AND zeroshot_scores.tsv exists. This is NOT just
    a check that the summary file or the predictions/ folder is present — every
    bucket file is opened and its row count checked.
  - Bucket-level (within a pair that isn't fully verified done): each model x
    bucket (B1..B10) prediction TSV is checked individually via bucket_tsv_valid.
    If predictions/zeroshot/<model>/<model>_<bucket>.tsv already has the expected
    number of rows, that bucket's inference is skipped and its saved hypotheses
    are reused to (re)compute metrics. If ALL buckets for a model are already
    present, that model is never even loaded onto the GPU.
    This lets an interrupted run (crash, OOM, kill) pick back up mid-pair or
    mid-model, redoing only the specific B1..B10 buckets that are actually missing.

OOM backoff (always on, no flag needed)
-----------------------------------------------------
  If a generate() call hits a CUDA OOM, the translator halves its batch_size,
  clears the CUDA cache, and retries the failing chunk (split in two) at the
  smaller size. This reduction lives only on that translator instance — since a
  new translator is built fresh (at the configured inference_batch_size) for
  every model and every pair, batch_size always resets to the default when you
  move to a different model or a different dataset pair.

Input layout (built by preprocess_all.py / build_iitb_tiers.py / build_fr_en_tiers.py)
----------------------------------------------------------------------------------------
  <root>/data/<tier>/<pair>/test.<src_ext>
  <root>/data/<tier>/<pair>/test.<tgt_ext>

Output layout
-------------
  <root>/results/<tier>/<pair>/results_<src>_<tgt>_zeroshot/
      config_used.json
      bucket_stats.json
      zeroshot_<model>.json
      zeroshot_scores.tsv       ← wide format (one row per model)
      zeroshot_long.tsv         ← long format (one row per model×bucket×metric)
      predictions/zeroshot/<model>/<model>_<bucket>.tsv
      plots/zeroshot_bleu.png
      plots/zeroshot_chrfpp.png
      plots/zeroshot_ter.png

  <root>/results/SUMMARY/
      all_pairs_zeroshot_long.tsv   ← merged long TSV across ALL pairs
      all_pairs_zeroshot_wide.tsv   ← merged wide TSV across ALL pairs
"""

import argparse
import csv
import gc
import json
import logging
import os
import random
import sys
import time
import traceback
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Optional

# Must be set before transformers/tensorflow/protobuf get imported anywhere.
# transformers probes for TF/Flax availability at import time even for
# PyTorch-only model loading (e.g. AutoModelForSeq2SeqLM.from_pretrained for
# NLLB), which is enough to trigger a native-protobuf ABI segfault in this
# environment — same root cause documented in scripts/metric_common.py.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

try:
    import yaml
except ImportError:
    print("PyYAML not found. Run:  pip install pyyaml")
    sys.exit(1)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# ─── Global model registry (populated per pair) ───────────────────────────────
MODEL_REGISTRY: dict[str, dict] = {}

# ─── Bucket definitions ───────────────────────────────────────────────────────
BUCKETS: dict[str, tuple[int, int]] = {
    "B1":  (1,  10), "B2":  (11, 20), "B3":  (21, 30), "B4":  (31, 40), "B5":  (41,  50),
    "B6":  (51, 60), "B7":  (61, 70), "B8":  (71, 80), "B9":  (81, 90), "B10": (91, int(1e9)),
}
BUCKET_LABELS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10"]
BUCKET_RANGE  = {
    "B1": "1–10", "B2": "11–20", "B3": "21–30", "B4": "31–40", "B5":  "41–50",
    "B6": "51–60", "B7": "61–70", "B8": "71–80", "B9": "81–90", "B10": "91+",
}

METRIC_LABELS = {"bleu": "BLEU", "chrfpp": "chrF++", "ter": "TER (↓)"}
METRICS       = ["bleu", "chrfpp", "ter"]
COLOR_ZS      = "#8E44AD"

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_yaml_config(yaml_path: Path) -> dict:
    with open(yaml_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_data_paths(pcfg: dict, root: Path, tier_name: str) -> dict:
    """
    Resolve test src+tgt paths for a pair config entry.
    Zero-shot evaluation uses the test set only.

    Explicit absolute paths (test_src, test_tgt) always win.
    Otherwise auto-derives:
      <root>/data/<tier>/<pair>/test.<src_ext>
      <root>/data/<tier>/<pair>/test.<tgt_ext>
    """
    pair_dir = root / "data" / tier_name / pcfg["pair"]
    src_ext  = pcfg.get("src_ext", pcfg["src_lang"][:2].lower())
    tgt_ext  = pcfg.get("tgt_ext", pcfg["tgt_lang"][:2].lower())

    def _p(key_override: str, ext: str) -> Path:
        if key_override in pcfg:
            p = Path(pcfg[key_override])
            if not p.exists():
                raise FileNotFoundError(f"Explicit path not found: {p}")
            return p
        candidate = pair_dir / f"test.{ext}"
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"Cannot find data file for {pcfg['pair']} (test.{ext}). "
            f"Tried: {candidate}"
        )

    return {
        "test_src": str(_p("test_src", src_ext)),
        "test_tgt": str(_p("test_tgt", tgt_ext)),
    }


def build_pair_cfg(pcfg: dict, global_cfg: dict, root: Path,
                   tier_name: str, paths: dict) -> dict:
    """Assemble the full runtime config dict for one pair."""
    selected = global_cfg.get("models", ["nllb", "mbart", "mt5", "m2m100", "longt5"])
    cfg = {
        "models":                   selected,
        "zero_shot_samples":        global_cfg.get("zero_shot_samples", 4000),
        "inference_batch_size":     global_cfg.get("inference_batch_size", 4),
        "inference_max_new_tokens": global_cfg.get("inference_max_new_tokens", 400),
        "num_beams":                global_cfg.get("num_beams", 5),
        "device":                   global_cfg.get("device", "auto"),
        "seed":                     global_cfg.get("seed", 42),
        "src_lang_name":            pcfg["src_lang"],
        "tgt_lang_name":            pcfg["tgt_lang"],
        "tier":                     tier_name,
        "pair":                     pcfg["pair"],
    }
    # Lang codes for every model
    for mk in ["nllb", "mbart", "mt5", "m2m100", "longt5"]:
        for side in ["src", "tgt"]:
            key = f"{mk}_{side}"
            if key in pcfg:
                cfg[key] = pcfg[key]
    cfg.update(paths)

    src3  = pcfg["src_lang"][:3].lower()
    tgt3  = pcfg["tgt_lang"][:3].lower()
    cfg["output_dir"] = str(
        root / "results" / tier_name / pcfg["pair"] / f"results_{src3}_{tgt3}_zeroshot"
    )
    return cfg


# ══════════════════════════════════════════════════════════════════════════════
#  TRANSLATOR CLASSES  (unchanged from original)
# ══════════════════════════════════════════════════════════════════════════════

def _is_oom_error(e: Exception) -> bool:
    """True for CUDA/CPU out-of-memory errors, across torch versions."""
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(e, oom_cls):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


class BaseTranslator:
    """
    Subclasses implement `_generate_chunk(self, batch)` for exactly one batch
    (encode -> generate -> decode). This base class owns:
      - chunking the full sentence list by `self.batch_size`
      - OOM backoff: on a CUDA OOM, halves `self.batch_size`, clears the cache,
        and retries the failing chunk (split in half) at the smaller size.

    `self.batch_size` is instance state seeded from the run config's default
    in each subclass's __init__. Since a fresh translator instance is built
    per model per language pair (see build_translator / run_zero_shot), any
    OOM-driven reduction is local to that one model+pair run and never leaks
    into the next model or the next pair — the default is restored automatically.
    """

    def _generate_chunk(self, batch: list) -> list:
        raise NotImplementedError

    def _generate_chunk_with_oom_retry(self, batch: list) -> list:
        try:
            return self._generate_chunk(batch)
        except Exception as e:
            if not _is_oom_error(e):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            if len(batch) <= 1:
                logger.error("    CUDA OOM at batch_size=1 — cannot reduce further, giving up")
                raise
            new_bs = max(1, self.batch_size // 2)
            if new_bs < self.batch_size:
                logger.warning(f"    CUDA OOM — reducing batch_size {self.batch_size} -> {new_bs} and retrying")
                self.batch_size = new_bs
            mid = max(1, len(batch) // 2)
            return (self._generate_chunk_with_oom_retry(batch[:mid]) +
                    self._generate_chunk_with_oom_retry(batch[mid:]))

    def translate_batch(self, sentences: list) -> list:
        out = []
        i, n = 0, len(sentences)
        pbar = tqdm(total=n, desc="  translate", unit="sent", leave=False, dynamic_ncols=True)
        while i < n:
            bs = max(1, self.batch_size)
            chunk = sentences[i:i + bs]
            out.extend(self._generate_chunk_with_oom_retry(chunk))
            i += len(chunk)
            pbar.update(len(chunk))
        pbar.close()
        return out

    def close(self): pass


class NLLBTranslator(BaseTranslator):
    def __init__(self, mcfg, device, cfg_run):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = AutoTokenizer.from_pretrained(mcfg["hf_name"])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        self.src_lang = mcfg["src_lang"]; self.tgt_lang = mcfg["tgt_lang"]
        self.device = device
        self.batch_size = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams = cfg_run["num_beams"]
        self.forced_bos_id = self.tok.convert_tokens_to_ids(self.tgt_lang)
        if self.forced_bos_id == self.tok.unk_token_id:
            logger.warning(f"    NLLB: '{self.tgt_lang}' not in vocab — check code")

    def _generate_chunk(self, batch):
        self.tok.src_lang = self.src_lang
        enc = self.tok(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            ids = self.model.generate(**enc, forced_bos_token_id=self.forced_bos_id,
                                      max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
        return self.tok.batch_decode(ids, skip_special_tokens=True)


class MBart50Translator(BaseTranslator):
    def __init__(self, mcfg, device, cfg_run):
        from transformers import MBart50TokenizerFast, MBartForConditionalGeneration
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = MBart50TokenizerFast.from_pretrained(mcfg["hf_name"], src_lang=mcfg["src_lang"])
        self.model = MBartForConditionalGeneration.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        if mcfg["tgt_lang"] not in self.tok.lang_code_to_id:
            raise ValueError(f"mBART-50: '{mcfg['tgt_lang']}' not valid.")
        self.tgt_id = self.tok.lang_code_to_id[mcfg["tgt_lang"]]
        self.device = device
        self.batch_size = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams = cfg_run["num_beams"]

    def _generate_chunk(self, batch):
        enc = self.tok(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            ids = self.model.generate(**enc, forced_bos_token_id=self.tgt_id,
                                      max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
        return self.tok.batch_decode(ids, skip_special_tokens=True)


class MT5Translator(BaseTranslator):
    def __init__(self, mcfg, device, cfg_run):
        from transformers import AutoTokenizer, MT5ForConditionalGeneration
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = AutoTokenizer.from_pretrained(mcfg["hf_name"])
        self.model = MT5ForConditionalGeneration.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        self.src_lang = mcfg["src_lang"]; self.tgt_lang = mcfg["tgt_lang"]
        self.device = device
        self.batch_size = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams = cfg_run["num_beams"]

    def _generate_chunk(self, batch):
        prompts = [f"translate {self.src_lang} to {self.tgt_lang}: {s}" for s in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            ids = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
        return self.tok.batch_decode(ids, skip_special_tokens=True)


class M2M100Translator(BaseTranslator):
    def __init__(self, mcfg, device, cfg_run):
        from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = M2M100Tokenizer.from_pretrained(mcfg["hf_name"], src_lang=mcfg["src_lang"])
        self.model = M2M100ForConditionalGeneration.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        self.src_lang = mcfg["src_lang"]; self.tgt_lang = mcfg["tgt_lang"]
        self.device = device
        self.batch_size = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams = cfg_run["num_beams"]
        self.forced_bos_id = self.tok.get_lang_id(self.tgt_lang)

    def _generate_chunk(self, batch):
        self.tok.src_lang = self.src_lang
        enc = self.tok(batch, return_tensors="pt", padding=True,
                       truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            ids = self.model.generate(**enc, forced_bos_token_id=self.forced_bos_id,
                                      max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
        return self.tok.batch_decode(ids, skip_special_tokens=True)


class LongT5Translator(BaseTranslator):
    def __init__(self, mcfg, device, cfg_run):
        from transformers import AutoTokenizer, LongT5ForConditionalGeneration
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = AutoTokenizer.from_pretrained(mcfg["hf_name"])
        self.model = LongT5ForConditionalGeneration.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        self.src_lang = mcfg["src_lang"]; self.tgt_lang = mcfg["tgt_lang"]
        self.device = device
        self.batch_size = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams = cfg_run["num_beams"]

    def _generate_chunk(self, batch):
        prompts = [f"translate {self.src_lang} to {self.tgt_lang}: {s}" for s in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       truncation=True, max_length=4096).to(self.device)
        with torch.no_grad():
            ids = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
        return self.tok.batch_decode(ids, skip_special_tokens=True)


_TYPE_TO_CLASS = {
    "nllb": NLLBTranslator, "mbart50": MBart50Translator,
    "mt5": MT5Translator, "m2m100": M2M100Translator, "longt5": LongT5Translator,
}


def build_model_registry_for_pair(cfg: dict) -> dict:
    selected = cfg["models"]
    reg = {}
    if "nllb"   in selected:
        reg["nllb"]   = {"hf_name": "facebook/nllb-200-distilled-600M",          "type": "nllb",
                         "src_lang": cfg["nllb_src"],   "tgt_lang": cfg["nllb_tgt"],
                         "description": f"NLLB-200 ({cfg['nllb_src']}→{cfg['nllb_tgt']})"}
    if "mbart"  in selected:
        reg["mbart"]  = {"hf_name": "facebook/mbart-large-50-many-to-many-mmt",  "type": "mbart50",
                         "src_lang": cfg["mbart_src"],  "tgt_lang": cfg["mbart_tgt"],
                         "description": f"mBART-50 ({cfg['mbart_src']}→{cfg['mbart_tgt']})"}
    if "mt5"    in selected:
        reg["mt5"]    = {"hf_name": "google/mt5-base",                           "type": "mt5",
                         "src_lang": cfg["mt5_src"],    "tgt_lang": cfg["mt5_tgt"],
                         "description": f"mT5-base ({cfg['mt5_src']}→{cfg['mt5_tgt']})"}
    if "m2m100" in selected:
        reg["m2m100"] = {"hf_name": "facebook/m2m100_418M",                      "type": "m2m100",
                         "src_lang": cfg["m2m100_src"], "tgt_lang": cfg["m2m100_tgt"],
                         "description": f"M2M-100 ({cfg['m2m100_src']}→{cfg['m2m100_tgt']})"}
    if "longt5" in selected:
        reg["longt5"] = {"hf_name": "google/long-t5-tglobal-base",               "type": "longt5",
                         "src_lang": cfg["longt5_src"], "tgt_lang": cfg["longt5_tgt"],
                         "description": f"LongT5 ({cfg['longt5_src']}→{cfg['longt5_tgt']})"}
    return reg


def build_translator(model_key: str, device: torch.device, cfg_run: dict) -> BaseTranslator:
    mcfg = MODEL_REGISTRY[model_key]
    return _TYPE_TO_CLASS[mcfg["type"]](mcfg, device, cfg_run)


def free_model(obj):
    for attr in ("model", "tok"):
        try: delattr(obj, attr)
        except AttributeError: pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════════════════════════
#  DATA UTILITIES  (unchanged from original)
# ══════════════════════════════════════════════════════════════════════════════

def assign_bucket(sentence: str) -> str:
    n = len(sentence.split())
    for b, (lo, hi) in BUCKETS.items():
        if lo <= n <= hi:
            return b
    return "B10"


def load_parallel(src_path: Path, tgt_path: Path) -> list[tuple[str, str]]:
    with open(src_path, encoding="utf-8") as f:
        srcs = [l.rstrip("\n") for l in f]
    with open(tgt_path, encoding="utf-8") as f:
        tgts = [l.rstrip("\n") for l in f]
    assert len(srcs) == len(tgts), f"Mismatch {len(srcs)} vs {len(tgts)}"
    pairs = [(s, t) for s, t in zip(srcs, tgts) if s.strip() and t.strip()]
    logger.info(f"  Loaded {len(pairs):,} pairs  ←  {Path(src_path).name}")
    return pairs


def bucket_pairs(pairs: list, label: str = "") -> dict[str, list]:
    d: dict[str, list] = defaultdict(list)
    for s, t in pairs:
        d[assign_bucket(s)].append((s, t))
    tag = f" ({label})" if label else ""
    logger.info(f"Bucket counts{tag}:")
    for b in BUCKET_LABELS:
        logger.info(f"  {b} [{BUCKET_RANGE[b]}]: {len(d[b]):,}")
    return dict(d)


def balanced_sample(pairs: list, n: int, seed: int) -> list:
    rng = random.Random(seed)
    if not pairs: return []
    if len(pairs) >= n: return rng.sample(pairs, n)
    out = list(pairs) + rng.choices(pairs, k=n - len(pairs))
    rng.shuffle(out)
    return out


def make_balanced_pool(buckets: dict, n: int, seed: int) -> dict:
    logger.info(f"  Balancing → {n} samples/bucket")
    return {b: balanced_sample(buckets.get(b, []), n, seed) for b in BUCKET_LABELS}


# ══════════════════════════════════════════════════════════════════════════════
#  EVALUATION  (unchanged from original)
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(hypotheses: list[str], references: list[str]) -> dict:
    import sacrebleu
    bleu    = sacrebleu.corpus_bleu(hypotheses, [references], smooth_method="exp")
    chrf_pp = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2, beta=2)
    ter     = sacrebleu.corpus_ter(hypotheses, [references])
    return {"bleu": round(bleu.score, 2), "chrfpp": round(chrf_pp.score, 2),
            "ter": round(ter.score, 2), "n": len(hypotheses)}


def bucket_tsv_valid(pred_dir: Path, model_key: str, bname: str, expected_n: int) -> bool:
    """A bucket's predictions are resumable if its TSV exists with the expected row count."""
    p = pred_dir / f"{model_key}_{bname}.tsv"
    if not p.exists():
        return False
    try:
        with open(p, encoding="utf-8") as f:
            n_rows = sum(1 for _ in f) - 1  # minus header
        return n_rows == expected_n
    except Exception:
        return False


def load_bucket_tsv(pred_dir: Path, model_key: str, bname: str):
    """
    Reload a previously-completed bucket's hypotheses (and role) without re-running inference.

    These files are written as raw tab-joined text (see eval_on_pool) with no CSV
    quoting/escaping at all. Real sentences routinely contain literal `"` characters,
    and pandas' default quoting=csv.QUOTE_MINIMAL treats those as CSV quote chars,
    which desyncs the parser a few rows later ("Expected N fields, saw N+1"). Since
    there is no quoting to honor, disable it entirely on read to match how it was written.
    """
    p = pred_dir / f"{model_key}_{bname}.tsv"
    df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    hyps = list(df["hyp"])
    role = df["role"].iloc[0] if len(df) else None
    return hyps, role


def load_bucket_expected_counts(output_dir: Path) -> Optional[dict]:
    """
    Expected per-bucket sentence counts, read from a prior run's bucket_stats.json.
    Used to verify individual TSVs without re-reading/re-tokenizing the full test files.
    Returns None if bucket_stats.json isn't there yet (pair never ran before).
    """
    p = output_dir / "bucket_stats.json"
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            stats = json.load(f)
        return {b: stats.get(b, {}).get("raw_test", 0) for b in BUCKET_LABELS}
    except Exception:
        return None


def all_buckets_done(output_dir: Path, models: list) -> bool:
    """
    True only if, for every model, every one of B1..B10 has its own valid
    prediction TSV on disk (right row count) AND the final zeroshot_scores.tsv
    exists — checked bucket file by bucket file, never inferred from just the
    predictions/ folder being present or a single summary file existing.
    """
    expected = load_bucket_expected_counts(output_dir)
    if not expected:
        return False
    if not (output_dir / "zeroshot_scores.tsv").exists():
        return False
    for mk in models:
        pred_dir = output_dir / "predictions" / "zeroshot" / mk
        for b in BUCKET_LABELS:
            n = expected.get(b, 0)
            if n == 0:
                continue  # this bucket is legitimately empty for this pair/tier
            if not bucket_tsv_valid(pred_dir, mk, b, n):
                return False
    return True


def eval_on_pool(translator_factory, pool, eval_on, model_key, pred_dir, role_tag="test/OOD",
                 in_dist_bkt=None, resume=True):
    """
    Evaluate one model over all buckets.

    `translator_factory` is a zero-arg callable that builds the translator —
    it's only invoked the first time a bucket actually needs fresh inference.
    If every bucket already has a valid prediction TSV on disk (resume=True),
    the model is never loaded at all, saving both load time and GPU memory.
    """
    pred_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    translator = None
    try:
        for bname in eval_on:
            pairs = pool.get(bname, [])
            role  = "train/in-dist" if bname == in_dist_bkt else role_tag
            if not pairs:
                logger.warning(f"    [{model_key}] {bname} empty — skip")
                results[bname] = {"bleu": 0.0, "chrfpp": 0.0, "ter": 999.0, "n": 0, "role": role}
                continue

            srcs, refs = zip(*pairs)
            tsv_path = pred_dir / f"{model_key}_{bname}.tsv"

            if resume and bucket_tsv_valid(pred_dir, model_key, bname, len(srcs)):
                logger.info(f"    [{model_key}] {bname} [{BUCKET_RANGE[bname]}] — "
                           f"{len(srcs)} predictions already on disk, resuming (skip inference)")
                hyps, saved_role = load_bucket_tsv(pred_dir, model_key, bname)
                role = saved_role or role
            else:
                if translator is None:
                    translator = translator_factory()
                logger.info(f"    [{model_key}] {bname} [{BUCKET_RANGE[bname]}] ({role}) — {len(srcs)} sents …")
                hyps = translator.translate_batch(list(srcs))
                with open(tsv_path, "w", encoding="utf-8") as fh:
                    fh.write("id\tbucket\trole\tsrc\tref\thyp\tsrc_len\n")
                    for idx, (s, r, h) in enumerate(zip(srcs, refs, hyps)):
                        fh.write(f"{idx}\t{bname}\t{role}\t{s.replace(chr(9),' ')}\t"
                                 f"{r.replace(chr(9),' ')}\t{h.replace(chr(9),' ')}\t{len(s.split())}\n")

            m = compute_metrics(hyps, list(refs))
            m["role"] = role
            results[bname] = m
            logger.info(f"      BLEU={m['bleu']:.2f}  chrF++={m['chrfpp']:.2f}  TER={m['ter']:.2f}")
    finally:
        if translator is not None:
            free_model(translator)
    return results


def run_zero_shot(zs_pool, model_keys, device, cfg, output_dir, resume=True):
    logger.info("")
    logger.info("=" * 72)
    logger.info("  ZERO-SHOT EVALUATION")
    logger.info(f"  Pair           : {cfg['src_lang_name']} → {cfg['tgt_lang_name']}")
    logger.info(f"  Tier           : {cfg['tier']}")
    bucket_sizes = {b: len(zs_pool.get(b, [])) for b in BUCKET_LABELS}
    logger.info(f"  Sentences/bucket: {next(iter(bucket_sizes.values()))} (total {sum(bucket_sizes.values()):,})")
    logger.info("=" * 72)
    results = {}
    for mk in model_keys:
        if mk not in MODEL_REGISTRY:
            logger.warning(f"  [{mk}] not in registry for this pair — skipping")
            continue
        logger.info(f"\n  ── {mk.upper()}  ({MODEL_REGISTRY[mk]['description']}) ──")
        # inference_batch_size always comes fresh from cfg (the YAML default) here —
        # any OOM-driven reduction lives only on the translator instance built below,
        # so switching model or pair always restarts at the configured default.
        try:
            bm = eval_on_pool(
                lambda mk=mk: build_translator(mk, device, cfg),
                zs_pool, BUCKET_LABELS, mk,
                pred_dir=output_dir / "predictions" / "zeroshot" / mk,
                resume=resume,
            )
            results[mk] = bm
            with open(output_dir / f"zeroshot_{mk}.json", "w") as fh:
                json.dump(bm, fh, indent=2)
        except Exception as e:
            logger.error(f"  [{mk}] FAILED: {e}", exc_info=True)
            results[mk] = {b: {"bleu":0.0,"chrfpp":0.0,"ter":999.0,"n":0,"role":"test"}
                           for b in BUCKET_LABELS}
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  OUTPUT: TSV + PLOTS  (extended with tier/pair columns)
# ══════════════════════════════════════════════════════════════════════════════

def save_zeroshot_tsv(zs_results, output_dir, cfg):
    wide_rows, long_rows = [], []
    for mk, bm in zs_results.items():
        wide_rows.append({
            "tier": cfg["tier"], "pair": cfg["pair"],
            "src_lang": cfg["src_lang_name"], "tgt_lang": cfg["tgt_lang_name"],
            "stage": "zero-shot", "model": mk,
            "model_desc": MODEL_REGISTRY[mk]["description"],
            **{f"{b}_{m}": bm.get(b, {}).get(m, 0.0) for b in BUCKET_LABELS for m in METRICS},
        })
        for bname, metrics in bm.items():
            for metric in METRICS:
                long_rows.append({
                    "tier": cfg["tier"], "pair": cfg["pair"],
                    "src_lang": cfg["src_lang_name"], "tgt_lang": cfg["tgt_lang_name"],
                    "stage": "zero-shot", "model": mk,
                    "eval_bucket": bname, "eval_range": BUCKET_RANGE[bname],
                    "role": metrics.get("role", "test"),
                    "metric": metric, "score": round(metrics.get(metric, 0.0), 2),
                    "n": metrics.get("n", 0),
                })
    pd.DataFrame(wide_rows).to_csv(output_dir / "zeroshot_scores.tsv", sep="\t", index=False)
    pd.DataFrame(long_rows).to_csv(output_dir / "zeroshot_long.tsv",   sep="\t", index=False)
    logger.info("  TSV → zeroshot_scores.tsv  |  zeroshot_long.tsv")
    return pd.DataFrame(wide_rows), pd.DataFrame(long_rows)


def plot_zeroshot(zs_results, model_keys, output_dir, cfg):
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    pair_tag  = f"{cfg['src_lang_name']} → {cfg['tgt_lang_name']}"
    tier_tag  = cfg["tier"]

    active_keys = [mk for mk in model_keys if mk in zs_results]
    if not active_keys:
        return

    for metric in METRICS:
        n_m = len(active_keys)
        x, w = np.arange(n_m), 0.14
        fig, ax = plt.subplots(figsize=(max(10, n_m * 2.5), 5))
        for j, bname in enumerate(BUCKET_LABELS):
            vals   = [zs_results.get(m, {}).get(bname, {}).get(metric, 0) for m in active_keys]
            offset = (j - len(BUCKET_LABELS) / 2) * w + w / 2
            bars = ax.bar(x + offset, vals, w, label=f"{bname} [{BUCKET_RANGE[bname]}]",
                          color=COLOR_ZS, alpha=0.4 + (j / (len(BUCKET_LABELS) - 1)) * 0.55, edgecolor="white", linewidth=0.4)
            for bar, v in zip(bars, vals):
                if v > 0.5:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.3,
                            f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in active_keys], fontsize=11)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=11)
        ax.set_title(f"[{tier_tag}] {pair_tag} — {METRIC_LABELS[metric]}",
                     fontsize=12, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8, ncol=3)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(plots_dir / f"zeroshot_{metric}.png", dpi=150)
        plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY WRITER
# ══════════════════════════════════════════════════════════════════════════════

def write_summary(all_wide: list[pd.DataFrame], all_long: list[pd.DataFrame],
                  summary_dir: Path):
    summary_dir.mkdir(parents=True, exist_ok=True)
    if all_wide:
        pd.concat(all_wide, ignore_index=True).to_csv(
            summary_dir / "all_pairs_zeroshot_wide.tsv", sep="\t", index=False)
    if all_long:
        pd.concat(all_long, ignore_index=True).to_csv(
            summary_dir / "all_pairs_zeroshot_long.tsv", sep="\t", index=False)
    logger.info(f"  Summary TSVs → {summary_dir}")


# ══════════════════════════════════════════════════════════════════════════════
#  SINGLE-PAIR RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_pair(cfg: dict, device: torch.device, resume: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run zero-shot eval for one language pair. Returns (wide_df, long_df)."""
    global MODEL_REGISTRY
    MODEL_REGISTRY = build_model_registry_for_pair(cfg)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config_used.json", "w") as fh:
        json.dump({k: v for k, v in cfg.items()}, fh, indent=2, default=str)

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    logger.info(f"\nLoading test data ({cfg['src_lang_name']} → {cfg['tgt_lang_name']}) …")
    test_pairs = load_parallel(Path(cfg["test_src"]), Path(cfg["test_tgt"]))
    logger.info(f"Total test pairs: {len(test_pairs):,}")

    test_buckets = bucket_pairs(test_pairs, label="test")
    zs_pool      = {b: test_buckets.get(b, []) for b in BUCKET_LABELS}

    stats = {b: {"raw_test": len(zs_pool.get(b, []))} for b in BUCKET_LABELS}
    with open(output_dir / "bucket_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)

    zs_results = run_zero_shot(zs_pool, cfg["models"], device, cfg, output_dir, resume=resume)
    wide_df, long_df = save_zeroshot_tsv(zs_results, output_dir, cfg)
    plot_zeroshot(zs_results, cfg["models"], output_dir, cfg)

    return wide_df, long_df


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN BATCH LOOP
# ══════════════════════════════════════════════════════════════════════════════

def resolve_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def main():
    parser = argparse.ArgumentParser(
        description="Batch zero-shot NMT evaluation across all language pairs."
    )
    parser.add_argument("--config",  default="pairs_config.yaml",
                        help="Path to pairs_config.yaml (default: pairs_config.yaml)")
    parser.add_argument("--tiers",   nargs="*", default=None,
                        help="Only run these tiers  e.g. --tiers LOW MEDIUM")
    parser.add_argument("--pairs",   nargs="*", default=None,
                        help="Only run these pairs  e.g. --pairs de-en en-de")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would run without executing inference")
    parser.add_argument("--force",   action="store_true",
                        help="Re-run even if output already exists (skip_if_done is ignored)")
    args = parser.parse_args()

    yaml_path = Path(args.config)
    if not yaml_path.exists():
        logger.error(f"Config file not found: {yaml_path}")
        sys.exit(1)

    raw = load_yaml_config(yaml_path)
    global_cfg = raw.get("global", {})
    root       = Path(global_cfg["root_dir"])
    skip_done  = global_cfg.get("skip_if_done", True) and not args.force

    device = resolve_device(global_cfg.get("device", "auto"))
    logger.info(f"Device : {device}")
    logger.info(f"Root   : {root}")

    # Collect ordered (tier_name, pair_cfg) list
    tier_list = raw.get("tiers", [])
    work_items: list[tuple[str, dict]] = []
    for tier_block in tier_list:
        tier_name = tier_block["name"]
        if args.tiers and tier_name not in args.tiers:
            continue
        for pcfg in tier_block.get("pairs", []):
            if args.pairs and pcfg["pair"] not in args.pairs:
                continue
            work_items.append((tier_name, pcfg))

    if not work_items:
        logger.warning("No pairs matched the filters. Nothing to do.")
        sys.exit(0)

    logger.info(f"\nPairs to process ({len(work_items)} total):")
    for tier_name, pcfg in work_items:
        logger.info(f"  [{tier_name}]  {pcfg['pair']}  "
                    f"({pcfg['src_lang']} → {pcfg['tgt_lang']})")

    if args.dry_run:
        logger.info("\n[DRY RUN] — no inference performed.")
        sys.exit(0)

    # ── Run each pair ────────────────────────────────────────────────────────
    all_wide: list[pd.DataFrame] = []
    all_long: list[pd.DataFrame] = []
    completed, failed = [], []

    total   = len(work_items)
    summary_dir = root / "results" / "SUMMARY"

    for idx, (tier_name, pcfg) in enumerate(work_items, 1):
        pair_label = f"[{tier_name}] {pcfg['pair']}"
        logger.info("")
        logger.info("▓" * 72)
        logger.info(f"  PAIR {idx}/{total} : {pair_label}")
        logger.info("▓" * 72)

        # Resolve paths
        try:
            paths = resolve_data_paths(pcfg, root, tier_name)
        except FileNotFoundError as e:
            logger.error(f"  ✗ Skipping {pair_label} — {e}")
            failed.append(pair_label)
            continue

        cfg = build_pair_cfg(pcfg, global_cfg, root, tier_name, paths)
        out_dir = Path(cfg["output_dir"])

        # Skip-if-done check — verified against each individual B1..B10 prediction
        # TSV for every model, not just the presence of a summary file/folder.
        if skip_done and all_buckets_done(out_dir, cfg["models"]):
            logger.info(f"  ✓ All {len(cfg['models'])} model(s) × B1-B10 verified complete on disk — skipping  ({out_dir})")
            # Still load the existing TSV into summary
            try:
                w = pd.read_csv(out_dir / "zeroshot_scores.tsv", sep="\t")
                l = pd.read_csv(out_dir / "zeroshot_long.tsv",   sep="\t")
                all_wide.append(w); all_long.append(l)
                completed.append(pair_label)
            except Exception:
                pass
            continue

        t0 = time.time()
        try:
            wide_df, long_df = run_pair(cfg, device, resume=not args.force)
            all_wide.append(wide_df)
            all_long.append(long_df)
            completed.append(pair_label)
            elapsed = time.time() - t0
            logger.info(f"  ✓ {pair_label} done in {elapsed/60:.1f} min")
        except Exception as e:
            logger.error(f"  ✗ {pair_label} FAILED:\n{traceback.format_exc()}")
            failed.append(pair_label)

        # Write running summary after every pair so results are never lost
        write_summary(all_wide, all_long, summary_dir)

    # ── Final report ─────────────────────────────────────────────────────────
    logger.info("")
    logger.info("═" * 72)
    logger.info("  BATCH COMPLETE")
    logger.info(f"  Completed : {len(completed)}/{total}")
    for p in completed: logger.info(f"    ✓ {p}")
    if failed:
        logger.info(f"  Failed    : {len(failed)}")
        for p in failed: logger.info(f"    ✗ {p}")
    logger.info(f"  Summary   : {summary_dir}")
    logger.info("═" * 72)


if __name__ == "__main__":
    main()
