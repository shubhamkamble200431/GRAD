_RUNTIME = {
    "models":                   ["nllb", "mbart", "mt5", "m2m100", "longt5"],
    "zero_shot_samples":        4000,
    "inference_batch_size":     32,
    "inference_max_new_tokens": 400,
    "num_beams":                5,
    "device":                   "auto",
    "seed":                     42,
}

import gc
import json
import logging
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


NLLB_LANG_HINTS: dict[str, str] = {
    "hindi": "hin_Deva", "sanskrit": "san_Deva", "english": "eng_Latn",
    "french": "fra_Latn", "german": "deu_Latn", "spanish": "spa_Latn",
    "chinese": "zho_Hans", "arabic": "arb_Arab", "bengali": "ben_Beng",
    "tamil": "tam_Taml", "telugu": "tel_Telu", "marathi": "mar_Deva",
    "urdu": "urd_Arab", "punjabi": "pan_Guru", "gujarati": "guj_Gujr",
    "kannada": "kan_Knda", "malayalam": "mal_Mlym", "odia": "ory_Orya",
    "nepali": "npi_Deva", "sinhala": "sin_Sinh", "thai": "tha_Thai",
    "russian": "rus_Cyrl", "portuguese": "por_Latn", "italian": "ita_Latn",
    "dutch": "nld_Latn", "turkish": "tur_Latn", "korean": "kor_Hang",
    "japanese": "jpn_Jpan", "swahili": "swh_Latn",
}
MBART_LANG_HINTS: dict[str, str] = {
    "hindi": "hi_IN", "english": "en_XX", "french": "fr_XX", "german": "de_DE",
    "spanish": "es_XX", "chinese": "zh_CN", "arabic": "ar_AR", "bengali": "bn_IN",
    "tamil": "ta_IN", "telugu": "te_IN", "marathi": "mr_IN", "urdu": "ur_PK",
    "gujarati": "gu_IN", "kannada": "kn_IN", "malayalam": "ml_IN",
    "nepali": "ne_NP", "sinhala": "si_LK", "thai": "th_TH", "russian": "ru_RU",
    "portuguese": "pt_XX", "italian": "it_IT", "dutch": "nl_XX", "turkish": "tr_TR",
    "korean": "ko_KR", "japanese": "ja_XX", "swahili": "sw_KE",
    "vietnamese": "vi_VN", "romanian": "ro_RO", "polish": "pl_PL",
}
MT5_LANG_HINTS: dict[str, str]    = {k: k.capitalize() for k in NLLB_LANG_HINTS}
M2M100_LANG_HINTS: dict[str, str] = {
    "hindi": "hi", "sanskrit": "sa", "english": "en", "french": "fr",
    "german": "de", "spanish": "es", "chinese": "zh", "arabic": "ar",
    "bengali": "bn", "tamil": "ta", "telugu": "te", "marathi": "mr",
    "urdu": "ur", "punjabi": "pa", "gujarati": "gu", "kannada": "kn",
    "malayalam": "ml", "odia": "or", "nepali": "ne", "sinhala": "si",
    "thai": "th", "russian": "ru", "portuguese": "pt", "italian": "it",
    "dutch": "nl", "turkish": "tr", "korean": "ko", "japanese": "ja",
    "swahili": "sw", "vietnamese": "vi", "romanian": "ro", "polish": "pl",
}
LONGT5_LANG_HINTS: dict[str, str] = {k: k.capitalize() for k in NLLB_LANG_HINTS}


def _hint(name: str, table: dict) -> str:
    return table.get(name.strip().lower(), "")

def _ask(prompt_text: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt_text}{suffix}: ").strip()
    return val if val else default

def _ask_path(label: str) -> Path:
    while True:
        raw = input(f"  {label}: ").strip()
        if not raw:
            print("  ✗ Path cannot be empty.")
            continue
        p = Path(raw)
        if not p.exists():
            print(f"  ✗ Not found: {p}")
            continue
        return p

def _print_lang_table(table: dict, title: str, cols: int = 3):
    print(f"\n  {title}:")
    items = sorted(table.items())
    col_w = max(len(f"{k}: {v}") for k, v in items) + 4
    for i, (k, v) in enumerate(items):
        end = "\n" if (i + 1) % cols == 0 or i == len(items) - 1 else ""
        print(f"    {f'{k}: {v}':<{col_w}}", end=end)
    print()


def collect_config() -> dict:
    print("\n" + "=" * 68)
    print("  Adaptive Segmentation NMT — Zero-Shot Setup Wizard")
    print("=" * 68)

    ALL_MODELS = ["nllb", "mbart", "mt5", "m2m100", "longt5"]
    print("\n── Model selection ──────────────────────────────────────────────")
    print("  nllb    — NLLB-200 Distilled 600M  (facebook/nllb-200-distilled-600M)")
    print("  mbart   — mBART-50 many-to-many    (facebook/mbart-large-50-many-to-many-mmt)")
    print("  mt5     — mT5-base                 (google/mt5-base)")
    print("  m2m100  — M2M-100 418M             (facebook/m2m100_418M)")
    print("  longt5  — LongT5-base              (google/long-t5-tglobal-base)")
    raw_models = input("\n  Models [all]: ").strip()
    selected_models = list(ALL_MODELS) if not raw_models else [
        m.strip().lower() for m in raw_models.replace(",", " ").split()
    ]
    invalid = [m for m in selected_models if m not in ALL_MODELS]
    if invalid:
        print(f"  ✗ Unknown: {invalid}")
        sys.exit(1)
    print(f"  ✓ Selected: {selected_models}")

    print("\n── Language pair ────────────────────────────────────────────────")
    src_name = _ask("Source language name").strip()
    tgt_name = _ask("Target language name").strip()
    if not src_name or not tgt_name:
        print("✗ Names cannot be empty.")
        sys.exit(1)

    lang_codes: dict[str, str] = {}

    if "nllb" in selected_models:
        print("\n── NLLB-200 codes  (format: iso3_Script4)  ──────────────────────")
        _print_lang_table(NLLB_LANG_HINTS, "Common codes")
        lang_codes["nllb_src"] = _ask(f"  NLLB src for '{src_name}'", _hint(src_name, NLLB_LANG_HINTS))
        lang_codes["nllb_tgt"] = _ask(f"  NLLB tgt for '{tgt_name}'", _hint(tgt_name, NLLB_LANG_HINTS))

    if "mbart" in selected_models:
        print("\n── mBART-50 codes  (format: ll_CC, fixed 50-lang set)  ──────────")
        _print_lang_table(MBART_LANG_HINTS, "Common codes")
        msh = _hint(src_name, MBART_LANG_HINTS)
        mth = _hint(tgt_name, MBART_LANG_HINTS)
        lang_codes["mbart_src"] = _ask(f"  mBART src for '{src_name}' (proxy if absent)", msh or mth)
        lang_codes["mbart_tgt"] = _ask(f"  mBART tgt for '{tgt_name}'", mth)

    if "mt5" in selected_models:
        print("\n── mT5 prompt labels  (human-readable)  ─────────────────────────")
        lang_codes["mt5_src"] = _ask(f"  mT5 src label", _hint(src_name, MT5_LANG_HINTS) or src_name.capitalize())
        lang_codes["mt5_tgt"] = _ask(f"  mT5 tgt label", _hint(tgt_name, MT5_LANG_HINTS) or tgt_name.capitalize())

    if "m2m100" in selected_models:
        print("\n── M2M-100 codes  (ISO-639 short)  ──────────────────────────────")
        _print_lang_table(M2M100_LANG_HINTS, "Common codes")
        lang_codes["m2m100_src"] = _ask(f"  M2M-100 src for '{src_name}'", _hint(src_name, M2M100_LANG_HINTS))
        lang_codes["m2m100_tgt"] = _ask(f"  M2M-100 tgt for '{tgt_name}'", _hint(tgt_name, M2M100_LANG_HINTS))

    if "longt5" in selected_models:
        print("\n── LongT5 prompt labels  (human-readable)  ──────────────────────")
        lang_codes["longt5_src"] = _ask(f"  LongT5 src label", _hint(src_name, LONGT5_LANG_HINTS) or src_name.capitalize())
        lang_codes["longt5_tgt"] = _ask(f"  LongT5 tgt label", _hint(tgt_name, LONGT5_LANG_HINTS) or tgt_name.capitalize())

    print("\n── Data paths ───────────────────────────────────────────────────")
    train_src = _ask_path(f"Train source  ({src_name})")
    train_tgt = _ask_path(f"Train target  ({tgt_name})")
    val_src   = _ask_path(f"Val   source  ({src_name})")
    val_tgt   = _ask_path(f"Val   target  ({tgt_name})")
    test_src  = _ask_path(f"Test  source  ({src_name})")
    test_tgt  = _ask_path(f"Test  target  ({tgt_name})")

    default_out = str(train_src.parent / f"results_{src_name[:3].lower()}_{tgt_name[:3].lower()}_zeroshot")
    output_dir  = Path(_ask("\n── Output directory", default=default_out))
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 68)
    print("  CONFIG SUMMARY")
    print("=" * 68)
    print(f"  Pair    : {src_name} → {tgt_name}")
    print(f"  Models  : {selected_models}")
    for mk in selected_models:
        src_k = f"{mk}_src"
        tgt_k = f"{mk}_tgt"
        if src_k in lang_codes:
            print(f"  {mk.upper():<8}: {lang_codes[src_k]} → {lang_codes[tgt_k]}")
    print(f"  Output  : {output_dir}")
    print("=" * 68)

    ok = _ask("\nProceed? (yes/no)", default="yes").lower()
    if ok not in ("yes", "y"):
        print("Aborted.")
        sys.exit(0)

    cfg = dict(_RUNTIME)
    cfg["models"] = selected_models
    cfg.update({
        "src_lang_name": src_name,
        "tgt_lang_name": tgt_name,
        **lang_codes,
        "train_src": str(train_src), "train_tgt": str(train_tgt),
        "val_src":   str(val_src),   "val_tgt":   str(val_tgt),
        "test_src":  str(test_src),  "test_tgt":  str(test_tgt),
        "output_dir": str(output_dir),
    })
    return cfg


BUCKETS: dict[str, tuple[int, int]] = {
    "B1": (1, 5), "B2": (6, 10), "B3": (11, 15), "B4": (16, 20), "B5": (21, int(1e9)),
}
BUCKET_LABELS = ["B1", "B2", "B3", "B4", "B5"]
BUCKET_RANGE  = {"B1": "1–5", "B2": "6–10", "B3": "11–15", "B4": "16–20", "B5": "21+"}

def assign_bucket(sentence: str) -> str:
    n = len(sentence.split())
    for b, (lo, hi) in BUCKETS.items():
        if lo <= n <= hi:
            return b
    return "B5"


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
    if not pairs:
        return []
    if len(pairs) >= n:
        return rng.sample(pairs, n)
    out = list(pairs) + rng.choices(pairs, k=n - len(pairs))
    rng.shuffle(out)
    return out

def make_balanced_pool(buckets: dict, n: int, seed: int) -> dict:
    logger.info(f"  Balancing → {n} samples/bucket")
    return {b: balanced_sample(buckets.get(b, []), n, seed) for b in BUCKET_LABELS}


def build_model_registry(cfg: dict) -> dict:
    selected = cfg["models"]
    registry = {}
    if "nllb"   in selected:
        registry["nllb"]   = {"hf_name": "facebook/nllb-200-distilled-600M",         "type": "nllb",    "src_lang": cfg["nllb_src"],   "tgt_lang": cfg["nllb_tgt"],   "description": f"NLLB-200 Distilled 600M ({cfg['nllb_src']}→{cfg['nllb_tgt']})"}
    if "mbart"  in selected:
        registry["mbart"]  = {"hf_name": "facebook/mbart-large-50-many-to-many-mmt", "type": "mbart50", "src_lang": cfg["mbart_src"],  "tgt_lang": cfg["mbart_tgt"],  "description": f"mBART-50 ({cfg['mbart_src']}→{cfg['mbart_tgt']})"}
    if "mt5"    in selected:
        registry["mt5"]    = {"hf_name": "google/mt5-base",                          "type": "mt5",     "src_lang": cfg["mt5_src"],    "tgt_lang": cfg["mt5_tgt"],    "description": f"mT5-base (translate {cfg['mt5_src']} to {cfg['mt5_tgt']})"}
    if "m2m100" in selected:
        registry["m2m100"] = {"hf_name": "facebook/m2m100_418M",                     "type": "m2m100",  "src_lang": cfg["m2m100_src"], "tgt_lang": cfg["m2m100_tgt"], "description": f"M2M-100 418M ({cfg['m2m100_src']}→{cfg['m2m100_tgt']})"}
    if "longt5" in selected:
        registry["longt5"] = {"hf_name": "google/long-t5-tglobal-base",              "type": "longt5",  "src_lang": cfg["longt5_src"], "tgt_lang": cfg["longt5_tgt"], "description": f"LongT5-base (translate {cfg['longt5_src']} to {cfg['longt5_tgt']})"}
    return registry

MODEL_REGISTRY: dict[str, dict] = {}


class BaseTranslator:
    def translate_batch(self, sentences: list[str]) -> list[str]:
        raise NotImplementedError
    def close(self):
        pass


class NLLBTranslator(BaseTranslator):
    def __init__(self, mcfg: dict, device: torch.device, cfg_run: dict):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = AutoTokenizer.from_pretrained(mcfg["hf_name"])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        self.src_lang       = mcfg["src_lang"]
        self.tgt_lang       = mcfg["tgt_lang"]
        self.device         = device
        self.batch_size     = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams      = cfg_run["num_beams"]
        self.forced_bos_id  = self.tok.convert_tokens_to_ids(self.tgt_lang)
        if self.forced_bos_id == self.tok.unk_token_id:
            logger.warning(f"    NLLB: '{self.tgt_lang}' not in vocab — check code")
        else:
            logger.info(f"    NLLB: {self.src_lang}→{self.tgt_lang}  bos={self.forced_bos_id}")

    def translate_batch(self, sentences: list[str]) -> list[str]:
        out = []
        for i in range(0, len(sentences), self.batch_size):
            batch = sentences[i : i + self.batch_size]
            self.tok.src_lang = self.src_lang
            enc = self.tok(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                ids = self.model.generate(**enc, forced_bos_token_id=self.forced_bos_id,
                                          max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
            out.extend(self.tok.batch_decode(ids, skip_special_tokens=True))
        return out


class MBart50Translator(BaseTranslator):
    def __init__(self, mcfg: dict, device: torch.device, cfg_run: dict):
        from transformers import MBart50TokenizerFast, MBartForConditionalGeneration
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = MBart50TokenizerFast.from_pretrained(mcfg["hf_name"], src_lang=mcfg["src_lang"])
        self.model = MBartForConditionalGeneration.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        if mcfg["tgt_lang"] not in self.tok.lang_code_to_id:
            raise ValueError(f"mBART-50: '{mcfg['tgt_lang']}' not valid. Valid: {sorted(self.tok.lang_code_to_id)}")
        self.tgt_id         = self.tok.lang_code_to_id[mcfg["tgt_lang"]]
        self.device         = device
        self.batch_size     = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams      = cfg_run["num_beams"]
        logger.info(f"    mBART: {mcfg['src_lang']}→{mcfg['tgt_lang']}  tgt_id={self.tgt_id}")

    def translate_batch(self, sentences: list[str]) -> list[str]:
        out = []
        for i in range(0, len(sentences), self.batch_size):
            batch = sentences[i : i + self.batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                ids = self.model.generate(**enc, forced_bos_token_id=self.tgt_id,
                                          max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
            out.extend(self.tok.batch_decode(ids, skip_special_tokens=True))
        return out


class MT5Translator(BaseTranslator):
    def __init__(self, mcfg: dict, device: torch.device, cfg_run: dict):
        from transformers import AutoTokenizer, MT5ForConditionalGeneration
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = AutoTokenizer.from_pretrained(mcfg["hf_name"])
        self.model = MT5ForConditionalGeneration.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        self.src_lang       = mcfg["src_lang"]
        self.tgt_lang       = mcfg["tgt_lang"]
        self.device         = device
        self.batch_size     = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams      = cfg_run["num_beams"]
        logger.info(f"    mT5: translate {self.src_lang} to {self.tgt_lang}: ...")

    def translate_batch(self, sentences: list[str]) -> list[str]:
        out = []
        for i in range(0, len(sentences), self.batch_size):
            batch   = sentences[i : i + self.batch_size]
            prompts = [f"translate {self.src_lang} to {self.tgt_lang}: {s}" for s in batch]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                ids = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
            out.extend(self.tok.batch_decode(ids, skip_special_tokens=True))
        return out


class M2M100Translator(BaseTranslator):
    def __init__(self, mcfg: dict, device: torch.device, cfg_run: dict):
        from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = M2M100Tokenizer.from_pretrained(mcfg["hf_name"], src_lang=mcfg["src_lang"])
        self.model = M2M100ForConditionalGeneration.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        self.src_lang       = mcfg["src_lang"]
        self.tgt_lang       = mcfg["tgt_lang"]
        self.device         = device
        self.batch_size     = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams      = cfg_run["num_beams"]
        self.forced_bos_id  = self.tok.get_lang_id(self.tgt_lang)
        logger.info(f"    M2M-100: {self.src_lang}→{self.tgt_lang}  bos={self.forced_bos_id}")

    def translate_batch(self, sentences: list[str]) -> list[str]:
        out = []
        for i in range(0, len(sentences), self.batch_size):
            batch = sentences[i : i + self.batch_size]
            self.tok.src_lang = self.src_lang
            enc = self.tok(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                ids = self.model.generate(**enc, forced_bos_token_id=self.forced_bos_id,
                                          max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
            out.extend(self.tok.batch_decode(ids, skip_special_tokens=True))
        return out


class LongT5Translator(BaseTranslator):
    def __init__(self, mcfg: dict, device: torch.device, cfg_run: dict):
        from transformers import AutoTokenizer, LongT5ForConditionalGeneration
        logger.info(f"    Loading {mcfg['hf_name']}")
        self.tok   = AutoTokenizer.from_pretrained(mcfg["hf_name"])
        self.model = LongT5ForConditionalGeneration.from_pretrained(mcfg["hf_name"]).to(device)
        self.model.eval()
        self.src_lang       = mcfg["src_lang"]
        self.tgt_lang       = mcfg["tgt_lang"]
        self.device         = device
        self.batch_size     = cfg_run["inference_batch_size"]
        self.max_new_tokens = cfg_run["inference_max_new_tokens"]
        self.num_beams      = cfg_run["num_beams"]
        logger.info(f"    LongT5: translate {self.src_lang} to {self.tgt_lang}: ...")

    def translate_batch(self, sentences: list[str]) -> list[str]:
        out = []
        for i in range(0, len(sentences), self.batch_size):
            batch   = sentences[i : i + self.batch_size]
            prompts = [f"translate {self.src_lang} to {self.tgt_lang}: {s}" for s in batch]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=4096).to(self.device)
            with torch.no_grad():
                ids = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams)
            out.extend(self.tok.batch_decode(ids, skip_special_tokens=True))
        return out


_TYPE_TO_CLASS = {
    "nllb": NLLBTranslator, "mbart50": MBart50Translator, "mt5": MT5Translator,
    "m2m100": M2M100Translator, "longt5": LongT5Translator,
}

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


def compute_metrics(hypotheses: list[str], references: list[str]) -> dict:
    import sacrebleu
    bleu    = sacrebleu.corpus_bleu(hypotheses, [references], smooth_method="exp")
    chrf_pp = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2, beta=2)
    ter     = sacrebleu.corpus_ter(hypotheses, [references])
    return {"bleu": round(bleu.score, 2), "chrfpp": round(chrf_pp.score, 2),
            "ter": round(ter.score, 2), "n": len(hypotheses)}

METRIC_LABELS = {"bleu": "BLEU", "chrfpp": "chrF++", "ter": "TER (↓)"}
METRICS       = ["bleu", "chrfpp", "ter"]


def eval_on_pool(
    translator:  BaseTranslator,
    pool:        dict,
    eval_on:     list[str],
    model_key:   str,
    pred_dir:    Path,
    role_tag:    str = "test/OOD",
    in_dist_bkt: Optional[str] = None,
) -> dict:
    pred_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for bname in eval_on:
        pairs = pool.get(bname, [])
        role  = "train/in-dist" if bname == in_dist_bkt else role_tag
        if not pairs:
            logger.warning(f"    [{model_key}] {bname} empty — skip")
            results[bname] = {"bleu": 0.0, "chrfpp": 0.0, "ter": 999.0, "n": 0, "role": role}
            continue
        srcs, refs = zip(*pairs)
        logger.info(f"    [{model_key}] {bname} [{BUCKET_RANGE[bname]}] ({role}) — {len(srcs)} sents …")
        bs   = getattr(translator, "batch_size", 16)
        hyps = []
        for batch in tqdm(
            [list(srcs)[i:i+bs] for i in range(0, len(srcs), bs)],
            desc=f"  {model_key}/{bname}", unit="batch", leave=False, dynamic_ncols=True
        ):
            hyps.extend(translator.translate_batch(batch))

        tsv_path = pred_dir / f"{model_key}_{bname}.tsv"
        with open(tsv_path, "w", encoding="utf-8") as fh:
            fh.write("id\tbucket\trole\tsrc\tref\thyp\tsrc_len\n")
            for idx, (s, r, h) in enumerate(zip(srcs, refs, hyps)):
                fh.write(f"{idx}\t{bname}\t{role}\t{s.replace(chr(9),' ')}\t"
                         f"{r.replace(chr(9),' ')}\t{h.replace(chr(9),' ')}\t{len(s.split())}\n")
        logger.info(f"      Predictions → {tsv_path.name}")

        m = compute_metrics(hyps, list(refs))
        m["role"] = role
        results[bname] = m
        logger.info(f"      BLEU={m['bleu']:.2f}  chrF++={m['chrfpp']:.2f}  TER={m['ter']:.2f}")
    return results


def run_zero_shot(zs_pool: dict, model_keys: list[str],
                  device: torch.device, cfg: dict, output_dir: Path) -> dict:
    logger.info("")
    logger.info("=" * 72)
    logger.info("  ZERO-SHOT EVALUATION  (no fine-tuning)")
    logger.info(f"  Samples/bucket : {cfg['zero_shot_samples']}")
    logger.info("=" * 72)
    results = {}
    for mk in model_keys:
        logger.info(f"\n  ── {mk.upper()}  ({MODEL_REGISTRY[mk]['description']}) ──")
        try:
            tr = build_translator(mk, device, cfg)
            bm = eval_on_pool(tr, zs_pool, BUCKET_LABELS, mk,
                              pred_dir=output_dir / "predictions" / "zeroshot" / mk)
            results[mk] = bm
            with open(output_dir / f"zeroshot_{mk}.json", "w") as fh:
                json.dump(bm, fh, indent=2)
            free_model(tr)
        except Exception as e:
            logger.error(f"  [{mk}] FAILED: {e}", exc_info=True)
            results[mk] = {b: {"bleu":0.0,"chrfpp":0.0,"ter":999.0,"n":0,"role":"test"} for b in BUCKET_LABELS}
    return results


def save_zeroshot_tsv(zs_results: dict, output_dir: Path):
    wide_rows, long_rows = [], []
    for mk, bm in zs_results.items():
        wide_rows.append({
            "stage": "zero-shot", "model": mk,
            "model_desc": MODEL_REGISTRY[mk]["description"],
            **{f"{b}_{m}": bm.get(b, {}).get(m, 0.0) for b in BUCKET_LABELS for m in METRICS},
        })
        for bname, metrics in bm.items():
            for metric in METRICS:
                long_rows.append({
                    "stage": "zero-shot", "model": mk, "eval_bucket": bname,
                    "eval_range": BUCKET_RANGE[bname],
                    "role": metrics.get("role", "test"),
                    "metric": metric, "score": round(metrics.get(metric, 0.0), 2),
                    "n": metrics.get("n", 0),
                })
    pd.DataFrame(wide_rows).to_csv(output_dir / "zeroshot_scores.tsv", sep="\t", index=False)
    pd.DataFrame(long_rows).to_csv(output_dir / "zeroshot_long.tsv",   sep="\t", index=False)
    logger.info("  TSV → zeroshot_scores.tsv  |  zeroshot_long.tsv")


COLOR_ZS = "#8E44AD"

def plot_zeroshot(zs_results: dict, model_keys: list, output_dir: Path, cfg: dict):
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    pair_tag = f"{cfg['src_lang_name']} → {cfg['tgt_lang_name']}"

    for metric in METRICS:
        n_m = len(model_keys)
        x, w = np.arange(n_m), 0.14
        fig, ax = plt.subplots(figsize=(max(10, n_m * 2.5), 5))
        for j, bname in enumerate(BUCKET_LABELS):
            vals   = [zs_results.get(m, {}).get(bname, {}).get(metric, 0) for m in model_keys]
            offset = (j - len(BUCKET_LABELS) / 2) * w + w / 2
            bars = ax.bar(x + offset, vals, w, label=f"{bname} [{BUCKET_RANGE[bname]}]",
                          color=COLOR_ZS, alpha=0.5 + j * 0.1, edgecolor="white", linewidth=0.4)
            for bar, v in zip(bars, vals):
                if v > 0.5:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.3,
                            f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in model_keys], fontsize=11)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=11)
        ax.set_title(f"Zero-Shot [{pair_tag}] — {METRIC_LABELS[metric]}", fontsize=12, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8, ncol=3)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(plots_dir / f"zeroshot_{metric}.png", dpi=150)
        plt.close(fig)


def resolve_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def main():
    global MODEL_REGISTRY

    cfg = collect_config()
    MODEL_REGISTRY = build_model_registry(cfg)

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config_used.json", "w") as fh:
        json.dump(cfg, fh, indent=2)

    device = resolve_device(cfg["device"])
    logger.info(f"\nDevice : {device}")
    logger.info(f"Output : {output_dir}")

    logger.info(f"\nLoading data ({cfg['src_lang_name']} → {cfg['tgt_lang_name']}) …")
    train_pairs = load_parallel(Path(cfg["train_src"]), Path(cfg["train_tgt"]))
    val_pairs   = load_parallel(Path(cfg["val_src"]),   Path(cfg["val_tgt"]))
    test_pairs  = load_parallel(Path(cfg["test_src"]),  Path(cfg["test_tgt"]))
    all_pairs   = train_pairs + val_pairs + test_pairs
    logger.info(f"Total: {len(all_pairs):,} pairs")

    logger.info("\nBucketing all data …")
    all_buckets = bucket_pairs(all_pairs, label="all")

    logger.info(f"\nBuilding ZS eval pool ({cfg['zero_shot_samples']}/bucket from all) …")
    zs_pool = make_balanced_pool(all_buckets, cfg["zero_shot_samples"], cfg["seed"])

    stats = {b: {"raw_all": len(all_buckets.get(b, []))} for b in BUCKET_LABELS}
    with open(output_dir / "bucket_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)

    zs_results = run_zero_shot(zs_pool, cfg["models"], device, cfg, output_dir)
    save_zeroshot_tsv(zs_results, output_dir)
    plot_zeroshot(zs_results, cfg["models"], output_dir, cfg)

    logger.info("")
    logger.info("=" * 72)
    logger.info(f"  DONE  →  {output_dir}")
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
