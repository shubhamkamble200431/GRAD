#!/usr/bin/env python3
"""
paper_ablation.py — ablation PMS tables (8 GRAD variants x 12 pairs)
==========================================================================
2 tables (LOW, MEDIUM): rows = 12 pairs, columns = 8 GRAD ablation variants
(GRAD-v1, Fix-1, Fix-2, Fix-3, Fix-1+2, GRAD-v3, Fix-4, GRAD-univ), each cell
"nllb/mbart/m2m100" PMS value — read straight from each pair's *_pms.txt
TABLE 5 (full PMS matrix per variant per system), already computed by the
existing GRAD pipeline.

Output: results/paper_content/ablation/

Usage:
  python scripts/paper_ablation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_pms as pp
from paper_zeroshot import PAIR_ORDER

ROOT    = pp.ROOT
TIERS   = ["LOW", "MEDIUM", "HIGH"]
MODELS  = pp.MODELS
VARIANT_NAMES = pp.VARIANT_NAMES
OUT_DIR = ROOT / "results" / "paper_content" / "ablation"


def load_ablation_pms():
    """(tier, pair) -> {variant: {model: pms_value}}"""
    out = {}
    for tier in TIERS:
        tdir = ROOT / "results" / "GRAD_RESULTS" / "pms" / tier
        if not tdir.is_dir():
            continue
        for fpath in sorted(tdir.glob("*.txt")):
            pair = fpath.stem
            text = fpath.read_text(encoding="utf-8", errors="replace")
            out[(tier, pair)] = pp.parse_pms_table5(text)
    return out


def build_ablation_tables(data):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for tier in TIERS:
        lines.append("=" * 220)
        lines.append(f"  ABLATION PMS — {tier} tier  (cell format: nllb/mbart/m2m100)")
        lines.append("=" * 220)
        header = f"  {'Pair':<9}" + "".join(f"{v:>25}" for v in VARIANT_NAMES)
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for pair in PAIR_ORDER:
            variant_data = data.get((tier, pair), {})
            row = f"  {pair:<9}"
            for variant in VARIANT_NAMES:
                model_scores = variant_data.get(variant, {})
                vals = [model_scores.get(m) for m in MODELS]
                cell = "/".join(f"{v:.3f}" if v is not None else "--" for v in vals)
                row += f"{cell:>25}"
            lines.append(row)
        lines.append("")

    out_path = OUT_DIR / "ablation_pms_tables.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


def main():
    data = load_ablation_pms()
    build_ablation_tables(data)


if __name__ == "__main__":
    main()
