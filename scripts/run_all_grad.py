import os
import sys
import subprocess

HERE        = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "..", "results")
OUT_DIR     = os.path.join(HERE, "..", "grad_results")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS = ["nllb", "mbart", "m2m100", "mt5", "longt5"]

DIRECTIONS = [
    ("en-hi", "eng_hin", "results_eng_hin/predictions/zeroshot"),
    ("en-hi", "hin_eng", "results_hin_eng/predictions/zeroshot"),
    ("en-fr", "eng_fre", "results_eng_fre/predictions/zeroshot"),
    ("en-fr", "fre_eng", "results_fre_eng/predictions/zeroshot"),
]

SCRIPTS = [
    ("calculate_grad_v3.py", "GRAD-v3 scores",       "{lp}_{sp}_grad_scores.txt"),
    ("grad_ablation.py",     "ablation study",        "{lp}_{sp}_ablation.txt"),
    ("grad_stats.py",        "statistical analysis",  "{lp}_{sp}_stats.txt"),
]


def model_dirs(pred_root):
    dirs = []
    for m in MODELS:
        d = os.path.join(pred_root, m)
        if os.path.isdir(d):
            dirs.append(d)
        else:
            print(f"  [WARN] Missing model dir: {d}")
    return dirs


def run_script(script_name, out_filename, model_dir_list, lang_pair, split):
    out_path = os.path.join(OUT_DIR, out_filename)
    if os.path.exists(out_path):
        print(f"  [SKIP] {out_filename} already exists")
        return True

    script_path = os.path.join(HERE, script_name)
    cmd = [
        sys.executable, script_path,
        "--model-dirs", *model_dir_list,
        "--lang-pair", lang_pair,
        "--split", split,
        "--out-dir", OUT_DIR,
    ]
    print(f"  Running: {script_name}  ({lang_pair} / {split})")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] {script_name} failed for {lang_pair}/{split}")
        print(result.stderr[-2000:] if result.stderr else "(no stderr)")
    else:
        lines = result.stdout.strip().splitlines()
        for ln in lines[-6:]:
            print(f"    {ln}")
    return result.returncode == 0


def main():
    total  = len(DIRECTIONS) * len(SCRIPTS)
    done   = 0
    failed = []

    print("=" * 70)
    print("  GRAD Pipeline  —  all directions × all scripts")
    print(f"  Directions : {len(DIRECTIONS)}")
    print(f"  Scripts    : {', '.join(s for s, *_ in SCRIPTS)}")
    print(f"  Models     : {', '.join(MODELS)}")
    print(f"  Output dir : {OUT_DIR}")
    print("=" * 70)

    for lang_pair, split, rel_pred in DIRECTIONS:
        pred_root = os.path.join(RESULTS_DIR, rel_pred)
        mdirs     = model_dirs(pred_root)

        if not mdirs:
            print(f"\n[SKIP] No model dirs found under {pred_root}")
            continue

        print(f"\n{'─'*70}")
        print(f"  {lang_pair.upper()}  /  {split}  →  {len(mdirs)} models")
        print(f"{'─'*70}")
        for d in mdirs:
            print(f"    {os.path.relpath(d, HERE)}")

        for script_name, label, out_tpl in SCRIPTS:
            out_filename = out_tpl.format(lp=lang_pair, sp=split)
            ok = run_script(script_name, out_filename, mdirs, lang_pair, split)
            done += 1
            if not ok:
                failed.append(f"{lang_pair}/{split}  [{script_name}]")

    print("\n" + "=" * 70)
    print(f"  Completed {done}/{total} tasks")
    if failed:
        print(f"  FAILED ({len(failed)}):")
        for f in failed:
            print(f"    {f}")
    else:
        print("  All tasks succeeded.")

    print(f"\n  Output files in: {OUT_DIR}")
    for fn in sorted(os.listdir(OUT_DIR)):
        fp = os.path.join(OUT_DIR, fn)
        size_kb = os.path.getsize(fp) / 1024
        print(f"    {fn}  ({size_kb:.1f} KB)")
    print("=" * 70)


if __name__ == "__main__":
    main()
