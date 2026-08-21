"""
run_all_grad.py
===============
Runs all four GRAD analysis scripts (calculate_grad_v3, grad_ablation,
grad_stats, compute_pms) for every tier × lang-pair that has completed
zero-shot predictions inside the GRAD_rebuttal repo.

Expected prediction layout (produced by run_batch.py):
  <ROOT>/results/<TIER>/<PAIR>/results_<src3>_<tgt3>_zeroshot/
      predictions/zeroshot/<model>/<model>_B1.tsv … <model>_B10.tsv

Outputs go to, one subfolder per script and one tier subfolder inside that:
  <ROOT>/results/GRAD_RESULTS/grad_scores/<TIER>/<PAIR>.txt
  <ROOT>/results/GRAD_RESULTS/ablation/<TIER>/<PAIR>.txt
  <ROOT>/results/GRAD_RESULTS/stats/<TIER>/<PAIR>.txt
  <ROOT>/results/GRAD_RESULTS/pms/<TIER>/<PAIR>.txt

(calculate_grad_v3.py / grad_ablation.py / grad_stats.py / compute_pms.py
themselves are untouched and still write their own natural
"{pair}_{tier}_{type}.txt" name when run standalone with an explicit
--out-dir — this script just points each one at its type/tier subfolder
and renames the result down to a clean "{pair}.txt" afterward.)

Usage
-----
  # Run everything available:
  python scripts/run_all_grad.py

  # Only specific tiers:
  python scripts/run_all_grad.py --tiers LOW

  # Only specific pairs:
  python scripts/run_all_grad.py --pairs cs-en de-en

  # Dry-run (show what would run):
  python scripts/run_all_grad.py --dry-run

  # Force re-run even if outputs exist:
  python scripts/run_all_grad.py --force

  # Run 8 (tier,pair,script) subprocess calls concurrently instead of one at a time:
  python scripts/run_all_grad.py --tiers HIGH --jobs 8
"""

import os
import sys
import glob
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE        = Path(__file__).parent.resolve()
ROOT        = HERE.parent                        # GRAD_rebuttal/
RESULTS_DIR = ROOT / "results"
OUT_DIR     = RESULTS_DIR / "GRAD_RESULTS"

TIERS   = ["LOW", "MEDIUM", "HIGH"]
MODELS  = ["nllb", "mbart", "m2m100"]       # active models (mt5/longt5 disabled)

SCRIPTS = [
    # (script, type-folder name, native filename suffix the script itself writes)
    ("calculate_grad_v3.py", "grad_scores", "grad_scores"),
    ("grad_ablation.py",     "ablation",    "ablation"),
    ("grad_stats.py",        "stats",       "stats"),
    ("compute_pms.py",       "pms",         "pms"),
]


def find_model_dirs(results_dir: Path, models: list) -> list:
    """Return existing model prediction directories under results_dir."""
    zeroshot_dir = results_dir / "predictions" / "zeroshot"
    if not zeroshot_dir.is_dir():
        return []
    dirs = []
    for m in models:
        d = zeroshot_dir / m
        if d.is_dir():
            # Verify at least B1 exists
            has_b1 = (glob.glob(str(d / f"{m}_B1.tsv")) or
                      glob.glob(str(d / "*_B1.tsv")))
            if has_b1:
                dirs.append(str(d))
            else:
                print(f"  [WARN] {d} exists but no B1 TSV found — skipping {m}")
        else:
            pass  # model not yet computed for this pair
    return dirs


def find_results_dir(pair_dir: Path) -> Path | None:
    """Find the results_*_zeroshot directory inside a pair folder."""
    candidates = list(pair_dir.glob("results_*_zeroshot"))
    if not candidates:
        return None
    return candidates[0]


def discover_work_items(tiers_filter, pairs_filter):
    """Return list of (tier, pair, results_dir, model_dirs)."""
    items = []
    for tier in TIERS:
        if tiers_filter and tier not in tiers_filter:
            continue
        tier_dir = RESULTS_DIR / tier
        if not tier_dir.is_dir():
            continue
        for pair_dir in sorted(tier_dir.iterdir()):
            if not pair_dir.is_dir():
                continue
            pair = pair_dir.name
            if pairs_filter and pair not in pairs_filter:
                continue
            results_dir = find_results_dir(pair_dir)
            if results_dir is None:
                continue
            model_dirs = find_model_dirs(results_dir, MODELS)
            if not model_dirs:
                continue
            items.append((tier, pair, results_dir, model_dirs))
    return items


def run_script(script_name, type_folder, native_suffix, model_dir_list, lang_pair, split,
               force=False, dry_run=False, workers=None):
    type_tier_dir = OUT_DIR / type_folder / split
    final_path    = type_tier_dir / f"{lang_pair}.txt"

    if not force and final_path.exists():
        print(f"  [SKIP] {type_folder}/{split}/{lang_pair}.txt already exists")
        return True

    type_tier_dir.mkdir(parents=True, exist_ok=True)
    script_path = HERE / script_name
    cmd = [
        sys.executable, str(script_path),
        "--model-dirs", *model_dir_list,
        "--lang-pair", lang_pair,
        "--split", split,
        "--out-dir", str(type_tier_dir),
    ]
    if workers:
        cmd += ["--workers", str(workers)]

    if dry_run:
        print(f"  [DRY] {script_name}  ({lang_pair} / {split})  -> {final_path}")
        print(f"        models: {[os.path.basename(d) for d in model_dir_list]}")
        return True

    print(f"  Running: {script_name}  ({lang_pair} / {split})")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] {script_name} failed:")
        print(result.stderr[-3000:] if result.stderr else "(no stderr)")
        return False

    # The underlying script writes its own natural "{pair}_{split}_{suffix}.txt"
    # name into type_tier_dir — rename it down to a clean "{pair}.txt" since
    # the type and tier are now already encoded by the directory itself.
    native_path = type_tier_dir / f"{lang_pair}_{split}_{native_suffix}.txt"
    if native_path.exists():
        native_path.replace(final_path)
    elif not final_path.exists():
        print(f"  [WARN] {script_name} succeeded but neither {native_path.name} "
             f"nor {final_path.name} was found in {type_tier_dir}")

    for ln in result.stdout.strip().splitlines()[-5:]:
        print(f"    {ln}")
    return True


def main():
    pa = argparse.ArgumentParser(
        description="Run all GRAD scripts for every completed GRAD_rebuttal pair/tier.")
    pa.add_argument("--tiers",   nargs="*", default=None,
                    help="Only process these tiers, e.g. --tiers LOW MEDIUM")
    pa.add_argument("--pairs",   nargs="*", default=None,
                    help="Only process these pairs, e.g. --pairs cs-en de-en")
    pa.add_argument("--dry-run", action="store_true",
                    help="Show what would run without executing")
    pa.add_argument("--force",   action="store_true",
                    help="Re-run even if output already exists")
    pa.add_argument("--scripts", nargs="*", default=None,
                    help="Only run these script names, e.g. --scripts calculate_grad_v3.py")
    pa.add_argument("--workers", "-w", type=int, default=None,
                    help="Number of parallel workers INSIDE each script call (sentence-level "
                         "parallelism within one pair/script — passed through as that script's "
                         "own --workers flag)")
    pa.add_argument("--jobs", "-j", type=int, default=1,
                    help="Number of (tier,pair,script) subprocess calls to run CONCURRENTLY — "
                         "e.g. 12 pairs x 4 scripts = 48 independent subprocess calls run one "
                         "at a time by default; --jobs 8 runs 8 at once. Each call is its own "
                         "CPU-only subprocess with no shared state across pairs/scripts, so "
                         "this is a straightforward core-count scale-up. Keep --jobs x --workers "
                         "within your core count to avoid oversubscription.")
    args = pa.parse_args()

    # Each of the 4 underlying scripts defaults its OWN internal worker pool to
    # os.cpu_count() when --workers isn't given. Under --jobs N that means N
    # concurrent subprocesses each independently trying to claim every core —
    # measured to spawn 100+ processes and drive load average past 130 on a
    # 28-core box for just 2 pairs. Auto-cap internal workers to cores/jobs
    # unless the user explicitly set --workers themselves.
    if args.jobs > 1 and args.workers is None:
        import multiprocessing as _mp
        args.workers = max(1, _mp.cpu_count() // args.jobs)
        print(f"  [INFO] --jobs {args.jobs} with no --workers given — capping each "
             f"script's internal worker pool to {args.workers} (cores/jobs) to avoid "
             f"oversubscription. Pass --workers explicitly to override.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    items = discover_work_items(args.tiers, args.pairs)

    if not items:
        print("No completed prediction directories found. Run run_batch.py first.")
        sys.exit(0)

    active_scripts = [(s, tf, ns) for s, tf, ns in SCRIPTS
                      if args.scripts is None or s in args.scripts]

    total  = len(items) * len(active_scripts)
    done   = 0
    failed = []

    print("=" * 72)
    print("  GRAD Pipeline  —  GRAD_rebuttal")
    print(f"  Work items : {len(items)}")
    print(f"  Scripts    : {[s for s, _, _ in active_scripts]}")
    print(f"  Models     : {MODELS}")
    print(f"  Output dir : {OUT_DIR}")
    print("=" * 72)

    if args.jobs <= 1:
        for tier, pair, results_dir, model_dirs in items:
            lang_pair = pair
            split     = tier

            print(f"\n{'─'*72}")
            print(f"  [{tier}]  {pair}  →  {len(model_dirs)} model(s)")
            for d in model_dirs:
                print(f"    {os.path.relpath(d, ROOT)}")
            print(f"{'─'*72}")

            for script_name, type_folder, native_suffix in active_scripts:
                ok = run_script(script_name, type_folder, native_suffix, model_dirs,
                                lang_pair, split, args.force, args.dry_run, args.workers)
                done += 1
                if not ok:
                    failed.append(f"[{tier}] {pair}  [{script_name}]")
    else:
        # Flatten to one task per (tier, pair, script) — all independent, safe to
        # run concurrently since each writes to its own type/tier/pair output file
        # and only reads the shared (read-only) prediction TSVs.
        tasks = [
            (tier, pair, model_dirs, script_name, type_folder, native_suffix)
            for tier, pair, results_dir, model_dirs in items
            for script_name, type_folder, native_suffix in active_scripts
        ]
        print(f"\n  Running {len(tasks)} tasks with --jobs {args.jobs} concurrent subprocesses...\n")

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(run_script, script_name, type_folder, native_suffix, model_dirs,
                           pair, tier, args.force, args.dry_run, args.workers):
                    (tier, pair, script_name)
                for tier, pair, model_dirs, script_name, type_folder, native_suffix in tasks
            }
            for fut in as_completed(futures):
                tier, pair, script_name = futures[fut]
                ok = fut.result()
                done += 1
                status = "OK" if ok else "FAILED"
                print(f"  [{done}/{total}] [{tier}] {pair} [{script_name}] — {status}")
                if not ok:
                    failed.append(f"[{tier}] {pair}  [{script_name}]")

    print("\n" + "=" * 72)
    print(f"  Completed {done}/{total} tasks")
    if failed:
        print(f"  FAILED ({len(failed)}):")
        for f in failed:
            print(f"    {f}")
    else:
        print("  All tasks succeeded." if not args.dry_run else "  [DRY RUN] — nothing executed.")

    if not args.dry_run and OUT_DIR.exists():
        print(f"\n  Output files in: {OUT_DIR}  (grad_scores/ ablation/ stats/ pms/, each with LOW/ MEDIUM/ HIGH/ inside)")
        for type_folder in sorted(p.name for p in OUT_DIR.iterdir() if p.is_dir()):
            for tier_dir in sorted((OUT_DIR / type_folder).iterdir()):
                if not tier_dir.is_dir():
                    continue
                n = len(list(tier_dir.glob("*.txt")))
                if n:
                    print(f"    {type_folder}/{tier_dir.name}/  —  {n} file(s)")
    print("=" * 72)


if __name__ == "__main__":
    main()
