#!/bin/bash
# ==========================================================
# GRAD_rebuttal — GRAD Scoring + Metrics ONLY (DGX A100)
# Single-GPU job (submitted from chandresh's DGX session/profile).
# No --account SBATCH flag — this cluster's default partition/account
# binding covers it (an explicit --account=chandresh was tried and
# rejected: "Invalid account or account/partition combination specified").
#
# Scope of this job (as of 2026-07-11):
#   - Tiers  : LOW and MEDIUM only (HIGH excluded — not started).
#   - Pairs  : only the pairs whose predictions/zeroshot/<model>/*_B1..B10.tsv
#     are ALL present (10 TSVs) for ALL 3 active models (nllb, mbart, m2m100).
#     LOW    (12/12 pairs ready): cs-en de-en de-fr en-cs en-de en-ru fr-de
#                                  ru-en en-hi hi-en en-fr fr-en
#     MEDIUM (9/12 pairs ready) : cs-en de-en de-fr en-cs en-de en-ru fr-de
#                                  ru-en en-hi
#       — excluded (incomplete TSVs as of last check): en-fr, fr-en, hi-en
#   - No zero-shot inference phase in this job — predictions are assumed
#     already generated. This job only runs scoring/metrics on what's ready.
#   - Resumable: run_all_grad.py skips any (script, tier, pair) whose output
#     .txt already exists in results/GRAD_RESULTS/ (no --force passed below).
#     This required fixing a filename-order bug in run_all_grad.py's own
#     SCRIPTS templates — they built "{tier}_{pair}_..." but the underlying
#     scripts write "{pair}_{tier}_...", so the skip check never matched and
#     finished pairs were silently being recomputed. Now fixed to match.
#   - Order: Phase 1 = metrics, Phase 2 = GRAD scoring (deliberately run in
#     this order, not the reverse — the two phases are otherwise independent
#     of each other, both reading only from predictions/zeroshot/).
#     Phase 1 — scripts/compute_aggregate_metrics.py (corpus-level reference
#       metrics: BLEU/chrF/chrF++/TER/METEOR/COMET/BERTScore/BLEURT), 2 calls
#       (one per tier; sequential — single-threaded to avoid concurrent
#       neural-metric model downloads/cache races for COMET/BERTScore/BLEURT).
#     Phase 2 — per (tier, pair) via scripts/run_all_grad.py --scripts:
#       1) calculate_grad_v3.py
#       2) grad_ablation.py
#       3) grad_stats.py
#     (compute_pms.py intentionally excluded — not requested for this run.)
#   - No plotting in this job (scripts/plot_final_results.py, plot_pms.py
#     are not run — run separately later once all tiers/pairs are ready).
#
# If more pairs/tiers finish inference later, re-check readiness and update
# the READY_PAIRS_LOW / READY_PAIRS_MEDIUM arrays below before resubmitting.
#
# ---- Phase 1 (metrics) rewrite (2026-07-11) ------------------------------
# scripts/compute_aggregate_metrics.py computes 8 metrics per (tier, pair,
# model), both per-bucket (B1..B10) and overall (mean across buckets):
#   - bleu/chrf2(chrF++)/ter: read directly from zeroshot_scores.tsv (already
#     computed per bucket by run_batch.py during zero-shot inference) — no
#     recomputation for these 3.
#   - chrf/meteor/comet/bertscore/bleurt: computed fresh per bucket. comet/
#     bertscore/bleurt load a real model ONCE per process (module-level
#     cache) and reuse it for every bucket/model/pair in the run — reloading
#     fresh on every call (the original behaviour) meant a single pair took
#     ~40 min. COMET specifically hardcodes gpus=1 in its predict() call, so
#     this job needs a visible GPU — hence --gres=gpu:1 below.
#
# ---- Phase 2 (GRAD scoring) speed (2026-07-11) -------------------------
# calculate_grad_v3.py / grad_stats.py cap their own ProcessPoolExecutor at
# min(cpu_count, 10) — one worker per B1..B10 bucket — so no single pair can
# use more than ~10-12 cores no matter how many are requested. The real
# bottleneck was run_all_grad.py processing the 13 remaining pairs (4 LOW +
# 9 MEDIUM) one at a time. The node has 256 CPUs and was <15% loaded by
# other users' jobs, so Phase 2 below now runs N_PARALLEL_PAIRS=4 pairs
# concurrently (round-robin lanes, same pattern the old GPU-lane inference
# phase used), each pair's scripts using --workers 12 (48 cpus / 4 lanes).
# cpus-per-task bumped 8 -> 48 and mem 64G -> 128G to match. Adjust
# N_PARALLEL_PAIRS / WORKERS_PER_PAIR / cpus-per-task together if cluster
# load changes.
#
# Submit:
#    sbatch resume_dgx.sh
#
# After it finishes, copy back to this PC (matching local paths — note the
# repo separates input data from results):
#   <GRAD_REBUTTAL_DIR>/results/GRAD_RESULTS/       (GRAD-v3 scoring)
#   <GRAD_REBUTTAL_DIR>/results/metrices_results/   (reference metrics)
# into the matching <LOCAL_REPO>/results/... paths here.
# ==========================================================
#SBATCH --job-name=grad_rebuttal_resume
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/grad_rebuttal_resume_%j.out
#SBATCH --error=logs/grad_rebuttal_resume_%j.err

mkdir -p logs

# ----------------------------------------------------------
# Environment — same venv as EMNLP (conda env "nmt")
# ----------------------------------------------------------
source /raid/chandresh/miniconda3/etc/profile.d/conda.sh
conda activate emnlp

# ← EDIT: path to the GRAD_rebuttal repo on this DGX node.
GRAD_REBUTTAL_DIR="/raid/chandresh/KPdubey/GRAD_rebuttal"
cd "$GRAD_REBUTTAL_DIR"

# ----------------------------------------------------------
# Ready pairs per tier — only pairs with all 10 B1..B10 TSVs present for
# all 3 active models (nllb, mbart, m2m100). Verified 2026-07-11.
# ----------------------------------------------------------
READY_PAIRS_LOW=(cs-en de-en de-fr en-cs en-de en-ru fr-de ru-en en-hi hi-en en-fr fr-en)
READY_PAIRS_MEDIUM=(cs-en de-en de-fr en-cs en-de en-ru fr-de ru-en en-hi)

GRAD_SCRIPTS=(calculate_grad_v3.py grad_ablation.py grad_stats.py)

echo "=========================================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "Tiers      : LOW, MEDIUM"
echo "LOW pairs    (${#READY_PAIRS_LOW[@]}) : ${READY_PAIRS_LOW[*]}"
echo "MEDIUM pairs (${#READY_PAIRS_MEDIUM[@]}) : ${READY_PAIRS_MEDIUM[*]}"
echo "Started    : $(date)"
echo "=========================================="

# ══════════════════════════════════════════════════════════
#  PHASE 1 — Corpus-level reference metrics
#  BLEU / chrF / chrF++ / TER / METEOR / COMET / BERTScore / BLEURT
#  for every ready (tier, pair) above.
# ══════════════════════════════════════════════════════════

echo ""
echo "=========================================="
echo "Phase 1: Aggregate metrics (scripts/compute_aggregate_metrics.py) — started $(date)"
echo "=========================================="

python -u scripts/compute_aggregate_metrics.py \
    --root "$GRAD_REBUTTAL_DIR" \
    --tiers LOW \
    --pairs "${READY_PAIRS_LOW[@]}" \
    2>&1 | tee logs/metrics_calc_low_${SLURM_JOB_ID}.log
METRICS_LOW_STATUS=$?

python -u scripts/compute_aggregate_metrics.py \
    --root "$GRAD_REBUTTAL_DIR" \
    --tiers MEDIUM \
    --pairs "${READY_PAIRS_MEDIUM[@]}" \
    2>&1 | tee logs/metrics_calc_medium_${SLURM_JOB_ID}.log
METRICS_MEDIUM_STATUS=$?

echo "Phase 1 finished : $(date)  (LOW exit $METRICS_LOW_STATUS, MEDIUM exit $METRICS_MEDIUM_STATUS)"

# ══════════════════════════════════════════════════════════
#  PHASE 2 — GRAD-v3 scoring (CPU-bound, no GPU needed)
#  calculate_grad_v3.py, grad_ablation.py, grad_stats.py
#  for every ready (tier, pair) above — N_PARALLEL_PAIRS pairs at a time.
# ══════════════════════════════════════════════════════════

N_PARALLEL_PAIRS=4
WORKERS_PER_PAIR=12    # 48 cpus / 4 lanes

WORK_ITEMS=()
for pair in "${READY_PAIRS_LOW[@]}"; do
    WORK_ITEMS+=("LOW:$pair")
done
for pair in "${READY_PAIRS_MEDIUM[@]}"; do
    WORK_ITEMS+=("MEDIUM:$pair")
done

echo ""
echo "=========================================="
echo "Phase 2: GRAD scoring (scripts/run_all_grad.py) — started $(date)"
echo "Work items : ${#WORK_ITEMS[@]}  |  lanes: $N_PARALLEL_PAIRS  |  workers/pair: $WORKERS_PER_PAIR"
echo "=========================================="

declare -A LANES
for i in "${!WORK_ITEMS[@]}"; do
    lane=$(( i % N_PARALLEL_PAIRS ))
    LANES[$lane]+="${WORK_ITEMS[$i]} "
done

PIDS=()
for lane in "${!LANES[@]}"; do
    LANE_ITEMS=(${LANES[$lane]})
    echo "Lane $lane -> ${LANE_ITEMS[*]}"
    (
      for item in "${LANE_ITEMS[@]}"; do
          tier="${item%%:*}"
          pair="${item##*:}"
          echo "===== [lane $lane] tier=$tier pair=$pair ====="
          python -u scripts/run_all_grad.py \
              --tiers "$tier" \
              --pairs "$pair" \
              --scripts "${GRAD_SCRIPTS[@]}" \
              --workers "$WORKERS_PER_PAIR" 2>&1
          if [ $? -ne 0 ]; then
              echo "===== [lane $lane] tier=$tier pair=$pair FAILED — continuing with next item on this lane ====="
          fi
      done
    ) | tee "logs/grad_scoring_lane${lane}_${SLURM_JOB_ID}.log" | sed "s/^/[lane${lane}] /" &
    PIDS+=($!)
done

GRAD_STATUS=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || GRAD_STATUS=1
done

echo "Phase 2 finished : $(date)  (any lane failed: $GRAD_STATUS)"

# No plotting in this job (scripts/plot_final_results.py, plot_pms.py) —
# run those separately once all tiers/pairs are ready.

echo ""
echo "=========================================="
echo "ALL PHASES COMPLETE : $(date)"
echo "  Phase 1 (metrics) exit status            : LOW=$METRICS_LOW_STATUS MEDIUM=$METRICS_MEDIUM_STATUS"
echo "  Phase 2 (GRAD scoring, any lane failed)  : $GRAD_STATUS"
echo "=========================================="

if [ $GRAD_STATUS -ne 0 ] || \
   [ $METRICS_LOW_STATUS -ne 0 ] || [ $METRICS_MEDIUM_STATUS -ne 0 ]; then
    exit 1
fi
exit 0
