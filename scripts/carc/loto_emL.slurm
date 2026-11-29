#!/bin/bash
#SBATCH --job-name=loto-eml
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=01:30:00
#SBATCH --array=0-26%4
#SBATCH --output=logs/loto-eml-%A_%a.out
# CPU only. EM+L, the pre-registered second pass of W1 LOTO (docs/loto.md, "EM+L (second pass)"). One script, four
# stages (LOTO_EML_STAGE):
#   inner      (default) one array task per candidate layer: index 0-19 = L1-L20 (EM), 20-26 = L27-L33 (LATE). Trains
#              the 21 pair models x seeds of that layer (nested inner LOTO for all 7 outer folds), writes inner_auc.csv.
#   select     one task: em*(k) and late*(k) per outer fold from every candidate's inner results (exit 4 if missing).
#   run        one task per combiner: index 0 = EMLF3 (static-weight fusion on [em*, late*]), 1 = EMLscore (mean of
#              the two train-z-scored B6 probes). All 7 outer folds x seeds.
#   aggregate  summary / per_task / paired_vs_L32 over EMLF3, EMLscore and the first-pass detectors (LOTO_BASE_OUT).
# Only train and seen_val are read; unseen_test never; the cache's norm_stats/ never.
#
# Submit with scripts/carc/submit_loto_emL.sh: it sizes each stage and chains them (afterany). The defaults above are
# the inner stage's.
#
# Required settings (export them and submit with --export=ALL):
#   LOTO_PYTHON     interpreter of an env with torch, numpy, pandas, scikit-learn, scipy (+ omegaconf for EMLF3)
#   LOTO_CACHE_DIR  the cache version folder (…/safe_cache/v1)             (inner, run)
#   LOTO_OUT        the EM+L output folder (NOT the first-pass LOTO folder)
#   LOTO_BASE_OUT   the first-pass LOTO folder (L00-L33, avg, F3), read only  (aggregate; run records a check)
# Optional: LOTO_SEEDS ("0 1 2"), LOTO_EML_LAYER (inner: this layer instead of the array index), LOTO_COMBINER (run:
# EMLF3 or EMLscore instead of the array index), LOTO_BOOTSTRAP (aggregate, default 1000), SWEEP_READ_STALL_S /
# SWEEP_READ_RETRIES / SWEEP_READ_CHUNK_MB (the reader's limits).
#
# Logging: the task logs to the node's local disk ($TMPDIR or /tmp) and copies the log into the Slurm log
# logs/loto-eml-<array job>_<task>.out at the end, also when cancelled or out of time (as loto.slurm).
#
# Sizing (from the first-pass LOTO on CARC, 4 CPUs: one layer = 7 folds x 3 seeds = 21 fits took 6-14 min in 10G;
# F3 over 7 folds x 3 seeds took 28 min in 24G):
#   inner      63 fits (21 pairs x 3 seeds) on 5 tasks (~250 episodes, ~5/6 of a fold): ~15-35 min, ~5 GB; 10G, 1 h 30.
#   select     reads 27 x 63 small score files: < 5 min, < 2 GB; 4G, 30 min.
#   run EMLF3  F3 on 2 layers instead of 3 (21 fits) + up to 14 layer reads: ~30-45 min, < 12 GB; 24G, 2 h.
#   run EMLscore  42 B6 fits (2 layers x 7 folds x 3 seeds) + scoring the training episodes: ~15-35 min, ~6 GB;
#              12G, 1 h 30.
#   aggregate  38 detectors x 3 seeds x 1000 resamples: ~5-10 min, < 2 GB; 8G, 1 h.
# Check with   sacct -j <job id> --format=JobID,Elapsed,MaxRSS,State,ExitCode
set -euo pipefail
die() { echo "loto_emL.slurm: $*" >&2; exit 1; }
[ -n "${SLURM_JOB_ID:-}" ] || die "submit with sbatch (CPU job); never run this on a login node"
ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

TASK="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
export SWEEP_LOG="${SLURM_SUBMIT_DIR:?}/logs/loto-eml-$TASK.out"
LOCAL_LOG="$(mktemp "${TMPDIR:-/tmp}/loto-eml-$TASK.XXXXXX.log")"
exec 3>&1
echo "[$(ts)] loto_emL.slurm start; logging to node-local $LOCAL_LOG, copied here when the task ends" >&3
exec >"$LOCAL_LOG" 2>&1
PY_PID=""
copied=0
copy_log() {
  [ "$copied" = 1 ] && return 0
  copied=1
  cat "$LOCAL_LOG" >&3 || true
  rm -f "$LOCAL_LOG"
  chmod 644 "$SWEEP_LOG" 2>/dev/null || true
}
on_term() {
  echo "[$(ts)] loto_emL.slurm: got SIGTERM (cancelled or out of time); copying the log and exiting"
  [ -n "$PY_PID" ] && kill -TERM "$PY_PID" 2>/dev/null
  sleep 2
  copy_log
  exit 143
}
trap copy_log EXIT
trap on_term TERM
STAGE="${LOTO_EML_STAGE:-inner}"
echo "[$(ts)] loto_emL.slurm start: stage $STAGE, task $TASK, log $SWEEP_LOG (node-local copy $LOCAL_LOG)"

cd "$SLURM_SUBMIT_DIR"
[ -f scripts/loto.py ] || die "submit from the root of the Safe-Research checkout"
umask 022                                                    # results and logs are shared with the team
# Never write .pyc files: concurrent array tasks once hung on a shared __pycache__ file in the checkout.
export PYTHONDONTWRITEBYTECODE=1
echo "[$(ts)] PYTHONDONTWRITEBYTECODE=$PYTHONDONTWRITEBYTECODE"

PY="${LOTO_PYTHON:-}"
[ -n "$PY" ] || die "set LOTO_PYTHON to the interpreter of an env with torch, numpy, pandas, scikit-learn, scipy"
[ -x "$PY" ] || die "no Python at $PY (LOTO_PYTHON)"
[ -n "${LOTO_OUT:-}" ] || die "set LOTO_OUT to the EM+L output folder"
if [ -n "${LOTO_BASE_OUT:-}" ] && [ "$(cd "$LOTO_OUT" 2>/dev/null && pwd -P)" = "$(cd "$LOTO_BASE_OUT" 2>/dev/null && pwd -P)" ]; then
  die "LOTO_OUT must be a new folder, not the first-pass LOTO folder (LOTO_BASE_OUT)"
fi
LIMIT=(); command -v timeout >/dev/null && LIMIT=(timeout -k 10 "${SWEEP_LOAD_TIMEOUT:-120}")
${LIMIT[@]+"${LIMIT[@]}"} "$PY" -I -B -c "import torch, numpy, pandas, sklearn, scipy" \
  || die "$PY could not import torch/numpy/pandas/scikit-learn/scipy within ${SWEEP_LOAD_TIMEOUT:-120} s"
echo "[$(ts)] imports ok ($PY)"
export CUDA_VISIBLE_DEVICES=""                               # CPU job: never touch a GPU
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

SEEDS=()
# shellcheck disable=SC2206
if [ -n "${LOTO_SEEDS:-}" ]; then SEEDS=(--seeds ${LOTO_SEEDS//,/ }); fi
RUN_COMMON=(--out "$LOTO_OUT" --threads "${SLURM_CPUS_PER_TASK:-4}")
case "$STAGE" in
  inner)
    [ -n "${LOTO_CACHE_DIR:-}" ] || die "set LOTO_CACHE_DIR to the cache version folder"
    if [ -n "${LOTO_EML_LAYER:-}" ]; then
      ARGS=(eml-inner --layer "$LOTO_EML_LAYER"); WHAT="inner layer $LOTO_EML_LAYER"
    else
      IDX="${SLURM_ARRAY_TASK_ID:?submit as an array job (see scripts/carc/submit_loto_emL.sh) or set LOTO_EML_LAYER}"
      ARGS=(eml-inner --array-index "$IDX"); WHAT="inner candidate index $IDX"
    fi
    ARGS+=(--cache "$LOTO_CACHE_DIR" "${RUN_COMMON[@]}" ${SEEDS[@]+"${SEEDS[@]}"}) ;;
  select)
    ARGS=(eml-select --out "$LOTO_OUT" ${SEEDS[@]+"${SEEDS[@]}"}); WHAT="selection" ;;
  run)
    [ -n "${LOTO_CACHE_DIR:-}" ] || die "set LOTO_CACHE_DIR to the cache version folder"
    if [ -n "${LOTO_COMBINER:-}" ]; then
      ARGS=(eml-run --combiner "$LOTO_COMBINER"); DET="$LOTO_COMBINER"
    else
      IDX="${SLURM_ARRAY_TASK_ID:?submit as an array job (0 = EMLF3, 1 = EMLscore) or set LOTO_COMBINER}"
      ARGS=(eml-run --array-index "$IDX"); DET="$IDX"
      if [ "$IDX" = 0 ]; then DET=EMLF3; elif [ "$IDX" = 1 ]; then DET=EMLscore; fi
    fi
    # EMLF3 needs more memory than a layer: refuse early instead of being killed after an hour.
    MEM_MB="${SLURM_MEM_PER_NODE:-0}"
    case "$DET" in EMLF3|emlf3) NEED=16000 ;; *) NEED=0 ;; esac
    if [ "$NEED" -gt 0 ] && [ "$MEM_MB" -gt 0 ] && [ "$MEM_MB" -lt "$NEED" ]; then
      die "combiner $DET needs about $((NEED / 1000)) GB but this job has $MEM_MB MB; submit it with scripts/carc/submit_loto_emL.sh"
    fi
    ARGS+=(--cache "$LOTO_CACHE_DIR" "${RUN_COMMON[@]}" ${SEEDS[@]+"${SEEDS[@]}"})
    if [ -n "${LOTO_BASE_OUT:-}" ]; then ARGS+=(--base-out "$LOTO_BASE_OUT"); fi
    WHAT="combiner $DET" ;;
  aggregate)
    [ -n "${LOTO_BASE_OUT:-}" ] || die "set LOTO_BASE_OUT to the first-pass LOTO folder (it holds the L32 reference)"
    ARGS=(aggregate --out "$LOTO_OUT" --base-out "$LOTO_BASE_OUT" --expect "${LOTO_EXPECT:-EMLF3,EMLscore}"
          --bootstrap "${LOTO_BOOTSTRAP:-1000}")
    WHAT="aggregate" ;;
  *) die "LOTO_EML_STAGE must be inner, select, run or aggregate (got '$STAGE')" ;;
esac

echo "[$(ts)] $WHAT, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
"$PY" scripts/loto.py "${ARGS[@]}" &
PY_PID=$!
rc=0
wait "$PY_PID" || rc=$?
PY_PID=""
case $rc in
  0)  echo "[$(ts)] $WHAT done" ;;
  4)  echo "[$(ts)] $WHAT: some results are missing (listed above); rerun those tasks" ;;
  75) echo "[$(ts)] $WHAT: a read from the file system stalled (exit 75); rerun, maybe excluding this node" ;;
  *)  echo "[$(ts)] $WHAT failed with exit code $rc" ;;
esac
exit "$rc"
