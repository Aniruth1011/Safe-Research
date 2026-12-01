#!/bin/bash
#SBATCH --job-name=loto
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=01:30:00
#SBATCH --array=0-35%6
#SBATCH --output=logs/loto-%A_%a.out
# CPU only. W1 leave-one-task-out over the 7 seen tasks (docs/loto.md). One array task per detector: 0-33 = cache
# layers L00-L33 (B6 probe), 34 = avg (all-layer average), 35 = F3 (static-weight fusion). Each task runs all 7 folds
# for every seed (0, 1, 2). Only train and seen_val are read; unseen_test never; the cache's norm_stats/ never.
#
# Submit with scripts/carc/submit_loto.sh: it gives avg and F3 their own memory and time (the defaults above are
# sized for one layer), throttles the layer array to 6 at once and chains the aggregate job. A plain sbatch of this
# file runs every index with the layer sizing; avg and F3 then refuse to start (too little memory).
#
# Required settings (export them and submit with --export=ALL):
#   LOTO_PYTHON     interpreter of an env with torch, numpy, pandas, scikit-learn, scipy (+ omegaconf for F3)
#   LOTO_CACHE_DIR  the cache version folder (…/safe_cache/v1)
#   LOTO_OUT        the LOTO output folder (one folder per detector inside it)
# Optional: LOTO_DETECTOR (run this detector, e.g. avg or F3 or 7, instead of the array index), LOTO_SEEDS ("0 1 2"),
# LOTO_MODE=aggregate (collect the tables and plot instead of training; LOTO_EXPECT, default 0-33,avg,F3;
# LOTO_BOOTSTRAP, default 1000), SWEEP_READ_STALL_S / SWEEP_READ_RETRIES / SWEEP_READ_CHUNK_MB (the reader's limits).
#
# Logging: the task logs to the node's local disk ($TMPDIR or /tmp) and copies the log into the Slurm log
# logs/loto-<array job>_<task>.out at the end, also when cancelled or out of time (as depth_sweep.slurm).
#
# Sizing (from the depth sweep's measurements on CARC, 4 CPUs): one layer, 3 seeds, train 210 episodes took ~1 min
# (B6, normalized, peak ~3.1 GB); raw early layers up to 3 min 49 s. LOTO trains 7 folds x 3 seeds on ~300 episodes,
# about 10x that: ~10 min for a typical layer, ~40 min if a layer trains as long as the slowest raw one. Memory: the
# float16 layer (~1.2 GB) + one fold's float32 records (~2.4 GB) + torch, ~5 GB. Requests: 10G, 1 h 30 min.
# avg: reads 32 layers (~38 GB) once and keeps one float32 average per fold (7 x ~2.4 GB): ~20 GB; 32G, 3 h.
# F3: 3 layers (~3.6 GB) + one fold's 3-layer records (~7.2 GB) + the fusion runner: ~12 GB; 24G, 8 h (the fusion
# runner also scores the held-out task every epoch for its learning curve). Check with
#   sacct -j <job id> --format=JobID,Elapsed,MaxRSS,State,ExitCode
set -euo pipefail
die() { echo "loto.slurm: $*" >&2; exit 1; }
[ -n "${SLURM_JOB_ID:-}" ] || die "submit with sbatch (CPU job); never run this on a login node"
ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

TASK="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
export SWEEP_LOG="${SLURM_SUBMIT_DIR:?}/logs/loto-$TASK.out"
LOCAL_LOG="$(mktemp "${TMPDIR:-/tmp}/loto-$TASK.XXXXXX.log")"
exec 3>&1
echo "[$(ts)] loto.slurm start; logging to node-local $LOCAL_LOG, copied here when the task ends" >&3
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
  echo "[$(ts)] loto.slurm: got SIGTERM (cancelled or out of time); copying the log and exiting"
  [ -n "$PY_PID" ] && kill -TERM "$PY_PID" 2>/dev/null
  sleep 2
  copy_log
  exit 143
}
trap copy_log EXIT
trap on_term TERM
echo "[$(ts)] loto.slurm start: task $TASK, log $SWEEP_LOG (node-local copy $LOCAL_LOG)"

cd "$SLURM_SUBMIT_DIR"
[ -f scripts/loto.py ] || die "submit from the root of the Safe-Research checkout"
umask 022                                                    # results and logs are shared with the team
# Never write .pyc files: concurrent array tasks once hung on a shared __pycache__ file in the checkout.
export PYTHONDONTWRITEBYTECODE=1
echo "[$(ts)] PYTHONDONTWRITEBYTECODE=$PYTHONDONTWRITEBYTECODE"

PY="${LOTO_PYTHON:-}"
[ -n "$PY" ] || die "set LOTO_PYTHON to the interpreter of an env with torch, numpy, pandas, scikit-learn, scipy"
[ -x "$PY" ] || die "no Python at $PY (LOTO_PYTHON)"
[ -n "${LOTO_OUT:-}" ] || die "set LOTO_OUT to the LOTO output folder"
LIMIT=(); command -v timeout >/dev/null && LIMIT=(timeout -k 10 "${SWEEP_LOAD_TIMEOUT:-120}")
${LIMIT[@]+"${LIMIT[@]}"} "$PY" -I -B -c "import torch, numpy, pandas, sklearn, scipy" \
  || die "$PY could not import torch/numpy/pandas/scikit-learn/scipy within ${SWEEP_LOAD_TIMEOUT:-120} s"
echo "[$(ts)] imports ok ($PY)"
export CUDA_VISIBLE_DEVICES=""                               # CPU job: never touch a GPU
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [ "${LOTO_MODE:-run}" = aggregate ]; then
  ARGS=(aggregate --out "$LOTO_OUT" --expect "${LOTO_EXPECT:-0-33,avg,F3}" --bootstrap "${LOTO_BOOTSTRAP:-1000}")
  WHAT="aggregate"
else
  [ -n "${LOTO_CACHE_DIR:-}" ] || die "set LOTO_CACHE_DIR to the cache version folder"
  if [ -n "${LOTO_DETECTOR:-}" ]; then
    ARGS=(run --detector "$LOTO_DETECTOR")
    DET="$LOTO_DETECTOR"
  else
    IDX="${SLURM_ARRAY_TASK_ID:?submit as an array job (see scripts/carc/submit_loto.sh) or set LOTO_DETECTOR}"
    ARGS=(run --array-index "$IDX")
    DET="$IDX"
    if [ "$IDX" = 34 ]; then DET=avg; elif [ "$IDX" = 35 ]; then DET=F3; fi
  fi
  # avg and F3 need more memory than a layer: refuse early instead of being killed after hours of reading.
  MEM_MB="${SLURM_MEM_PER_NODE:-0}"
  case "$DET" in
    avg|AVG) NEED=28000 ;;
    F3|f3) NEED=20000 ;;
    *) NEED=0 ;;
  esac
  if [ "$NEED" -gt 0 ] && [ "$MEM_MB" -gt 0 ] && [ "$MEM_MB" -lt "$NEED" ]; then
    die "detector $DET needs about $((NEED / 1000)) GB but this job has $MEM_MB MB; submit it with scripts/carc/submit_loto.sh"
  fi
  ARGS+=(--cache "$LOTO_CACHE_DIR" --out "$LOTO_OUT" --threads "${SLURM_CPUS_PER_TASK:-4}")
  # shellcheck disable=SC2206
  if [ -n "${LOTO_SEEDS:-}" ]; then ARGS+=(--seeds ${LOTO_SEEDS//,/ }); fi
  WHAT="detector $DET"
fi

echo "[$(ts)] $WHAT, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
"$PY" scripts/loto.py "${ARGS[@]}" &
PY_PID=$!
rc=0
wait "$PY_PID" || rc=$?
PY_PID=""
case $rc in
  0)  echo "[$(ts)] $WHAT done" ;;
  4)  echo "[$(ts)] $WHAT: some detectors are incomplete (listed above); rerun them" ;;
  75) echo "[$(ts)] $WHAT: a read from the file system stalled (exit 75); rerun, maybe excluding this node" ;;
  *)  echo "[$(ts)] $WHAT failed with exit code $rc" ;;
esac
exit "$rc"
