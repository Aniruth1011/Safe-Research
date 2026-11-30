#!/bin/bash
#SBATCH --job-name=n3
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/n3-%j.out
# CPU only. N3, the locked final evaluation (docs/n3.md, spec docs/n3_preregistration.md). One job per detector group
# (N3_GROUP: eml, safe, layers, avg, F3; D3 / safe_lstm was dropped before sign-off), then one aggregate job (N3_MODE=aggregate) that reads only the
# per-detector score files, never the cache. Submit with scripts/carc/submit_n3.sh: it sizes every group, keeps at
# most 4 running at once and chains the aggregate job (afterany).
#
# Required settings (export them; the submit script passes --export=ALL):
#   N3_PYTHON      interpreter of an env with torch, numpy, pandas, scikit-learn, scipy, omegaconf, hydra-core, wandb
#                  (failure_prob.conf / SAFE's model base import the last two; wandb is never called)
#   N3_CACHE_DIR   the cache version folder (scoring jobs and safe-check only)
#   N3_OUT         the N3 output folder (one folder per run)
#   N3_TEST        dry-run (with N3_HELDOUT_TASK=<seen task>) or unseen
# Unseen only: N3_ALLOW_UNSEEN=1 and N3_CONFIRM=<the FULL sha256 of docs/n3_preregistration.md, recorded at sign-off>;
#   N3_REASON (required for a resubmit), N3_SUBMISSION (set by the submit script).
# Optional: N3_MODE=run|aggregate|safe-check (default run), N3_COMPARE_LOTO (dry-run aggregate: LOTO folders, space
#   separated), N3_SEEDS / N3_BOOTSTRAP (dry-run only), N3_NO_EML=1
#   (dry-run: optional; unseen: required iff the pre-registration says `EM+L status: DROPPED`), N3_THREADS, SWEEP_READ_* (the reader's limits).
#
# Logging: node-local log ($TMPDIR or /tmp), copied into logs/n3-<job>.out when the job ends (also on cancel/timeout).
set -euo pipefail
die() { echo "n3.slurm: $*" >&2; exit 1; }
[ -n "${SLURM_JOB_ID:-}" ] || die "submit with sbatch (CPU job); never run this on a login node"
ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

TASK="${SLURM_JOB_ID}"
export SWEEP_LOG="${SLURM_SUBMIT_DIR:?}/logs/n3-$TASK.out"
LOCAL_LOG="$(mktemp "${TMPDIR:-/tmp}/n3-$TASK.XXXXXX.log")"
exec 3>&1
echo "[$(ts)] n3.slurm start; logging to node-local $LOCAL_LOG, copied here when the job ends" >&3
exec >"$LOCAL_LOG" 2>&1
PY_PID=""
copied=0
copy_log() {
  [ "$copied" = 1 ] && return 0
  copied=1
  cat "$LOCAL_LOG" >&3 || true
  rm -f "$LOCAL_LOG"
}
on_term() {
  echo "[$(ts)] n3.slurm: got SIGTERM (cancelled or out of time); no COMPLETE marker; copying the log"
  [ -n "$PY_PID" ] && kill -TERM "$PY_PID" 2>/dev/null
  sleep 2
  copy_log
  exit 143
}
trap copy_log EXIT
trap on_term TERM
echo "[$(ts)] n3.slurm start (node-local log $LOCAL_LOG)"

cd "$SLURM_SUBMIT_DIR"
[ -f scripts/n3.py ] || die "submit from the root of the Safe-Research checkout"
umask 022
# Never write .pyc files: concurrent jobs once hung on a shared __pycache__ file in the checkout.
export PYTHONDONTWRITEBYTECODE=1
echo "[$(ts)] PYTHONDONTWRITEBYTECODE=$PYTHONDONTWRITEBYTECODE"
export WANDB_MODE=disabled MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""

PY="${N3_PYTHON:-}"
[ -n "$PY" ] || die "set N3_PYTHON to the interpreter of an env with torch, numpy, pandas, scikit-learn, scipy, omegaconf"
[ -x "$PY" ] || die "no Python at $PY (N3_PYTHON)"
[ -n "${N3_OUT:-}" ] || die "set N3_OUT to the N3 output folder"
MODE="${N3_MODE:-run}"
NEED_IMPORTS="import torch, numpy, pandas, sklearn, scipy, omegaconf"
case "${N3_GROUP:-}" in safe) NEED_IMPORTS="$NEED_IMPORTS, hydra, wandb" ;; esac
if [ "$MODE" = safe-check ]; then NEED_IMPORTS="$NEED_IMPORTS, hydra, wandb"; fi
LIMIT=(); command -v timeout >/dev/null && LIMIT=(timeout -k 10 "${SWEEP_LOAD_TIMEOUT:-180}")
${LIMIT[@]+"${LIMIT[@]}"} "$PY" -I -B -c "$NEED_IMPORTS" \
  || die "$PY could not run '$NEED_IMPORTS' within ${SWEEP_LOAD_TIMEOUT:-180} s"
echo "[$(ts)] imports ok ($PY)"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [ "$MODE" = safe-check ]; then
  [ -n "${N3_CACHE_DIR:-}" ] || die "set N3_CACHE_DIR to the cache version folder"
  ARGS=(safe-check --cache "$N3_CACHE_DIR" --out "$N3_OUT" --detectors "${N3_SAFE_CHECK:-D1,D4}"
        --threads "${N3_THREADS:-8}")
  WHAT="safe-check ${N3_SAFE_CHECK:-D1,D4}"
else
  TEST="${N3_TEST:-}"
  case "$TEST" in
    dry-run) [ -n "${N3_HELDOUT_TASK:-}" ] || die "N3_TEST=dry-run needs N3_HELDOUT_TASK=<seen task>"
             TARGS=(--test dry-run --heldout-task "$N3_HELDOUT_TASK")
             if [ -n "${N3_SEEDS:-}" ]; then read -r -a S <<< "${N3_SEEDS//,/ }"; TARGS+=(--seeds "${S[@]}"); fi
             if [ -n "${N3_BOOTSTRAP:-}" ]; then TARGS+=(--bootstrap "$N3_BOOTSTRAP"); fi
             if [ "${N3_NO_EML:-0}" = 1 ]; then TARGS+=(--no-eml); fi ;;
    unseen)  [ "${N3_ALLOW_UNSEEN:-0}" = 1 ] || die "N3_TEST=unseen needs N3_ALLOW_UNSEEN=1 (and N3_CONFIRM)"
             [ -n "${N3_CONFIRM:-}" ] || die "N3_TEST=unseen needs N3_CONFIRM=<full sha256 of the pre-registration>"
             TARGS=(--test unseen --allow-unseen)
             if [ "${N3_NO_EML:-0}" = 1 ]; then TARGS+=(--no-eml); fi ;;
    *) die "set N3_TEST to dry-run or unseen (got '$TEST')" ;;
  esac
  if [ "$MODE" = aggregate ]; then
    ARGS=(aggregate "${TARGS[@]}" --out "$N3_OUT")
    if [ -n "${N3_COMPARE_LOTO:-}" ]; then read -r -a C <<< "$N3_COMPARE_LOTO"; ARGS+=(--compare-loto "${C[@]}"); fi
    WHAT="aggregate ($TEST)"
  elif [ "$MODE" = run ]; then
    [ -n "${N3_CACHE_DIR:-}" ] || die "set N3_CACHE_DIR to the cache version folder"
    GROUP="${N3_GROUP:-}"
    [ -n "$GROUP" ] || die "set N3_GROUP (eml, safe, layers, avg or F3)"
    [ "$GROUP" != safe_lstm ] || die "N3_GROUP=safe_lstm (D3, SAFE LSTM) was dropped from the N3 pre-registration (compute time)"
    MEM_MB="${SLURM_MEM_PER_NODE:-0}"
    case "$GROUP" in
      safe) NEED=24000 ;; avg|F3) NEED=14000 ;; eml|layers) NEED=10000 ;;
      *) die "unknown N3_GROUP '$GROUP'" ;;
    esac
    if [ "$MEM_MB" -gt 0 ] && [ "$MEM_MB" -lt "$NEED" ]; then
      die "group $GROUP needs about $((NEED / 1000)) GB but this job has $MEM_MB MB; submit with scripts/carc/submit_n3.sh"
    fi
    ARGS=(run --group "$GROUP" "${TARGS[@]}" --cache "$N3_CACHE_DIR" --out "$N3_OUT")
    if [ -n "${N3_THREADS:-}" ]; then ARGS+=(--threads "$N3_THREADS"); fi
    WHAT="group $GROUP ($TEST)"
  else
    die "N3_MODE must be run, aggregate or safe-check (got '$MODE')"
  fi
fi

echo "[$(ts)] $WHAT, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
"$PY" scripts/n3.py "${ARGS[@]}" &
PY_PID=$!
rc=0
wait "$PY_PID" || rc=$?
PY_PID=""
case $rc in
  0)  echo "[$(ts)] $WHAT done" ;;
  4)  echo "[$(ts)] $WHAT: some groups are incomplete (listed above); resubmit them unchanged" ;;
  5)  echo "[$(ts)] $WHAT: REFUSED by the unseen guard or the lock (reason above)" ;;
  75) echo "[$(ts)] $WHAT: a read from the file system stalled (exit 75); resubmit unchanged, maybe excluding this node" ;;
  *)  echo "[$(ts)] $WHAT failed with exit code $rc" ;;
esac
exit "$rc"
