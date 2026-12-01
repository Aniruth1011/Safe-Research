#!/bin/bash
# Submit the N3 jobs (docs/n3.md): one sbatch per detector group, at most 4 running at once, then the aggregate job
# (afterany). Run on a CARC login node from anywhere in the checkout; this only calls sbatch. The account comes from
# sbatch's own environment (export SBATCH_ACCOUNT=<account>); it is never written into a file.
#
#   export N3_PYTHON=<env>/bin/python N3_CACHE_DIR=<cache>/v1 N3_OUT=<N3 output folder>
#   scripts/carc/submit_n3.sh --test dry-run --heldout-task 4 [--compare-loto "<loto folder> <eml folder>"] [--dry-run]
#   N3_CONFIRM=<full sha256 of docs/n3_preregistration.md, as recorded at sign-off in DECISIONS.md> \
#       scripts/carc/submit_n3.sh --test unseen [--no-eml] [--dry-run]
#   scripts/carc/submit_n3.sh --safe-check [--dry-run]        # SAFE adapter vs C1/C3 (train split -> seen_val)
#
# --groups        subset to (re)submit, default all: eml,safe,layers,avg,F3 (D3 / safe_lstm was dropped from the
#                 pre-registration before sign-off for compute time and is refused). A resubmit after a crash uses
#                 the same commit and configuration (the jobs refuse anything else); completed seeds are reused.
# --reason        why this submission (required by the jobs for an unseen resubmit; logged in attempts.jsonl)
# --exclude       nodes to avoid (default: $EXCLUDE_NODES)
# --no-eml        leave out EMLF3 + EMLscore (and the eml group). Optional in a dry-run; in the unseen run the jobs
#                 require it iff the pre-registration says `EM+L status: DROPPED` and refuse it if INCLUDED
# --no-aggregate  do not chain the aggregate job
# --dry-run       print the sbatch commands without submitting
# Sizing per group (cpus / memory / time; override with <GROUP>_MEM / <GROUP>_TIME, e.g. EML_TIME):
#   eml       4 / 16G / 12:00:00   inner LOTO: 27 candidate layers x 7 inner folds x 3 seeds = 567 B6 fits; EM+L LOTO
#                                  inner jobs measured ~15-31 s per fit on CARC -> ~2.5-5 h (fits here train on 300
#                                  episodes, not 250: allow ~3-6 h) + 27 layer reads + EMLF3 / EMLscore (~20-30 min)
#   safe      8 / 32G / 12:00:00   D1, D2 (C1: ~18 min per seed on 210 episodes / 8 CPUs -> ~30 min here), D4 k-NN
#                                  (3 scoring passes); ~4-5 h
#   layers    4 / 16G / 02:00:00   A1, F-L, F-M: 9 B6 fits on 350 episodes + 3 layer reads; ~10-20 min
#   avg       4 / 24G / 02:00:00   F-A: 32 layer reads + 3 fits, one fold (LOTO avg: 22 min, 32G for 7 folds); ~15-25 min
#   F3        4 / 24G / 02:00:00   F-3: 3 fusion runs (LOTO F3: 28 min, 24G for 21); ~10-15 min
#   aggregate 4 / 16G / 04:00:00   10,000 paired bootstrap resamples over 10 detectors x 3 seeds; ~15 min
# Concurrency: eml, safe, layers, avg start at once; F3 starts after avg ends (afterany); so at
# most 4 run together.
set -euo pipefail
die() { echo "submit_n3.sh: $*" >&2; exit 1; }
[ -z "${SLURM_JOB_ID:-}" ] || die "run this on a login node, not inside a job"

TEST="" HELD="" GROUPS_="eml,safe,layers,avg,F3" EXCLUDE="${EXCLUDE_NODES:-}" AGG=1 DRY=0 COMPARE=""
REASON="${N3_REASON:-}" SAFECHECK=0 NOEML=0
while [ $# -gt 0 ]; do
  case $1 in
    --test) TEST=${2:?}; shift 2 ;;
    --heldout-task) HELD=${2:?}; shift 2 ;;
    --groups) GROUPS_=${2:?}; shift 2 ;;
    --compare-loto) COMPARE=${2:?}; shift 2 ;;
    --reason) REASON=${2:?}; shift 2 ;;
    --exclude) EXCLUDE=${2:?}; shift 2 ;;
    --no-aggregate) AGG=0; shift ;;
    --no-eml) NOEML=1; shift ;;
    --safe-check) SAFECHECK=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done
[[ $EXCLUDE =~ ^[][A-Za-z0-9,_.-]*$ ]] || die "--exclude must be a comma-separated node list without spaces"
[[ $REASON =~ ^[A-Za-z0-9\ ,.:_+=/-]*$ ]] || die "--reason: letters, digits, spaces and ,.:_+=/- only"
cd "$(dirname "$0")/../.."                                   # sbatch's submit folder = the checkout root
[ -f scripts/n3.py ] || die "cannot find the checkout root"
mkdir -p logs
COMMON=""
[ -n "$EXCLUDE" ] && COMMON="--exclude=$EXCLUDE"

if [ "$SAFECHECK" = 1 ]; then
  if [ "$DRY" = 0 ]; then for v in N3_PYTHON N3_CACHE_DIR N3_OUT; do [ -n "${!v:-}" ] || die "export $v first"; done; fi
  CMD="sbatch --parsable${COMMON:+ $COMMON} --export=ALL,N3_MODE=safe-check --job-name=n3-safe-check --cpus-per-task=8 --mem=${SAFE_CHECK_MEM:-32G} --time=${SAFE_CHECK_TIME:-06:00:00} scripts/carc/n3.slurm"
  if [ "$DRY" = 1 ]; then echo "$CMD"; exit 0; fi
  read -r -a argv <<< "$CMD"
  id=$("${argv[@]}")
  echo "safe-check job ${id%%;*}: $CMD"
  exit 0
fi

case "$TEST" in
  dry-run) [[ $HELD =~ ^[0-9]$ ]] || die "--test dry-run needs --heldout-task <seen task 0-9>"
           TEXP="N3_TEST=dry-run,N3_HELDOUT_TASK=$HELD" ;;
  unseen)  [ -z "$HELD" ] || die "--heldout-task belongs to --test dry-run"
           [ -z "$COMPARE" ] || die "--compare-loto belongs to --test dry-run"
           if [ "$DRY" = 0 ]; then
             [[ ${N3_CONFIRM:-} =~ ^[0-9A-Fa-f]{64}$ ]] || die "export N3_CONFIRM=<the full 64-hex sha256 of docs/n3_preregistration.md recorded at sign-off>"
           fi
           TEXP="N3_TEST=unseen,N3_ALLOW_UNSEEN=1" ;;
  *) die "--test must be dry-run or unseen (see --help)" ;;
esac
if [ "$DRY" = 0 ]; then
  for v in N3_PYTHON N3_CACHE_DIR N3_OUT; do [ -n "${!v:-}" ] || die "export $v first (see --help)"; done
fi
SUBMISSION="$(date -u +%Y%m%dT%H%M%SZ)-$RANDOM$RANDOM"
export N3_SUBMISSION="$SUBMISSION" N3_REASON="$REASON"
[ -n "$COMPARE" ] && export N3_COMPARE_LOTO="$COMPARE"

res() {   # cpus mem time for a group
  case $1 in
    eml)       echo "4 ${EML_MEM:-16G} ${EML_TIME:-12:00:00}" ;;
    safe)      echo "8 ${SAFE_MEM:-32G} ${SAFE_TIME:-12:00:00}" ;;
    layers)    echo "4 ${LAYERS_MEM:-16G} ${LAYERS_TIME:-02:00:00}" ;;
    avg)       echo "4 ${AVG_MEM:-24G} ${AVG_TIME:-02:00:00}" ;;
    F3)        echo "4 ${F3_MEM:-24G} ${F3_TIME:-02:00:00}" ;;
    *) return 1 ;;
  esac
}
if [ "$NOEML" = 1 ]; then
  TEXP="$TEXP,N3_NO_EML=1"
  GROUPS_=$(echo ",$GROUPS_," | sed 's/,eml,/,/g; s/^,*//; s/,*$//')
fi
CMDS=() NAMES=()
for g in ${GROUPS_//,/ }; do
  [ "$g" != safe_lstm ] || die "group safe_lstm (D3, SAFE LSTM) was dropped from the N3 pre-registration (compute time)"
  r=$(res "$g") || die "unknown group $g (eml, safe, layers, avg, F3)"
  read -r cpus mem tim <<< "$r"
  CMDS+=("sbatch --parsable${COMMON:+ $COMMON} --export=ALL,$TEXP,N3_MODE=run,N3_GROUP=$g --job-name=n3-$g --cpus-per-task=$cpus --mem=$mem --time=$tim")
  NAMES+=("$g")
done
[ ${#CMDS[@]} -gt 0 ] || die "no groups to run"
AGG_CMD="sbatch --parsable${COMMON:+ $COMMON} --export=ALL,$TEXP,N3_MODE=aggregate --job-name=n3-aggregate --cpus-per-task=4 --mem=${AGG_MEM:-16G} --time=${AGG_TIME:-04:00:00}"

if [ "$DRY" = 1 ]; then
  for i in "${!CMDS[@]}"; do
    dep=""; [ "$i" -ge 4 ] && dep=" --dependency=afterany:<job of ${NAMES[$((i - 1))]}>"
    echo "${CMDS[$i]}$dep scripts/carc/n3.slurm"
  done
  [ "$AGG" = 1 ] && echo "$AGG_CMD --dependency=afterany:<all group jobs> scripts/carc/n3.slurm"
  echo "submission token: $SUBMISSION"
  exit 0
fi
JOBS=()
for i in "${!CMDS[@]}"; do
  cmd="${CMDS[$i]}"
  [ "$i" -ge 4 ] && cmd="$cmd --dependency=afterany:${JOBS[$((i - 1))]}"
  read -r -a argv <<< "$cmd scripts/carc/n3.slurm"          # no spaces inside any argument (checked above)
  id=$("${argv[@]}")
  JOBS+=("${id%%;*}")
  echo "job ${id%%;*}: group ${NAMES[$i]}"
done
DEP=$(IFS=:; echo "${JOBS[*]}")
if [ "$AGG" = 1 ]; then
  read -r -a argv <<< "$AGG_CMD --dependency=afterany:$DEP scripts/carc/n3.slurm"
  AJOB=$("${argv[@]}")
  echo "aggregate job ${AJOB%%;*}: runs after job(s) $DEP; exits 4 and writes no COMPLETE if anything is missing"
fi
echo "submission token $SUBMISSION (recorded in attempts.jsonl)"
echo "check: sacct -j $(IFS=,; echo "${JOBS[*]}") --format=JobID,JobName,Elapsed,MaxRSS,State,ExitCode"
