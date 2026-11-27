#!/bin/bash
# Submit the LOTO jobs (docs/loto.md) and their aggregate job. Run on a CARC login node from anywhere in the checkout;
# this only calls sbatch (the jobs run on compute nodes).
#
#   export LOTO_PYTHON=<env>/bin/python LOTO_CACHE_DIR=<cache>/v1 LOTO_OUT=<loto output folder>
#   scripts/carc/submit_loto.sh --account <account> [--detectors 0-33,avg,F3] [--max-parallel 6] \
#       [--exclude <node>,<node>] [--no-aggregate] [--dry-run]
#
# --detectors     layer indices (e.g. 0-33 or 2,31-32) plus avg and/or F3 (default 0-33,avg,F3). Finished rows are
#                 reused either way, so resubmitting the same command only computes what is missing.
#                 Layers: one array (loto.slurm defaults: 10G, 1 h 30 min), at most --max-parallel at once.
#                 avg: array index 34 with $AVG_MEM (default 32G) and $AVG_TIME (default 03:00:00).
#                 F3:  array index 35 with $F3_MEM (default 24G) and $F3_TIME (default 08:00:00).
# --max-parallel  layer tasks running at once (default 6; about 30 tasks reading the cache together stalled some)
# --exclude       nodes to avoid (default: $EXCLUDE_NODES)
# --dry-run       print the sbatch commands without submitting
# The aggregate job (LOTO_MODE=aggregate, $AGG_MEM default 8G, $AGG_TIME default 01:00:00) runs after all of them
# whatever their outcome (afterany) and exits 4 if any detector is incomplete.
set -euo pipefail
die() { echo "submit_loto.sh: $*" >&2; exit 1; }
[ -z "${SLURM_JOB_ID:-}" ] || die "run this on a login node, not inside a job"

ACCOUNT="" DETS="0-33,avg,F3" MAXP=6 EXCLUDE="${EXCLUDE_NODES:-}" AGG=1 DRY=0
while [ $# -gt 0 ]; do
  case $1 in
    --account) ACCOUNT=${2:?}; shift 2 ;;
    --detectors) DETS=${2:?}; shift 2 ;;
    --max-parallel) MAXP=${2:?}; shift 2 ;;
    --exclude) EXCLUDE=${2:?}; shift 2 ;;
    --no-aggregate) AGG=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done
[ -n "$ACCOUNT" ] || die "--account is required"
[[ $DETS =~ ^([0-9,-]|avg|F3)+$ ]] || die "--detectors must look like 0-33,avg,F3 or 2,31-32 (got '$DETS')"
[[ $MAXP =~ ^[1-9][0-9]*$ ]] || die "--max-parallel must be a positive integer (got '$MAXP')"
[[ $EXCLUDE =~ ^[][A-Za-z0-9,_.-]*$ ]] || die "--exclude must be a comma-separated node list without spaces"
if [ "$DRY" = 0 ]; then
  for v in LOTO_PYTHON LOTO_CACHE_DIR LOTO_OUT; do [ -n "${!v:-}" ] || die "export $v first (see --help)"; done
fi
AVG=0 F3=0
[[ ,$DETS, == *,avg,* ]] && AVG=1
[[ ,$DETS, == *,F3,* ]] && F3=1
LAYERS=$(echo ",$DETS," | sed 's/,avg,/,/g; s/,F3,/,/g; s/^,*//; s/,*$//')
for part in ${LAYERS//,/ }; do
  for n in ${part//-/ }; do [ "$n" -le 33 ] || die "layer $n outside 0-33"; done
done
cd "$(dirname "$0")/../.."                                   # sbatch's submit folder = the checkout root
[ -f scripts/loto.py ] || die "cannot find the checkout root"
mkdir -p logs

COMMON=(--account="$ACCOUNT")
[ -n "$EXCLUDE" ] && COMMON+=(--exclude="$EXCLUDE")
CMDS=()
[ -n "$LAYERS" ] && CMDS+=("sbatch --parsable ${COMMON[*]} --export=ALL --array=$LAYERS%$MAXP scripts/carc/loto.slurm")
[ "$AVG" = 1 ] && CMDS+=("sbatch --parsable ${COMMON[*]} --export=ALL --array=34 --mem=${AVG_MEM:-32G} --time=${AVG_TIME:-03:00:00} scripts/carc/loto.slurm")
[ "$F3" = 1 ] && CMDS+=("sbatch --parsable ${COMMON[*]} --export=ALL --array=35 --mem=${F3_MEM:-24G} --time=${F3_TIME:-08:00:00} scripts/carc/loto.slurm")
[ ${#CMDS[@]} -gt 0 ] || die "no detectors to run"
AGG_CMD="sbatch --parsable ${COMMON[*]} --export=ALL,LOTO_MODE=aggregate --array=0 --job-name=loto-aggregate --mem=${AGG_MEM:-8G} --time=${AGG_TIME:-01:00:00}"

if [ "$DRY" = 1 ]; then
  printf '%s\n' "${CMDS[@]}"
  [ "$AGG" = 1 ] && echo "$AGG_CMD --dependency=afterany:<job ids> scripts/carc/loto.slurm"
  exit 0
fi
JOBS=()
for cmd in "${CMDS[@]}"; do
  read -r -a argv <<< "$cmd"                                 # no spaces inside any argument (checked above)
  id=$("${argv[@]}")
  JOBS+=("${id%%;*}")
  echo "job ${id%%;*}: $cmd"
done
DEP=$(IFS=:; echo "${JOBS[*]}")
if [ "$AGG" = 1 ]; then
  read -r -a argv <<< "$AGG_CMD --dependency=afterany:$DEP scripts/carc/loto.slurm"
  AJOB=$("${argv[@]}")
  echo "aggregate job ${AJOB%%;*}: runs after job(s) $DEP; exits 4 and lists what to rerun if anything is missing"
fi
echo "check: sacct -j $(IFS=,; echo "${JOBS[*]}") --format=JobID,Elapsed,MaxRSS,State,ExitCode"
