#!/bin/bash
# Submit the EM+L second pass of W1 LOTO (docs/loto.md, "EM+L (second pass)") as one chain of jobs. Run on a CARC
# login node from anywhere in the checkout; this only calls sbatch (the jobs run on compute nodes).
#
#   export LOTO_PYTHON=<env>/bin/python LOTO_CACHE_DIR=<cache>/v1
#   export LOTO_OUT=<results root>/loto/emL-b6-b4 LOTO_BASE_OUT=<results root>/loto/mean-trainnorm-b6-b4
#   scripts/carc/submit_loto_emL.sh [--account <account>] [--max-parallel 4] [--from inner|select|run|aggregate] \
#       [--exclude <node>,<node>] [--dry-run]
#
# Chain (each stage waits for the previous one with afterany, so a failed task never blocks the chain; the next
# stage refuses or exits 4 if something it needs is missing, and resubmitting reuses every finished result):
#   1 inner      array 0-26%<max-parallel> (one candidate layer each), $INNER_MEM (10G), $INNER_TIME (01:30:00)
#   2 select     one task, $SELECT_MEM (4G), $SELECT_TIME (00:30:00); exits 4 and lists missing inner results
#   3 run        EMLF3 (array index 0, $F3_MEM 24G, $F3_TIME 02:00:00) and EMLscore (index 1, $SCORE_MEM 12G,
#                $SCORE_TIME 01:30:00), both after select
#   4 aggregate  one task after both combiners, $AGG_MEM (8G), $AGG_TIME (01:00:00); exits 4 if a row is missing
# --from          start the chain at this stage (e.g. --from run after fixing a combiner)
# --max-parallel  inner tasks running at once (default 4)
# --account       passed to sbatch if given (no account is written into any file)
# --exclude       nodes to avoid (default: $EXCLUDE_NODES)
# --dry-run       print the sbatch commands without submitting
set -euo pipefail
die() { echo "submit_loto_emL.sh: $*" >&2; exit 1; }
[ -z "${SLURM_JOB_ID:-}" ] || die "run this on a login node, not inside a job"

ACCOUNT="" MAXP=4 EXCLUDE="${EXCLUDE_NODES:-}" FROM=inner DRY=0
while [ $# -gt 0 ]; do
  case $1 in
    --account) ACCOUNT=${2:?}; shift 2 ;;
    --max-parallel) MAXP=${2:?}; shift 2 ;;
    --from) FROM=${2:?}; shift 2 ;;
    --exclude) EXCLUDE=${2:?}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done
[[ $MAXP =~ ^[1-9][0-9]*$ ]] || die "--max-parallel must be a positive integer (got '$MAXP')"
[[ $FROM =~ ^(inner|select|run|aggregate)$ ]] || die "--from must be inner, select, run or aggregate (got '$FROM')"
[[ $EXCLUDE =~ ^[][A-Za-z0-9,_.-]*$ ]] || die "--exclude must be a comma-separated node list without spaces"
[[ $ACCOUNT =~ ^[A-Za-z0-9_.-]*$ ]] || die "--account must not contain spaces or special characters"
if [ "$DRY" = 0 ]; then
  for v in LOTO_PYTHON LOTO_CACHE_DIR LOTO_OUT LOTO_BASE_OUT; do [ -n "${!v:-}" ] || die "export $v first (see --help)"; done
fi
cd "$(dirname "$0")/../.."                                   # sbatch's submit folder = the checkout root
[ -f scripts/loto.py ] || die "cannot find the checkout root"
mkdir -p logs

COMMON=()
[ -n "$ACCOUNT" ] && COMMON+=(--account="$ACCOUNT")
[ -n "$EXCLUDE" ] && COMMON+=(--exclude="$EXCLUDE")
JOB=scripts/carc/loto_emL.slurm
SB="sbatch --parsable ${COMMON[*]+${COMMON[*]}}"
INNER="$SB --export=ALL,LOTO_EML_STAGE=inner --job-name=loto-eml-inner --array=0-26%$MAXP --mem=${INNER_MEM:-10G} --time=${INNER_TIME:-01:30:00}"
SELECT="$SB --export=ALL,LOTO_EML_STAGE=select --job-name=loto-eml-select --array=0 --mem=${SELECT_MEM:-4G} --time=${SELECT_TIME:-00:30:00}"
F3="$SB --export=ALL,LOTO_EML_STAGE=run --job-name=loto-eml-EMLF3 --array=0 --mem=${F3_MEM:-24G} --time=${F3_TIME:-02:00:00}"
SCORE="$SB --export=ALL,LOTO_EML_STAGE=run --job-name=loto-eml-EMLscore --array=1 --mem=${SCORE_MEM:-12G} --time=${SCORE_TIME:-01:30:00}"
AGG="$SB --export=ALL,LOTO_EML_STAGE=aggregate --job-name=loto-eml-aggregate --array=0 --mem=${AGG_MEM:-8G} --time=${AGG_TIME:-01:00:00}"

submit() {                                                   # submit "<sbatch command>" "<dependency or empty>"
  local cmd="$1" dep="$2" id
  [ -n "$dep" ] && cmd="$cmd --dependency=afterany:$dep"
  cmd="$cmd $JOB"
  if [ "$DRY" = 1 ]; then
    echo "$cmd" >&2
    echo "<$(echo "$cmd" | sed 's/.*--job-name=\([^ ]*\).*/\1/')>"
    return 0
  fi
  read -r -a argv <<< "$cmd"                                 # no spaces inside any argument (checked above)
  id=$("${argv[@]}")
  echo "job ${id%%;*}: $cmd" >&2
  echo "${id%%;*}"
}

DEP=""
case $FROM in inner) DEP=$(submit "$INNER" "") ;; esac
case $FROM in inner|select) DEP=$(submit "$SELECT" "$DEP") ;; esac
case $FROM in inner|select|run)
  A=$(submit "$F3" "$DEP"); B=$(submit "$SCORE" "$DEP"); DEP="$A:$B" ;;
esac
AJOB=$(submit "$AGG" "$DEP")
[ "$DRY" = 1 ] && exit 0
echo "aggregate job $AJOB runs last; it exits 4 and lists what to rerun if anything is missing"
echo "check: sacct -j <job ids above> --format=JobID,Elapsed,MaxRSS,State,ExitCode"
