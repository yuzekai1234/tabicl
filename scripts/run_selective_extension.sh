#!/usr/bin/env bash
# Sources: a286 timing, a295 external splits, a296 and a301 fixed-budget dictionaries.
# On A800 with tabicl active, at the research deployment root, under tmux:
# bash scripts/run_selective_extension.sh a303_new uci 4 execute
# Here uci opens only the six new archives described by extension_295.
# bash scripts/run_selective_extension.sh a303_again followup 1,3,5 execute
# No inference without an explicit fourth argument. Reproduction requires new run names.
set -euo pipefail

NAME=${1:?fresh run name}
STAGE=${2:?uci or followup}
GPUS=${3:?comma separated device IDs}
MODE=${4:-plan}
IFS=, read -ra GPU_LIST <<< "$GPUS"
[[ $# -le 4 && "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ ${#GPU_LIST[@]} == "$(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l)" ]] || exit 2
[[ "$MODE" == "plan" || "$MODE" == "execute" ]] || exit 2
[[ -f scripts/measure_selective_interactions.py && -f scripts/study_selective_native.py && -d src/tabicl ]] || exit 2

export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONHASHSEED=0
[[ "$STAGE" == "uci" || "$STAGE" == "followup" ]] || exit 2

# The same two matched full comparators use the quarter partition.
# Keep input-only and read-only recovery separate from the primary method.
POINTS=(
    full stock fullpair fullcombo
    subset25 only25 bareresolution25 barevariance25
    barepairlate25 barepairresolve25 barepairvariance25 barepairinput25
    bareunionvariance25 barethirdvariance25 fastvariance25 treevariance25
    routedvariance25 combolate25 combovariance25
    subset50 barepairlate50 barepairvariance50 combovariance50
    p25 p35 p40 p50 p55 p65 p70 p80 p90
)
EXEC=()
if [[ "$MODE" == "execute" ]]; then EXEC=(--execute); fi
python -u scripts/measure_selective_interactions.py \
    --name "$NAME" \
    --collection "$STAGE" \
    --devices "${GPU_LIST[@]}" \
    --seeds 17 71 209 \
    --repeats 3 \
    --points "${POINTS[@]}" \
    "${EXEC[@]}"
