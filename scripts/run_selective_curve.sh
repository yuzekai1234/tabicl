#!/usr/bin/env bash
# Source: a272 and a286 first-call protocols, a294 and a296 paired feature sets.
# A800 after activating tabicl. No held-out tasks in this recipe.
# bash scripts/run_selective_curve.sh a299_dev 7 execute
set -euo pipefail

NAME=${1:?fresh run name}
STAGE=development
GPUS=${2:?comma separated device IDs}
MODE=${3:-plan}
IFS=, read -ra GPU_LIST <<< "$GPUS"
[[ $# -le 3 && "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ ${#GPU_LIST[@]} == "$(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l)" ]] || exit 2
[[ "$MODE" == "plan" || "$MODE" == "execute" ]] || exit 2
[[ -f scripts/measure_selective_extension.py && -f scripts/study_selective_native.py && -d src/tabicl ]] || exit 2

export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONHASHSEED=0
# Compare fixed-budget insertion with a read-only output, and use the same
# additional score from the K=N/4 partition on all N real neural rows.
POINTS=(
    full stock fullblend fullcombo
    subset25 only25 bareresolution25 barevariance25
    fastlate25 fastresolution25 fastvariance25
    treeresolution25 treevariance25 routedresolution25 routedvariance25
    combolate25 comboresolution25 combovariance25 comboinput25
    compositeresolution25 compositevariance25
    p25 p35 p45 p55 p65 p75 p85
)
EXEC=()
if [[ "$MODE" == "execute" ]]; then EXEC=(--execute); fi
python -u scripts/measure_selective_extension.py \
    --name "$NAME" \
    --collection "$STAGE" \
    --devices "${GPU_LIST[@]}" \
    --seeds 17 \
    --repeats 3 \
    --points "${POINTS[@]}" \
    "${EXEC[@]}"
