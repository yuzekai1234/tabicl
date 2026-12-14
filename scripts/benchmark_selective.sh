#!/usr/bin/env bash
# Same A800 deployment and logging layout as eval_selective.sh.
# GPUS=0,1,2,3,4,5,6,7 bash scripts/benchmark_selective.sh bench_v1 /path/to/reader.ckpt
set -euo pipefail
NAME=${1:?new run name}
CKPT=${2:?frozen-base reader checkpoint}
shift 2
GPUS=${GPUS:-0}
SCRIPT=scripts/benchmark_selective.py
if [[ ${REAL:-0} == 1 ]]; then
    SCRIPT=scripts/benchmark_selective_real.py
elif [[ ${TRAIN_BENCH:-0} == 1 ]]; then
    SCRIPT=scripts/benchmark_selective_train.py
fi
ROOT=/data/yzk/tabicl
DIR=$ROOT/logs/selective/$NAME
[[ $NAME =~ ^[A-Za-z0-9_-]+$ && -f "$CKPT" && ! -e "$ROOT/results/selective/$NAME" ]] || exit 2
[[ $GPUS =~ ^[0-7](,[0-7])*$ ]] || exit 2
IFS=, read -r -a ids <<< "$GPUS"
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "${#ids[@]}" ]] || exit 2
mkdir -p "$(dirname "$DIR")"
mkdir "$DIR"
trap 'echo $? > "$DIR/exit_code"' EXIT
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
pids=()
for i in "${!ids[@]}"; do
    CUDA_VISIBLE_DEVICES="${ids[i]}" python -u "$SCRIPT" \
        --name "$NAME" --ckpt "$CKPT" --shard "$i" --shards "${#ids[@]}" "$@" > "$DIR/$i.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
