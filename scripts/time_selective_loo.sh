#!/usr/bin/env bash
# A182 quality winner, with reference PyTorch fit for every method.
# GPUS=0,1,2,3 bash scripts/time_selective_loo.sh a190_wall
# Set MODE=resident to exclude only the initial model load.
set -euo pipefail

NAME=${1:?a new run name is required}
GPUS=${GPUS:-0,1,2,3}
ROOT=/data/yzk/tabicl
REPEATS=${REPEATS:-3}
MODE=${MODE:-wall}
IFS=, read -r -a devices <<< "$GPUS"
[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$GPUS" =~ ^[0-7](,[0-7])*$ && "$REPEATS" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $(printf '%s\n' "${devices[@]}" | sort -u | wc -l) == "${#devices[@]}" ]] || exit 2
[[ ! -e "$ROOT/logs/selective/$NAME" && -f scripts/queue_selective_scale.py ]] || exit 2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"

points=(dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0)
cases=(queries/0/0/amp medium/16384/0/amp)
options=(--timed --repeats "$REPEATS")
if [[ "$MODE" == resident ]]; then
    options+=(--preloaded)
elif [[ "$MODE" != wall ]]; then
    exit 2
fi
for fraction in bp1250 f25 f50; do
    for method in looboth looshift; do
        points+=("a1_sample_codes${method}_4096_first/1/$fraction")
    done
done
# Isolate the effect of a late mixture, the intercept, and retaining a KV cache.
for method in loo loobase loobothidx; do
    points+=("a1_sample_codes${method}_4096_first/1/f25")
done
# Fixed, label-independent resolution along the unaugmented latency curve.
for fraction in bp1250 f20 f25 f30 f35 f40 f45 f50 f55 f60 f65 f70 f75 f80 f85 f90 f95; do
    points+=("t1_codessample_first/1/$fraction")
done
python -u scripts/queue_selective_scale.py \
    --name "$NAME" \
    --cases "${cases[@]}" \
    --devices "${devices[@]}" \
    --sample_seeds 17 \
    --points "${points[@]}" \
    "${options[@]}"
