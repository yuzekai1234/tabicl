#!/usr/bin/env bash
# Adapted from the a173_one grid. Isolate selector choice under the
# same class floor and omitted bank recipe, then repeat production
# prediction without collecting or comparing any untimed wall times.
# GPUS=0,1,2,3 bash scripts/replicate_selective_loo.sh a182_select
set -euo pipefail

NAME=${1:?a new run name is required}
GPUS=${GPUS:-0,1,2,3}
ROOT=/data/yzk/tabicl
REPEATS=${REPEATS:-3}
MODE=${MODE:-quality}
IFS=, read -r -a devices <<< "$GPUS"
[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$GPUS" =~ ^[0-7](,[0-7])*$ && "$REPEATS" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $(printf '%s\n' "${devices[@]}" | sort -u | wc -l) == "${#devices[@]}" ]] || exit 2
[[ ! -e "$ROOT/logs/selective/$NAME" && -f scripts/queue_selective_scale.py ]] || exit 2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"

points=(t1_codes_first/1/0 dense/1/0)
cases=(queries/0/0/amp)
seeds=(17 71 209 312 873 901 902 903 904 905 906 907 908)
options=()
if [[ "$MODE" == resident ]]; then
    # All methods use exactly one on-device copy of the official weights.
    seeds=(17)
    cases+=(long/32768/0/amp medium/16384/0/amp)
    options=(--timed --preloaded --repeats "$REPEATS")
    points+=(t1_codeskv_first/1/0 a1_guided_codesloobothidx_4096_first/1/f25)
elif [[ "$MODE" != quality ]]; then
    exit 2
fi
for fraction in bp1250 f25 f50; do
    points+=("t1_codessample_first/1/$fraction" "t1_codesimpact_first/1/$fraction")
    for selector in sample impact guided; do
        points+=("a1_${selector}_codeslooboth_4096_first/1/$fraction")
    done
done
# Separate the two output changes and the need for writing at fixed K.
points+=(a1_guided_codesloo_4096_first/1/f25 a1_guided_codeslooshift_4096_first/1/f25)
points+=(a1_guided_codesloobase_4096_first/1/f25 a1_guided_codesloolow_4096_first/1/f25)
points+=(a1_guided_codesloolocal_4096_first/1/f25)
python -u scripts/queue_selective_scale.py \
    --name "$NAME" \
    --cases "${cases[@]}" \
    --devices "${devices[@]}" \
    --sample_seeds "${seeds[@]}" \
    --points "${points[@]}" \
    "${options[@]}"
