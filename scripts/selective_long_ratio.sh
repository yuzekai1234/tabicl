#!/usr/bin/env bash
# Follow-up to selective_adapt_long.sh. A800-80G-8, tabicl environment.
# bash scripts/selective_long_ratio.sh prior long03
# bash scripts/selective_long_ratio.sh cache long03
# bash scripts/selective_long_ratio.sh train long03 a38_ratio
#
# At inference a 1/4 or 1/8 support fraction is common. Train at longer lengths
# and K=1024, an intermediate step between the old K=256 and real K=4096.
# Split the operations so CPU generation need not idle the GPUs. Use a new name
# for each experiment. Do not run generation concurrently with timing studies.
set -euo pipefail

ACTION=${1:?prior, cache or train}
DATA=${2:?new data source name}
NAME=${3:-}
ROOT=/data/yzk/tableicl
FILES=${FILES:-128}
VAL=16
# Keep a GP16 group and batch size 64. Bound teacher cost via maximum width.
export MIN_LENGTH=${MIN_LENGTH:-6144} MAX_LENGTH=${MAX_LENGTH:-16384}
export FEATURES=${FEATURES:-50} JOBS=${JOBS:-40}
export BASE_CKPT=${BASE_CKPT:-$ROOT/checkpoints/rars/a30_long/step-1024.ckpt}
export K=${K:-1024} READER_LR=${READER_LR:-0.0002}
export STEPS=${STEPS:-128} SAVE=${SAVE:-64}
export ROW_CACHE=$ROOT/graph_enc/rars_${DATA}_rows

[[ $DATA =~ ^[A-Za-z0-9_-]+$ && $FILES =~ ^[1-9][0-9]*$ ]] || exit 2
(( FILES % 8 == 0 )) || exit 2
case "$ACTION" in
    prior)
        bash scripts/generate_selective_prior.sh "$DATA" "$FILES" "$VAL"
        ;;
    cache)
        for split in train val; do
            (cd "$ROOT/prior/rars_${DATA}/$split" && sha256sum --quiet -c SHA256SUMS)
        done
        SOURCE_NAME=rars_$DATA bash scripts/cache_selective.sh "${DATA}_rows" 0 "$FILES"
        ;;
    train)
        [[ $NAME =~ ^[A-Za-z0-9_-]+$ && $STEPS =~ ^[1-9][0-9]*$ && $K =~ ^[1-9][0-9]*$ ]] || exit 2
        (( STEPS <= FILES && K < MIN_LENGTH * 79 / 100 )) || exit 2
        bash scripts/selective_adapt_long.sh "$NAME"
        ;;
    *)
        echo "Choose prior, cache or train" >&2
        exit 2
        ;;
esac
