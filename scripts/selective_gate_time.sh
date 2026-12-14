#!/usr/bin/env bash
# Based on queue_selective_scale.py. Use the same deletion metric across
# both partitions and the full-view timing controls. A800 conda tabicl.
# Usage: bash scripts/selective_gate_time.sh a78_general
set -euo pipefail

NAME=${1:?fresh run name}
ROOT=/data/yzk/tabicl
[[ $NAME =~ ^[a-zA-Z0-9_-]+$ && ! -e "$ROOT/logs/selective/$NAME" ]] || exit 2
[[ -f scripts/queue_selective_scale.py && -d src/tabicl ]] || exit 2
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
# Run all native queries in addition to the common 2048-query screen.
# Force identical column precision for each tiled reference and candidate.
exec python -u scripts/queue_selective_scale.py --name "$NAME" --cases native/0/2048/amp queries/0/0/amp \
    short/32768/2048/amp short32/32768/2048/fp32 --timed --repeats 3 --sample_seeds 17 --points dense/1/0 \
    t1_dense_inherit/1/0 t1_dense_first/1/0 t1_sample_first/1/f40 t1_sample_first/1/f50 t1_sample_first/1/f60 \
    t1_sample_first/1/f70 t1_sample_first/1/f80 t1_sample_first/1/f90 t1_impact_first/1/f60 t1_impact_first/1/f75 \
    t1_impact_first/1/f90 t2_gate_continuous_value_soft_first/1/f90 t2_gate_continuous_value_soft_first/1/f75 \
    t2_gate_continuous_value_mass90_first/1/f90 t2_gate_continuous_value_mass90_first/1/f75 \
    t4_gate_continuous_value_top2_first/1/f90 t4_gate_continuous_value_mass90_first/1/f90 \
    t4_gate_continuous_value_mass90_first/1/f75
