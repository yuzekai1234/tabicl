#!/usr/bin/env bash
# Source: the single-view RARS classification protocol and TabICLv2 §6.
# Example on A800-80G-8 (new name per experiment)
#   tmux new-session -d -s rars_reg_repro 'bash scripts/run_rars_regression.sh reg_repro1'
# First launch is label-blind. Run report_rars_regression.py separately.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_SH="${CONDA_SH:-/home/yzk/miniconda3/etc/profile.d/conda.sh}"
export RARS_RESULTS="${RARS_RESULTS:-/data/yzk/tableicl/rars_reg_1213}"
export RARS_BENCH="${RARS_BENCH:-/data/yzk/tableicl/benchmark}"
export RARS_TALENT="${RARS_TALENT:-$ROOT/data/talent/data}"
export TABICL_CHECKPOINT_DIR="${TABICL_CHECKPOINT_DIR:-/data/yzk/tableicl/checkpoints/verify_selective_20261213_0245}"
DEVICES=(0 1 2 3)
RUN="${1:?Please specify an experiment name}"
MODE="${2:-main}"
SUITE="${3:-both}"

if [[ ! "$RUN" =~ ^[[:alnum:]][[:alnum:]_-]*$ ]]; then
    echo "Invalid experiment name" >&2
    exit 2
fi
case "$MODE" in
    main|reference|quarter|eighth|half|uniform|no_tree|blocks|read25|read50|read100) ;;
    *) echo "Unknown mode" >&2; exit 2 ;;
esac
case "$SUITE" in
    both) SUITES=(tabarena talent) ;;
    tabarena|talent|dev|tune|check) SUITES=("$SUITE") ;;
    *) echo "Unknown suite" >&2; exit 2 ;;
esac

source "$CONDA_SH"
conda activate tabicl
cd "$ROOT"
export PYTHONPATH="src:.:scripts:_tmp_scripts/vendor"
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
test -r "$TABICL_CHECKPOINT_DIR/tabicl-regressor-v2-20260212.ckpt"
test -r "$RARS_BENCH/splits/tabarena_reg.csv"
test -d "$RARS_TALENT"
python -c 'import catboost; assert catboost.__version__ == "1.2.8"'

# Use a new log directory on resume. Matching completed archives are validated.
LOG="$RARS_RESULTS/$RUN/logs/$(date -u +%Y%m%dT%H%M%SZ)_${MODE}_$$"
mkdir -p "$LOG"
echo "Logs in $LOG"
worker() {
    local index="$1"
    export CUDA_VISIBLE_DEVICES="${DEVICES[$index]}"
    local opts=(--out "$RUN" --suites "${SUITES[@]}" --worker "$index" --workers "${#DEVICES[@]}")
    case "$MODE" in
        main)
            python -u scripts/run_rars_reference.py "${opts[@]}"
            python -u scripts/compare_rars_regression.py "${opts[@]}"
            ;;
        reference) python -u scripts/run_rars_reference.py "${opts[@]}" ;;
        quarter) python -u scripts/compare_rars_regression.py "${opts[@]}" ;;
        eighth) python -u scripts/study_rars_regression.py "${opts[@]}" --denominator 8 ;;
        half) python -u scripts/study_rars_regression.py "${opts[@]}" --denominator 2 ;;
        uniform) python -u scripts/study_rars_regression.py "${opts[@]}" --denominator 4 --selection uniform ;;
        # Standalone tests of the reader. Keep the same primary quarter draw.
        no_tree) python -u scripts/study_rars_reg_reader.py "${opts[@]}" --reader no_tree --protocols single ;;
        blocks) python -u scripts/study_rars_reg_reader.py "${opts[@]}" --reader blocks ;;
        # Change only post-selection reader access in the two-bank experiment.
        read25|read50|read100)
            python -u scripts/study_rars_reg_access.py "${opts[@]}" --access "${MODE#read}"
            ;;
    esac
}

pids=()
for i in "${!DEVICES[@]}"; do
    worker "$i" >"$LOG/worker_$i.log" 2>&1 &
    pids+=($!)
done
code=0
for job in "${pids[@]}"; do
    wait "$job" || code=1
done
echo "$code" >"$LOG/status"
exit "$code"
