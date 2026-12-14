#!/usr/bin/env bash
# Source: a219_wall, a220_trace, a223_views and a225_fixed development recipes.
# Run on A800 in the tabicl environment, from the deployment root, under tmux.
# The default validates a metadata-only plan. "execute" runs one registered grid.
# bash scripts/run_selective_transfer.sh a226 wall 4,5,6,7 execute
set -euo pipefail

NAME=${1:?fresh experiment prefix}
STAGE=${2:?required grid}
GPUS=${3:?comma separated device IDs}
MODE=${4:-plan}
IFS=, read -ra GPU_LIST <<< "$GPUS"
[[ $# -le 4 && "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ ${#GPU_LIST[@]} == "$(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l)" ]] || exit 2
[[ "$MODE" == "plan" || "$MODE" == "execute" ]] || exit 2
[[ -f scripts/queue_selective_transfer.py && -f scripts/study_selective_native.py && -d src/tabicl ]] || exit 2

export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONHASHSEED=0
SUITES=(tabarena talent)
BANDS=(long/16384/0 medium/8193/16383)
RUN="${NAME}_${STAGE}"
EXEC=()
if [[ "$MODE" == "execute" ]]; then EXEC=(--execute); fi

case "$STAGE" in
    trace|local)
        # The no-tree ablation has its own run. Only the main causal study
        # includes the older learned reader, which uses a second checkpoint.
        if [[ "$STAGE" == "trace" ]]; then
            ARGS=(--profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 312 873 --original_delta)
        else
            ARGS=(--profiles 1/4 --sample_seeds 17 71 209 --memory local)
        fi
        CMD=(bash scripts/study_selective.sh "$RUN" --suites "${SUITES[@]}" --reader paired "${ARGS[@]}")
        if [[ "$MODE" == "plan" ]]; then
            printf 'RUNNER=study_selective_native GPUS=%s ' "$GPUS"
            printf '%q ' "${CMD[@]}"
            printf '\n'
        else
            RUNNER=study_selective_native GPUS="$GPUS" "${CMD[@]}"
        fi
        exit 0
        ;;
    wall)
        # Keep K fixed within each causal comparison. Rerun the estimator
        # independently, including one warmup and three recorded repetitions.
        POINTS=(
            dense/1/0
            t1_codes_first/1/0
            t1_codeskv_first/1/0
            t1_codesfold_first/1/0
            a1_sample_codespaired_4096_first/1/f25
            a1_sample_codespaired_4096_first/1/bp1250
            a1_sample_codespaired_4096_first/1/f50
            a1_sample_codespairedidx_4096_first/1/f25
            a1_sample_codespairedbase_4096_first/1/f25
            a1_sample_codespairedplain_4096_first/1/f25
            a1_sample_codespairedshift_4096_first/1/f25
            a1_sample_codescut_4096_first/1/f25
            a1_sample_codescount_4096_first/1/f25
            a1_sample_codeslooboth_4096_first/1/f25
            a1_sample_codesfold_4096_first/1/f25
            a1_impact_codespaired_4096_first/1/f25
            a1_guided_codespaired_4096_first/1/f25
            t1_codesimpact_first/1/bp1250
            t1_codesimpact_first/1/f25
            t1_codesimpact_first/1/f50
        )
        # Time matching selects by observed latency only. Denser coverage
        # around a quarter matters when the support set is very large.
        for k in bp1250 f15 f18 f20 f22 f25 f28 f31 f34 f37 f40 f45 f50 f55 f60 f65 f70 f75 f80 f85 f90 f95; do
            POINTS+=("t1_codessample_first/1/$k")
        done
        ;;
    resident)
        # Share only frozen weights. The optional fused path has a one-off
        # compiler cost that is outside these warm-process measurements.
        EXEC+=(--preloaded)
        POINTS=(
            dense/1/0
            t1_codes_first/1/0
            t1_codeskv_first/1/0
            t1_codesfold_first/1/0
            a1_sample_codespaired_4096_first/1/f25
            a1_sample_codespairedidx_4096_first/1/f25
            a1_sample_codespairedfused_4096_first/1/f25
            a1_sample_codespaired_4096_first/1/f50
            a1_sample_codespaired_4096_first/1/bp1250
            t1_codessample_first/1/f25
        )
        ;;
    views)
        # Charge every view. At 4 x 6.25% or 2 x 12.5%, support state
        # updates are about one quarter of ONE full view, before queries.
        POINTS=(
            dense/1/0
            dense/4/0
            av_first/4/0
            t1_codes_first/1/0
            a1_sample_codespaired_4096_first/1/f25
            a1_sample_paired_4096_first/1/f25
            am_sample_paired_4096_first/2/bp1250
            am_sample_paired_4096_first/4/bp625
            am_sample_count_4096_first/4/bp625
            am_sample_paired_4096_first/4/bp1250
            am_sample_paired_4096_first/4/f25
            am_sample_count_4096_first/4/f25
        )
        ;;
    fixed)
        # Absolute budgets for long tables only. Even K=8192 must leave
        # enough omitted rows for the shallow fit without any fallback.
        BANDS=(long/16384/0)
        POINTS=(t1_codes_first/1/0 a1_sample_codespaired_4096_first/1/f25)
        for k in 512 1024 2048 4096 8192; do
            POINTS+=(
                "a1_sample_codespaired_4096_first/1/$k"
                "a1_sample_codescut_4096_first/1/$k"
                "t1_codessample_first/1/$k"
            )
        done
        ;;
    *) exit 2 ;;
esac

python -u scripts/queue_selective_transfer.py \
    --name "$RUN" \
    --suites "${SUITES[@]}" \
    --cases "${BANDS[@]}" \
    --mode amp \
    --devices "${GPU_LIST[@]}" \
    --sample_seeds 17 \
    --timed \
    --repeats 3 \
    --points "${POINTS[@]}" \
    "${EXEC[@]}"
