#!/bin/bash
# Graph injection upper-bound experiment v2 (docs/delevopment/Inject.md), CLASSIFIER.
#
# Continues the stage 1 baseline (train_v2_clf_stage1.sh, stage1_gp16/step-10000) for STEPS more steps on the same
# prior (or trains from scratch when FROM_SCRATCH=True), in modes that share the training recipe:
#
#   MODE=inject   v2 column information into TF_col + v2 column/CLS relations into TF_row
#   MODE=shuffle  same, but the graph information is permuted across the columns of every table (control: rules
#                 out gains from the extra parameters and higher injector LR alone)
#   MODE=order    no vector injection, only permute valid columns so same-node columns become contiguous (control
#                 for ORDER_COLS=True: isolates feature-grouping alignment from GNN representation injection)
#   MODE=truth    inject selected exported SCM labels through ColInjector to measure a per-task upper bound
#   MODE=base     no injection (control: rules out gains from the extra training steps alone)
#
# Deviations from the v1 injection recipe:
#   - --graph_col_v2 True: query-side inducing-point FiLM + ColEmbedding exit residual + y_h-contextualized same_y +
#     per-table random Haar-orthogonal SCM node IDs (avoids stage-2 softmax cancellation of uniform summary shifts).
#   - --graph_rel_v2 True: max + mean column-pair pooling + per-block head weights + CLS <-> token biases across all
#     TF_row blocks including the final CLS readout block.
#   - --graph_lr 1e-3: places graph_injector in a dedicated AdamW group (use_muon=False) at 10x the backbone LR so
#     zero-initialized injection heads escape the 2% perturbation regime before cosine decay ends.
#   - STEPS=3000 (was 2000): extends the cosine horizon so effective updates continue past step 1000.
#   - Optional ORDER_COLS=True (--graph_order_cols) and GRAPH_FREEZE_STEPS (--graph_freeze_steps).
#
# Column-SSL injection (COLSSL_CKPT=<scripts/train_col_ssl.py checkpoint>): instead of exported GNN representations,
# a frozen column encoder inside the model computes column / column-pair representations from the training rows on
# the fly and ColInjector feeds them into the same v2 entry points (no GRAPH_DIR). MODE=inject / shuffle / base as
# above, plus MODE=untrained: same encoder with only its TabICL init weights (control for the SSL training itself).
#
# Usage:
#   MODE=inject NUM_GPUS=4 bash scripts/train_v2_clf_stage1_inject.sh
#   MODE=inject ORDER_COLS=True NUM_GPUS=4 bash scripts/train_v2_clf_stage1_inject.sh
#   MODE=inject GRAPH_RUN=labels_v1 GRAPH_DIM=24 NUM_GPUS=8 bash scripts/train_v2_clf_stage1_inject.sh
#   MODE=inject FROM_SCRATCH=True STEPS=10000 LR=8e-4 GRAPH_LR=8e-4 NUM_GPUS=4 bash scripts/train_v2_clf_stage1_inject.sh
#   MODE=inject COLSSL_CKPT=$DATA_ROOT/checkpoints/col_ssl/colssl_e1_init10k/last.ckpt FROM_SCRATCH=True LR=8e-4 \
#       GRAPH_LR=8e-4 NUM_GPUS=4 bash scripts/train_v2_clf_stage1_inject.sh

MODE=${MODE:-inject}
NUM_GPUS=${NUM_GPUS:-4}
STEPS=${STEPS:-3000}
LR=${LR:-1e-4}
GRAPH_LR=${GRAPH_LR:-1e-3}
GRAPH_FREEZE_STEPS=${GRAPH_FREEZE_STEPS:-0}
COL_V2=${COL_V2:-True}
REL_V2=${REL_V2:-True}
ORDER_COLS=${ORDER_COLS:-False}
FROM_SCRATCH=${FROM_SCRATCH:-False}
WANDB_LOG=${WANDB_LOG:-True}                               # False for smoke tests
DATA_ROOT=/data/yzk/tableicl
CODE_ROOT=/data/yzk/tabicl
DEFAULT_PRIOR_DIR=$DATA_ROOT/prior/clf_stage1_10k_gp16_graphs
PRIOR_DIR=${PRIOR_DIR:-$DEFAULT_PRIOR_DIR}
# GRAPH_RUN=labels_v1 GRAPH_DIM=24: raw structural labels (scripts/export_graph_labels.py) instead of GNN representations
GRAPH_RUN=${GRAPH_RUN:-gnn_r9_res_ep10}
GRAPH_DIM=${GRAPH_DIM:-128}
# GRAPH_COL_DIM=9 for GNN runs trained with train_gnn.py --inferable (their col_x has its own 9-dim layout)
GRAPH_COL_DIM=${GRAPH_COL_DIM:-12}
# Y_COL_X=True: also inject Y's own column vector (converter mode = label noise type); off in the upstream recipe
Y_COL_X=${Y_COL_X:-False}
GRAPH_DIR=$DATA_ROOT/gnn_emb/$GRAPH_RUN/clf_stage1_10k_gp16_graphs
BASE_CKPT=$DATA_ROOT/checkpoints/tabiclv2-clf/stage1_gp16/step-10000.ckpt
COLSSL_CKPT=${COLSSL_CKPT:-}                               # set: column-SSL injection instead of GRAPH_RUN
COLSSL_MAX_ROWS=${COLSSL_MAX_ROWS:-512}
TRUTH_TASKS=${TRUTH_TASKS:-}                               # e.g. "C1" or "R1 R2b"
COLSSL_LABEL_DIR=${COLSSL_LABEL_DIR:-}                     # defaults to col_ssl_labels/<prior dir name>

TRUTH_ARGS=()
if [[ $MODE == truth ]]; then
    read -r -a TASKS <<< "$TRUTH_TASKS"
    if [[ ${#TASKS[@]} == 0 || -n $COLSSL_CKPT || $ORDER_COLS == True ]]; then
        echo "MODE=truth requires TRUTH_TASKS and is exclusive with COLSSL_CKPT and ORDER_COLS=True" >&2
        exit 1
    fi
    for task in "${TASKS[@]}"; do
        case $task in
            C1|R1|C2|C4|Y1|R2b|C5|R3) ;;
            *) echo "Unknown truth task $task" >&2; exit 1 ;;
        esac
    done
    TRUTH_ARGS=(--colssl_truth_tasks "${TASKS[@]}")
    if [[ -n $COLSSL_LABEL_DIR ]]; then TRUTH_ARGS+=(--colssl_label_dir "$COLSSL_LABEL_DIR"); fi
    TASK_TAG=$(IFS=_; echo "${TASKS[*]}")
fi

TAG="v2"
if [[ $ORDER_COLS == True ]]; then TAG="${TAG}_ord"; fi
if [[ $FROM_SCRATCH == True ]]; then TAG="${TAG}_scratch"; fi
if [[ -n $COLSSL_CKPT ]]; then
    TAG="${TAG}_$(basename $(dirname $COLSSL_CKPT))"       # e.g. v2_scratch_colssl_e1_init10k
else
    if [[ $GRAPH_RUN != gnn_r9_res_ep10 ]]; then TAG="${TAG}_${GRAPH_RUN}"; fi
    if [[ $Y_COL_X == True ]]; then TAG="${TAG}_ycol"; fi
fi
PRIOR_NAME=$(basename "$PRIOR_DIR")
if [[ $MODE == truth || $PRIOR_DIR != "$DEFAULT_PRIOR_DIR" ]]; then
    if [[ $PRIOR_NAME == clf_stage1_value_gp16 ]]; then PRIOR_NAME=value; fi
    TAG="${TAG}_${PRIOR_NAME}"
fi
MODE_TAG=$MODE
if [[ $MODE == truth ]]; then MODE_TAG="truth_${TASK_TAG}"; fi
RUN_NAME=${RUN_NAME:-stage1_${TAG}_${MODE_TAG}_s${STEPS}}
# new dir per run: the trainer resumes from the latest step-*.ckpt in checkpoint_dir
CKPT_DIR=${CKPT_DIR:-$DATA_ROOT/checkpoints/tabiclv2-clf/inject/$RUN_NAME}

COMMON_GRAPH="--graph_dir $GRAPH_DIR --graph_dim $GRAPH_DIM --graph_col_dim $GRAPH_COL_DIM --graph_y_col_x $Y_COL_X --graph_col_v2 $COL_V2 --graph_rel_v2 $REL_V2 --graph_order_cols $ORDER_COLS --graph_lr $GRAPH_LR --graph_freeze_steps $GRAPH_FREEZE_STEPS"
COMMON_COLSSL="--colssl_ckpt $COLSSL_CKPT --colssl_max_rows $COLSSL_MAX_ROWS --graph_lr $GRAPH_LR --graph_freeze_steps $GRAPH_FREEZE_STEPS"
if [[ $MODE == truth ]]; then
    GRAPH_ARGS="--graph_lr $GRAPH_LR --graph_freeze_steps $GRAPH_FREEZE_STEPS"
elif [[ -n $COLSSL_CKPT ]]; then
    if [[ ! -f $COLSSL_CKPT ]]; then echo "Column-SSL checkpoint $COLSSL_CKPT not found" >&2; exit 1; fi
    case $MODE in
        inject)    GRAPH_ARGS="$COMMON_COLSSL" ;;
        shuffle)   GRAPH_ARGS="$COMMON_COLSSL --graph_shuffle True" ;;
        untrained) GRAPH_ARGS="$COMMON_COLSSL --colssl_untrained True" ;;
        base)      GRAPH_ARGS="" ;;
        *) echo "Unknown MODE=$MODE with COLSSL_CKPT (inject / shuffle / untrained / base)" >&2; exit 1 ;;
    esac
else
    case $MODE in
        inject)  GRAPH_ARGS="$COMMON_GRAPH --graph_inject_col True --graph_inject_rel True" ;;
        shuffle) GRAPH_ARGS="$COMMON_GRAPH --graph_inject_col True --graph_inject_rel True --graph_shuffle True" ;;
        order)   GRAPH_ARGS="--graph_dir $GRAPH_DIR --graph_order_cols True" ;;
        base)    GRAPH_ARGS="" ;;
        *) echo "Unknown MODE=$MODE (inject / shuffle / order / base)" >&2; exit 1 ;;
    esac
fi

BATCH_SIZE=64
GP_SIZE=16                                                 # must match batch_size_per_gp of PRIOR_DIR
PER_GPU_BATCH=$(( BATCH_SIZE / NUM_GPUS ))
MICRO_BATCH=${MICRO_BATCH:-$(( PER_GPU_BATCH < GP_SIZE ? PER_GPU_BATCH : GP_SIZE ))}
if (( BATCH_SIZE % NUM_GPUS != 0 || GP_SIZE % MICRO_BATCH != 0 || PER_GPU_BATCH % MICRO_BATCH != 0 )); then
    echo "Invalid config: BATCH_SIZE=$BATCH_SIZE NUM_GPUS=$NUM_GPUS GP_SIZE=$GP_SIZE MICRO_BATCH=$MICRO_BATCH" >&2
    exit 1
fi
if [[ $FROM_SCRATCH != True && ! -f $BASE_CKPT ]]; then
    echo "Baseline checkpoint $BASE_CKPT not found" >&2
    exit 1
fi

# Reserve a fresh directory for every truth run and every baseline on a replacement prior.
if [[ $MODE == truth || ( $MODE == base && $PRIOR_DIR != "$DEFAULT_PRIOR_DIR" ) ]]; then
    if ! mkdir -p -- "$(dirname "$CKPT_DIR")" || ! mkdir -- "$CKPT_DIR"; then
        echo "Cannot reserve a fresh checkpoint directory: $CKPT_DIR" >&2
        exit 1
    fi
fi

# --checkpoint_path overrides auto-resume, so only pass the baseline on the first start of a continued run
if ls $CKPT_DIR/step-*.ckpt >/dev/null 2>&1; then
    LOAD_ARGS="--only_load_model False"
    echo "Resuming $RUN_NAME from $CKPT_DIR"
elif [[ $FROM_SCRATCH == True ]]; then
    LOAD_ARGS=""
    echo "Starting $RUN_NAME from scratch"
else
    LOAD_ARGS="--checkpoint_path $BASE_CKPT --only_load_model True"
fi
echo "MODE=$MODE RUN_NAME=$RUN_NAME NUM_GPUS=$NUM_GPUS per-GPU batch=$PER_GPU_BATCH micro=$MICRO_BATCH steps=$STEPS lr=$LR graph_lr=$GRAPH_LR order_cols=$ORDER_COLS"

torchrun --standalone --nproc_per_node=$NUM_GPUS -m tabicl.train \
            --wandb_log $WANDB_LOG \
            --wandb_mode online \
            --wandb_dir $CODE_ROOT/logs/swanlab \
            --wandb_project TabICLv2-inject \
            --wandb_name $RUN_NAME \
            --device cuda \
            --dtype bfloat16 \
            --amp True \
            --np_seed 42 \
            --torch_seed 42 \
            --max_steps $STEPS \
            --batch_size $BATCH_SIZE \
            --micro_batch_size $MICRO_BATCH \
            --lr $LR \
            --muon True \
            --beta1 0.9 \
            --weight_decay 0.01 \
            --use_cautious_wd False \
            --scheduler cosine_with_restarts \
            --warmup_proportion 0.05 \
            --cosine_num_cycles 1 \
            --cosine_amplitude_decay 1 \
            --cosine_lr_end 1e-7 \
            --gradient_clipping 10.0 \
            --prior_type graph_scm \
            --prior_device cpu \
            --prior_dir $PRIOR_DIR \
            --batch_size_per_gp $GP_SIZE \
            --max_classes 10 \
            --max_seq_len 1024 \
            --embed_dim 128 \
            --col_num_blocks 3 \
            --col_nhead 8 \
            --col_num_inds 128 \
            --col_affine False \
            --col_feature_group same \
            --col_feature_group_size 3 \
            --col_target_aware True \
            --col_ssmax True \
            --row_num_blocks 3 \
            --row_nhead 8 \
            --row_num_cls 4 \
            --row_rope_base 100000 \
            --row_rope_interleaved False \
            --icl_num_blocks 12 \
            --icl_nhead 8 \
            --icl_ssmax True \
            --ssmax_type qassmax-mlp-elementwise \
            --ff_factor 2 \
            --norm_first True \
            --zero_init False \
            --use_flash_attn3 False \
            --checkpoint_dir $CKPT_DIR \
            --save_temp_every 500 \
            --save_perm_every $STEPS \
            $LOAD_ARGS \
            $GRAPH_ARGS \
            "${TRUTH_ARGS[@]}"
