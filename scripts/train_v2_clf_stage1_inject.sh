#!/bin/bash
# Graph injection upper-bound experiment (docs/delevopment/Inject.md), CLASSIFIER, continued from stage 1.
#
# Continues the stage 1 baseline (train_v2_clf_stage1.sh, stage1_gp16/step-10000) for STEPS more steps on the same
# prior, in one of three modes that share everything else:
#
#   MODE=inject   column information into TF_col + column relations as TF_row attention bias
#   MODE=shuffle  same, but the graph information is permuted across the columns of every table (control: rules
#                 out gains from the extra parameters alone)
#   MODE=base     no injection (control: rules out gains from the extra training steps alone)
#
# The injector is zero-initialized, so all three start from exactly the baseline's predictions. The graph
# information comes from the frozen GNN gnn_r9_res_ep10 (node_h + NBF pair representations, exported with
# `scripts/train_gnn.py export --pair_repr`). Unlike stage 1, training restarts at a small LR with its own warmup and
# cosine decay (the baseline ended its schedule at 1e-7).
#
# Usage: MODE=inject NUM_GPUS=4 bash scripts/train_v2_clf_stage1_inject.sh

MODE=${MODE:-inject}
NUM_GPUS=${NUM_GPUS:-4}
STEPS=${STEPS:-2000}
LR=${LR:-1e-4}
WANDB_LOG=${WANDB_LOG:-True}                               # False for smoke tests
DATA_ROOT=/data/yzk/tableicl
CODE_ROOT=/data/yzk/tabicl
PRIOR_DIR=$DATA_ROOT/prior/clf_stage1_10k_gp16_graphs
GRAPH_DIR=$DATA_ROOT/gnn_emb/gnn_r9_res_ep10/clf_stage1_10k_gp16_graphs
BASE_CKPT=$DATA_ROOT/checkpoints/tabiclv2-clf/stage1_gp16/step-10000.ckpt
RUN_NAME=${RUN_NAME:-stage1_${MODE}_s${STEPS}}
# new dir per run: the trainer resumes from the latest step-*.ckpt in checkpoint_dir
CKPT_DIR=$DATA_ROOT/checkpoints/tabiclv2-clf/inject/$RUN_NAME

case $MODE in
    inject)  GRAPH_ARGS="--graph_dir $GRAPH_DIR --graph_inject_col True --graph_inject_rel True" ;;
    shuffle) GRAPH_ARGS="--graph_dir $GRAPH_DIR --graph_inject_col True --graph_inject_rel True --graph_shuffle True" ;;
    base)    GRAPH_ARGS="" ;;
    *) echo "Unknown MODE=$MODE (inject / shuffle / base)" >&2; exit 1 ;;
esac

BATCH_SIZE=64
GP_SIZE=16                                                 # must match batch_size_per_gp of PRIOR_DIR
PER_GPU_BATCH=$(( BATCH_SIZE / NUM_GPUS ))
MICRO_BATCH=${MICRO_BATCH:-$(( PER_GPU_BATCH < GP_SIZE ? PER_GPU_BATCH : GP_SIZE ))}
if (( BATCH_SIZE % NUM_GPUS != 0 || GP_SIZE % MICRO_BATCH != 0 || PER_GPU_BATCH % MICRO_BATCH != 0 )); then
    echo "Invalid config: BATCH_SIZE=$BATCH_SIZE NUM_GPUS=$NUM_GPUS GP_SIZE=$GP_SIZE MICRO_BATCH=$MICRO_BATCH" >&2
    exit 1
fi
if [[ ! -f $BASE_CKPT ]]; then
    echo "Baseline checkpoint $BASE_CKPT not found" >&2
    exit 1
fi

# --checkpoint_path overrides auto-resume, so only pass the baseline on the first start of this run
if ls $CKPT_DIR/step-*.ckpt >/dev/null 2>&1; then
    LOAD_ARGS="--only_load_model False"
    echo "Resuming $RUN_NAME from $CKPT_DIR"
else
    LOAD_ARGS="--checkpoint_path $BASE_CKPT --only_load_model True"
fi
echo "MODE=$MODE NUM_GPUS=$NUM_GPUS per-GPU batch=$PER_GPU_BATCH micro batch=$MICRO_BATCH steps=$STEPS lr=$LR"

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
            $GRAPH_ARGS
