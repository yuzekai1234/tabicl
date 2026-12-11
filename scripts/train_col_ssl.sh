#!/bin/bash
# Self-supervised training of the TabICL-based column encoder (scripts/train_col_ssl.py, col_ssl_tasks.csv).
#
# One GPU per run (3M parameters, no DDP), so the ablations run side by side. Shared setup:
#   - training data: files 3000-9999 of the stage 1 prior (448k tables). From-scratch 3000-step injection runs with
#     batch 64 read files 0-2999, so the encoder never sees the tables its embeddings are later injected for;
#   - labels: col_ssl_labels/<prior> (scripts/export_col_ssl_labels.py); R2a / C1b not available yet;
#   - val: 20 files of the val prior every 1000 steps, plus 20 training files to measure memorization.
#
# Runs:
#   RUN=E1  init from stage1_gp16/step-10000, TF_col / TF_row at lr 1e-4, new modules at 1e-3 (main)
#   RUN=E2  random init, everything at 1e-3 (does the pretrained backbone help?)
#   RUN=E3  init from step-10000 with TF_col / TF_row frozen (does SSL need to adapt the backbone?)
#   RUN=E4  as E1 without the row-pooled pair statistic B_ij (--pair_rank 0)
#   RUN=V1  as E1 on the value-label prior (scripts/gen_col_value_prior.py): adds C5 / R3, counted on extra rows of
#           each table's SCM; separate prior, so all its files are used (no injection run reads them)
#   RUN=K1  as V1 with only the tasks whose SCM-truth injection helped (C1, C5; per-task truth runs of 2026-12-10).
#           R1 shares the hop head with C1, so it is kept in --tasks but weighted 0. Trains on value-prior files
#           3000-6999 only: the value-prior injection runs read files 0-2999
#
# Usage:
#   RUN=E1 GPU=0 bash scripts/train_col_ssl.sh
#   RUN=E1 GPU=0 EPOCHS=2 SUFFIX=_ep2 bash scripts/train_col_ssl.sh

RUN=${RUN:-E1}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-1}
SUFFIX=${SUFFIX:-}
DATA_ROOT=/data/yzk/tableicl
CODE_ROOT=/data/yzk/tabicl
PRIOR_DIR=$DATA_ROOT/prior/clf_stage1_10k_gp16_graphs
VAL_PRIOR_DIR=$DATA_ROOT/prior/clf_stage1_val_gp16_graphs
INIT_CKPT=$DATA_ROOT/checkpoints/tabiclv2-clf/stage1_gp16/step-10000.ckpt
TRAIN_FILE_START=3000                                      # files 0-2999 are used by the 3000-step injection runs
SWANLAB_PROJECT=${SWANLAB_PROJECT:-TabICLv2-colssl}

case $RUN in
    E1) NAME=colssl_e1_init10k; RUN_ARGS="--init_ckpt $INIT_CKPT" ;;
    E2) NAME=colssl_e2_scratch; RUN_ARGS="--init_ckpt none" ;;
    E3) NAME=colssl_e3_frozen;  RUN_ARGS="--init_ckpt $INIT_CKPT --freeze_backbone True" ;;
    E4) NAME=colssl_e4_nopair;  RUN_ARGS="--init_ckpt $INIT_CKPT --pair_rank 0" ;;
    V1) NAME=colssl_v1_value;   RUN_ARGS="--init_ckpt $INIT_CKPT"
        PRIOR_DIR=$DATA_ROOT/prior/clf_stage1_value_gp16
        VAL_PRIOR_DIR=$DATA_ROOT/prior/clf_stage1_value_val_gp16
        TRAIN_FILE_START=0 ;;
    K1) NAME=colssl_k1_c1c5;    RUN_ARGS="--init_ckpt $INIT_CKPT --tasks hop value --loss_weights R1=0"
        PRIOR_DIR=$DATA_ROOT/prior/clf_stage1_value_gp16
        VAL_PRIOR_DIR=$DATA_ROOT/prior/clf_stage1_value_val_gp16
        TRAIN_FILE_START=3000 ;;
    *) echo "Unknown RUN=$RUN (E1 / E2 / E3 / E4 / V1 / K1)" >&2; exit 1 ;;
esac
NAME=${NAME}${SUFFIX}

if [[ $RUN_ARGS == *"$INIT_CKPT"* && ! -f $INIT_CKPT ]]; then
    echo "Init checkpoint $INIT_CKPT not found" >&2
    exit 1
fi
if [[ ! -d $DATA_ROOT/col_ssl_labels/$(basename $PRIOR_DIR) ]]; then
    echo "No labels for $PRIOR_DIR; run scripts/export_col_ssl_labels.py run first" >&2
    exit 1
fi
# the script resumes from last.ckpt in its checkpoint dir, so a new experiment needs a new NAME / SUFFIX
if [[ -f $DATA_ROOT/checkpoints/col_ssl/$NAME/last.ckpt ]]; then
    echo "Resuming $NAME"
fi
echo "RUN=$RUN NAME=$NAME GPU=$GPU EPOCHS=$EPOCHS"

cd $CODE_ROOT
ulimit -n 65536                                            # DataLoader workers pass tensors as file descriptors
CUDA_VISIBLE_DEVICES=$GPU python scripts/train_col_ssl.py train \
            --name $NAME \
            --prior_dir $PRIOR_DIR \
            --val_prior_dir $VAL_PRIOR_DIR \
            --train_file_start $TRAIN_FILE_START \
            --val_max_files 20 \
            --train_eval_files 20 \
            $RUN_ARGS \
            --hop_k 3 \
            --files_per_step 1 \
            --micro_batch_size 8 \
            --max_rows 512 \
            --min_rows 64 \
            --permute_cols True \
            --epochs $EPOCHS \
            --lr 1e-3 \
            --backbone_lr 1e-4 \
            --weight_decay 0.01 \
            --warmup 500 \
            --clip 1.0 \
            --amp True \
            --num_workers 2 \
            --log_every 50 \
            --eval_every 1000 \
            --save_every 500 \
            --swanlab_project $SWANLAB_PROJECT \
            --device cuda:0
