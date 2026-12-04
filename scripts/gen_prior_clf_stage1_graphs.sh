#!/bin/bash
# Generate the classifier stage-1 prior together with the causal graph of every dataset.
#
# Same prior settings as the ones train_v2_clf_stage1.sh passes to the graph_scm prior
# (10000 batches x 64 datasets, batch_size_per_gp=16, seq_len_per_gp, both filters on, act warping off).
# Differs from the old (deleted) prior/clf_stage1_10k_gp16 only by --save_graphs True, which writes
# batch_XXXXXX_graphs.pkl next to each batch (see src/tabicl/prior/graph_lib/_record.py).
# Recording only reads fitted objects, so the data distribution is unchanged.
#
# Usage (on the server, inside tmux):  bash scripts/gen_prior_clf_stage1_graphs.sh
# Resume after an interruption:        RESUME_FROM=<first missing batch> bash scripts/gen_prior_clf_stage1_graphs.sh
# Synthetic val / test sets for TabICL (same distribution, separate dirs so the training loader never reads them):
#   SAVE_DIR=$DATA_ROOT/prior/clf_stage1_val_gp16_graphs NUM_BATCHES=50 bash scripts/gen_prior_clf_stage1_graphs.sh
#   SAVE_DIR=$DATA_ROOT/prior/clf_stage1_test_gp16_graphs NUM_BATCHES=200 bash scripts/gen_prior_clf_stage1_graphs.sh

set -e

DATA_ROOT=/data/yzk/tableicl
CODE_ROOT=/data/yzk/tabicl
SAVE_DIR=${SAVE_DIR:-$DATA_ROOT/prior/clf_stage1_10k_gp16_graphs}
NUM_BATCHES=${NUM_BATCHES:-10000}
RESUME_FROM=${RESUME_FROM:-0}
N_JOBS=${N_JOBS:-48}

if [ "$RESUME_FROM" -eq 0 ] && [ -e "$SAVE_DIR/batch_000000.pt" ]; then
    echo "$SAVE_DIR already contains batches; set RESUME_FROM to continue instead of overwriting" >&2
    exit 1
fi

# many workers exchange tensors through file descriptors ("received 0 items of ancdata" with the default 1024)
ulimit -n 65536

source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd $CODE_ROOT

python -m tabicl.prior \
    --save_dir $SAVE_DIR \
    --num_batches $((NUM_BATCHES - RESUME_FROM)) \
    --resume_from $RESUME_FROM \
    --batch_size 64 \
    --batch_size_per_gp 16 \
    --min_features 1 \
    --max_features 100 \
    --max_classes 10 \
    --max_seq_len 1024 \
    --min_train_size 0.3 \
    --max_train_size 0.9 \
    --seq_len_per_gp True \
    --prior_type graph_scm \
    --graph_noise False \
    --filter_unpredictable_graphs True \
    --filter_unpredictable_datasets True \
    --allow_act_warping False \
    --min_n_nodes 2 \
    --max_n_nodes 32 \
    --cauchy_dag_offset 0.0 \
    --n_jobs $N_JOBS \
    --save_graphs True
