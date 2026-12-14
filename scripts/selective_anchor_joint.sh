#!/usr/bin/env bash
# Based on scripts/train_selective_anchor.sh. Compare the adapter-only pilot
# against updating the first two ICL blocks and matching teacher states
# at the same depth, with the same data and active-row schedule.
# Example: bash scripts/selective_anchor_joint.sh a86_joint
set -euo pipefail

NAME=${1:?fresh run name}
export STEPS=${STEPS:-256} SAVE=${SAVE:-128}
export OBSERVE=2 LR=0.00001
[[ -f scripts/train_selective_anchor.sh ]] || exit 2
# 0.2 multiplies the normalized hidden-state mean squared error.
bash scripts/train_selective_anchor.sh "$NAME" keys 2 0.2
