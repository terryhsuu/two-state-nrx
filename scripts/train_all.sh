#!/usr/bin/env bash
# Train StatefulNRX and its DeepRx reference from scratch for one seed:
#
#     bash scripts/train_all.sh 0
#
# About 8 hours on an RTX A5000 (20 GB of GPU memory). Checkpoints and logs go to runs/seed<seed>/.
set -euo pipefail
SEED=${1:-0}
for STAGE in deeprx-16qam deeprx-16qam-2 deeprx-64qam statefulnrx deeprx; do
    python -m statefulnrx.train "$STAGE" --seed "$SEED" --dir "runs/seed$SEED"
done
