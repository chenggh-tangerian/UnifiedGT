#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash ./run/run_AmazonProducts/run_ddp-AmazonProducts-graphormer-large-fullbatch.sh configs/AmazonProducts/AmazonProducts-large-graphormer-fullbatch.yaml 2

CFG_FILE=${1:-configs/AmazonProducts/AmazonProducts-large-graphormer-fullbatch.yaml}
NPROC=${2:-2}
PYTHON_BIN=${PYTHON_BIN:-/home/brilliant-tangerine/miniconda3/envs/H2GB/bin/python}
DATA_DIR=${DATA_DIR:-./data}
EXTRA_ARGS=${@:3}

if [[ ! -f "$CFG_FILE" ]]; then
  echo "Config not found: $CFG_FILE"
  exit 1
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python not executable: $PYTHON_BIN"
  exit 1
fi

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

echo "Launching DDP with $NPROC GPUs (full-batch override)"
echo "Config: $CFG_FILE"
echo "Dataset dir: $DATA_DIR"

"$PYTHON_BIN" -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NPROC" \
  -m H2GB.main \
  --cfg "$CFG_FILE" \
  dataset.dir "$DATA_DIR" \
  train.sampler full_batch \
  val.sampler full_batch \
  $EXTRA_ARGS
