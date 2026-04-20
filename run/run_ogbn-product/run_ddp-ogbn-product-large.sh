#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash ./run/run_ddp-graphormer-large.sh configs/ogbn-products1/ogbn-products-graphormer-large.yaml 4
#
# Optional env:
#   PYTHON_BIN=/data/miniconda/envs/H2GB/bin/python
#   DATA_DIR=./data

CFG_FILE=${1:-configs/ogbn-products1/ogbn-products-graphormer-large.yaml}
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

echo "Launching DDP with $NPROC GPUs"
echo "Config: $CFG_FILE"
echo "Dataset dir: $DATA_DIR"

"$PYTHON_BIN" -m torch.distributed.run \
  --standalone \
  --nproc_per_node "$NPROC" \
  -m H2GB.main \
  --cfg "$CFG_FILE" \
  dataset.dir "$DATA_DIR" \
  train.batch_size 8000 \
  $EXTRA_ARGS
