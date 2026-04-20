#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash ./run/run_ogbn-arxiv/run_ddp-ogbn-arxiv-graphormer-slim.sh configs/ogbn-arxiv/ogbn-arxiv-slim-graphormer.yaml 4
# which python : /home/brilliant-tangerine/miniconda3/envs/H2GB/bin/python

CFG_FILE=${1:-configs/ogbn-arxiv/ogbn-arxiv-slim-graphormer.yaml}
NPROC=${2:-2}
PYTHON_BIN=/home/brilliant-tangerine/miniconda3/envs/H2GB/bin/python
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
  $EXTRA_ARGS