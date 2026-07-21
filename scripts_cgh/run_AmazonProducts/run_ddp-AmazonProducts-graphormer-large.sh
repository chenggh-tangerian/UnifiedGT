#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash ./scripts_cgh/run_AmazonProducts/run_ddp-AmazonProducts-graphormer-large.sh config_cgh/AmazonProducts/AmazonProducts-large-graphormer.yaml 2

CFG_FILE=${1:-config_cgh/AmazonProducts/AmazonProducts-large-graphormer.yaml}
NPROC=${2:-2}
PYTHON_BIN=${PYTHON_BIN:-/home/hdd/chenggh/conda/envs/H2GB/bin/python}
DATA_DIR=${DATA_DIR:-/home/chenggh/work/2026-7/gt}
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
