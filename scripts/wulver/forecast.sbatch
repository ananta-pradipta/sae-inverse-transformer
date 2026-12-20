#!/bin/bash -l
# Phase P1: baselines, forecasters (both models, all seeds), readiness record.
# Train and validation only; the held-out test split is not touched.
#SBATCH --job-name=model-eval
#SBATCH --partition=gpu
#SBATCH --account=hz79
#SBATCH --qos=standard
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --mem=16G
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err

set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
REPO="${REPO:-$HOME/itst-sae}"
VENV="${VENV:-$HOME/itst-sae-gpu-env}"
CONFIG="${CONFIG:-configs/main.yaml}"
cd "$REPO"
PY="$VENV/bin/python"  # conda prefix environment; no activate script

"$PY" -m pytest -q
"$PY" -m src.pipeline --config "$CONFIG" --stage prepare
"$PY" -m src.pipeline --config "$CONFIG" --stage forecast
"$PY" -m src.pipeline --config "$CONFIG" --stage report
