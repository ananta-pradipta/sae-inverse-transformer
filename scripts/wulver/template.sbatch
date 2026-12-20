#!/bin/bash -l
# Template for Wulver jobs. Copy, rename the file, keep --job-name generic
# (model-eval, ablation-1, sweep-1). One sbatch per sweep with an internal
# loop; no --array unless explicitly requested.
#SBATCH --job-name=model-eval
#SBATCH --partition=gpu
#SBATCH --account=hz79
#SBATCH --qos=standard
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --mem=32G
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err

set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
REPO="${REPO:-$HOME/itst-sae}"
VENV="${VENV:-$HOME/itst-sae-gpu-env}"
cd "$REPO"
source "$VENV/bin/activate"

SEEDS=(42 43 44)
CONFIG="configs/exp_name.yaml"

for SEED in "${SEEDS[@]}"; do
  python train.py --config "$CONFIG" --seed "$SEED"
done
