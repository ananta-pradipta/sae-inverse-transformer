#!/bin/bash -l
# Study 3 pilot: variance decomposition of the local attention contrast on the
# frozen Study 2 forecasters. Training and validation origins only.
#SBATCH --job-name=model-eval
#SBATCH --partition=gpu
#SBATCH --account=hz79
#SBATCH --qos=standard
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --mem=32G
#SBATCH --output=logs/wulver/%x.%j.out
#SBATCH --error=logs/wulver/%x.%j.err

set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
REPO="${REPO:-$HOME/itst-sae}"
PY="${PY:-$HOME/itst-sae-gpu-env/bin/python}"
cd "$REPO"
CONFIGS="${CONFIGS:-configs/study2_b1.yaml configs/study2_b1_fold1.yaml configs/study2_b1_fold2.yaml}"
"$PY" -m scripts.study3_contrast_variance --configs $CONFIGS --out outputs/study3_pilot/contrast_variance.csv
