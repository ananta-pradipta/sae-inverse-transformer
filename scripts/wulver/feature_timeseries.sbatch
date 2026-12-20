#!/bin/bash -l
# Descriptive export of one SAE feature and its concept over the validation and test dates.
# Reads cached test activations: submit only with the researcher's explicit authorisation.
#SBATCH --job-name=model-eval-3
#SBATCH --partition=general
#SBATCH --account=hz79
#SBATCH --qos=standard
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/wulver/%x.%j.out
#SBATCH --error=logs/wulver/%x.%j.err

set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
REPO="${REPO:-$HOME/itst-sae}"
VENV="${VENV:-$HOME/itst-sae-gpu-env}"
PY="$VENV/bin/python"
cd "$REPO"
"$PY" scripts/exploratory/feature_timeseries.py --config configs/study2_b4.yaml --unlock-test
