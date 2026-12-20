#!/bin/bash -l
# Phase P4: the single locked evaluation on the held-out test split, then the report tables.
# DO NOT SUBMIT without the researcher's explicit authorisation in the current conversation.
# Prerequisite: the manifest gate is approved (preregistration/approvals.json) and the tree is clean.
# The test stage itself refuses to run if the manifest gate is closed.
#SBATCH --job-name=model-eval-2
#SBATCH --partition=gpu
#SBATCH --account=hz79
#SBATCH --qos=standard
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --mem=32G
#SBATCH --output=logs/wulver/%x.%j.out
#SBATCH --error=logs/wulver/%x.%j.err

set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
REPO="${REPO:-$HOME/itst-sae}"
VENV="${VENV:-$HOME/itst-sae-gpu-env}"
CONFIG="${CONFIG:-configs/main.yaml}"
PY="$VENV/bin/python"  # conda prefix environment; no activate script
cd "$REPO"

git status --short
git log --oneline | head -1
"$PY" -m pytest -q
"$PY" -m src.pipeline --config "$CONFIG" --stage test --unlock-test
"$PY" -m src.pipeline --config "$CONFIG" --stage report
