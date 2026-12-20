#!/bin/bash -l
# Redesigned study (protocol_v2): one job, internal loop over configurations and
# stages. Runs train and validation stages only; the test stage is a separate,
# explicitly authorised submission (STAGES="test" with UNLOCK=1).
#SBATCH --job-name=sweep-1
#SBATCH --partition=gpu
#SBATCH --account=hz79
#SBATCH --qos=standard
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --mem=64G
#SBATCH --output=logs/wulver/%x.%j.out
#SBATCH --error=logs/wulver/%x.%j.err

set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
REPO="${REPO:-$HOME/itst-sae}"
PY="${PY:-$HOME/itst-sae-gpu-env/bin/python}"
cd "$REPO"

CONFIGS=(${CONFIGS:-configs/study2.yaml})
STAGES=(${STAGES:-prepare forecast})
UNLOCK="${UNLOCK:-0}"

for CONFIG in "${CONFIGS[@]}"; do
  for STAGE in "${STAGES[@]}"; do
    echo "=== $(date -u +%FT%TZ) $CONFIG $STAGE"
    if [[ "$STAGE" == "test" ]]; then
      if [[ "$UNLOCK" != "1" ]]; then echo "test stage requires UNLOCK=1"; exit 2; fi
      "$PY" -m src.study2.pipeline --config "$CONFIG" --stage test --unlock-test
    else
      "$PY" -m src.study2.pipeline --config "$CONFIG" --stage "$STAGE"
    fi
  done
done
