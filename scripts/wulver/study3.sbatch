#!/bin/bash -l
# Study 3: one job, internal loop over configurations and stages. Development
# only; Study 3 datasets contain no test split. STAGES run for every
# configuration in turn; LATE_STAGES (the slow bootstrap) run afterwards.
#SBATCH --job-name=sweep-13
#SBATCH --partition=gpu
#SBATCH --account=hz79
#SBATCH --qos=standard
#SBATCH --time=10:00:00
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
export CODE_COMMIT="${CODE_COMMIT:-$(cat CODE_COMMIT 2>/dev/null || echo unknown)}"

CONFIGS=(${CONFIGS:-configs/study3/r4_main.yaml configs/study3/r4_synth_pos.yaml configs/study3/r4_fold1.yaml configs/study3/r4_fold2.yaml configs/study3/r4_synth_neg.yaml})
STAGES=(${STAGES:-audit extract sae probes interventions sensitivity})
LATE_STAGES=(${LATE_STAGES:-inference})

"$PY" -m pytest -q tests/test_study3_targets.py tests/test_study3_contrast.py tests/test_study3_pipeline.py
for GROUP in STAGES LATE_STAGES; do
  declare -n LIST=$GROUP
  for CONFIG in "${CONFIGS[@]}"; do
    for STAGE in "${LIST[@]}"; do
      echo "=== $(date -u +%FT%TZ) $CONFIG $STAGE"
      "$PY" -m src.study3.pipeline --config "$CONFIG" --stage "$STAGE"
    done
  done
done
