#!/bin/bash
set -euo pipefail
set +x
umask 077
manifest="${1:?absolute WP-F0C manifest required}"
[[ "$manifest" = /* && -f "$manifest" && "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]
source /user/work/nd23942/miniforge3/etc/profile.d/conda.sh
conda activate /user/work/nd23942/miniforge3/envs/hf-hpc
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python -m schema_study.wpf0c_runtime "$manifest" &
child=$!
trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
status=0
while true; do
    wait "$child" && status=0 || status=$?
    kill -0 "$child" 2>/dev/null || break
done
exit "$status"
