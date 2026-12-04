#!/bin/bash
# Bounded model validation only; no recursive submissions or automatic restarts.
set -euo pipefail
set +x
umask 077
manifest="${1:?absolute model validation manifest required}"
[[ "$manifest" = /* && -f "$manifest" ]]
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]
if [[ -n "${2:-}" ]]; then
    [[ "$2" = /* && -f "$2" && ! -L "$2" ]]
    set -a
    source "$2"
    set +a
fi
source "${SCHEMA_STUDY_CONDA_ROOT:?private Conda root required}/etc/profile.d/conda.sh"
conda activate "${SCHEMA_STUDY_CONDA_ROOT:?private Conda root required}/envs/hf-hpc"
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
python -m schema_study.execution.bp1_runtime inference "$manifest" &
child=$!
trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
status=0
while true; do
    wait "$child" && status=0 || status=$?
    kill -0 "$child" 2>/dev/null || break
done
exit "$status"
