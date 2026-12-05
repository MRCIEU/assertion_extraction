#!/bin/bash
#SBATCH --job-name=joint-extraction
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --export=NIL
#SBATCH --signal=B:USR1@900
# DISABLED PREPARATION TEMPLATE. External account/partition/QOS/typed GRES,
# CPU/memory/time must be bound to an explicitly approved BP1 profile.
# Merely invoking this script does not create a reservation or approval.
set -euo pipefail
set +x
umask 077
manifest="${1:?absolute formal execution manifest required}"
[[ "$manifest" = /* && -f "$manifest" ]]
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]
[[ -f "$PWD/src/schema_study/formal_governance_v2.py" ]]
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
# Runtime checks disabled state before importing any neural implementation.
python -m schema_study.execution.experiment_governance "$manifest" &
child=$!
trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
status=0
while true; do
    wait "$child" && status=0 || status=$?
    kill -0 "$child" 2>/dev/null || break
done
exit "$status"
