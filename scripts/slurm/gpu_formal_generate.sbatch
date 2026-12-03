#!/bin/bash
# Formal Qwen generation for one frozen shard. NIL export, no login shell, no srun.
#SBATCH --job-name=p1-gen
#SBATCH --partition=workq
#SBATCH --account=approved-project
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --export=NIL

set -euo pipefail
set +x

INSPECT=/approved/research-storage/environments/training/bin/python
"$INSPECT" /approved/code/scripts/slurm/inspect_env.py gpu
status=$?
if [[ "$status" -ne 0 ]]; then
  echo "credential_check=stop" >&2
  exit "$status"
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && -z "${SLURM_GPUS_ON_NODE:-}" ]]; then
  echo "This generation job did not receive a GPU." >&2
  exit 2
fi

export PATH=/usr/bin:/bin
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH=/approved/code/src
export SCHEMA_STUDY_STORAGE_ROOT=/approved/research-storage
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export MPLCONFIGDIR=/approved/research-storage/cache/matplotlib

PYTHON=/approved/research-storage/environments/training/bin/python
cd /approved/code
"$PYTHON" -m schema_study.formal_generate "$1" "$2"
