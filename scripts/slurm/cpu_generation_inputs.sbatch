#!/bin/bash
# Render matched-programme generation requests. No GPU and no model weights.
#SBATCH --job-name=p1-gen-inputs
#SBATCH --partition=workq
#SBATCH --account=approved-project
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/approved/research-storage/job_logs/gen_inputs_%j.out
#SBATCH --export=NIL

set -euo pipefail
set +x

if [[ -n "${SLURM_JOB_GPUS:-}" || -n "${SLURM_GPUS:-}" || -n "${SLURM_GPUS_ON_NODE:-}" ]]; then
  echo "This script refuses a GPU allocation." >&2
  exit 2
fi

source /approved/conda/etc/profile.d/conda.sh
conda activate hf-hpc
export PATH=/approved/conda/envs/hf-hpc/bin:/usr/bin:/bin
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH=/approved/code/src
export SCHEMA_STUDY_STORAGE_ROOT=/approved/research-storage
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd /approved/code
python -m schema_study.generation_inputs "$1" "$2"
