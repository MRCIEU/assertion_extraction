#!/bin/bash
# Rebuild BioLinkBERT windows and verify hierarchical inputs. No GPU is requested.
#SBATCH --job-name=p1-context-repair
#SBATCH --partition=workq
#SBATCH --account=approved-project
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/approved/research-storage/job_logs/context_repair_%j.out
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
export SCHEMA_STUDY_PROGRAMME=formal_matched_e0_e7
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd /approved/code
exec /approved/conda/envs/hf-hpc/bin/python -m schema_study.biolinkbert_contexts
