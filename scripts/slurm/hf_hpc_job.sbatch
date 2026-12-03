#!/bin/bash
# Activate hf-hpc and dispatch one prepared task.
# CPU preparation runs without an approval file.
# GPU training and generation exit 3 until the approval file matches the manifest.
#SBATCH --job-name=p1-hf
#SBATCH --partition=workq
#SBATCH --account=approved-project
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --export=ALL

set -euo pipefail
set +x

source /approved/conda/etc/profile.d/conda.sh
conda activate hf-hpc

export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH=/approved/code/src
export SCHEMA_STUDY_STORAGE_ROOT=/approved/research-storage
export TOKENIZERS_PARALLELISM=false

cd /approved/code
python -m schema_study.production_dispatch "$@"
