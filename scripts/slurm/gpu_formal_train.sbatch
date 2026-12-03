#!/bin/bash
# Formal BiomedBERT training. NIL export, no login shell, no srun.
#SBATCH --job-name=p1-train
#SBATCH --partition=workq
#SBATCH --account=approved-project
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --export=NIL

set -euo pipefail
set +x

source /approved/conda/etc/profile.d/conda.sh
conda activate hf-hpc

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && -z "${SLURM_GPUS_ON_NODE:-}" ]]; then
  echo "This training job did not receive a GPU." >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH=/approved/code/src
export SCHEMA_STUDY_STORAGE_ROOT=/approved/research-storage
export SCHEMA_STUDY_PROGRAMME=formal_matched_e0_e7
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export MPLCONFIGDIR=/approved/research-storage/cache/matplotlib

cd /approved/code
python -m schema_study.formal_train train "$1" "$2" "$3" "$4"
python -m schema_study.formal_train predict "$1" "$2" "$3" "$4"
