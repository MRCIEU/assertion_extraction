#!/bin/bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/repository/src:$PWD/repository/tests"
exec "$PWD/../../miniforge3/envs/hf-hpc/bin/python" -Bu "$PWD/repository/scripts/semantic_evaluation/$1" "$PWD"
