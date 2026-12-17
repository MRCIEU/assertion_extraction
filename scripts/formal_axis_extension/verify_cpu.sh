#!/bin/bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/tests/formal_axis_extension"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export SCHEMA_STUDY_ACCOUNT="$SLURM_JOB_ACCOUNT" SCHEMA_STUDY_SITE_USER="$(id -un)"
export SCHEMA_STUDY_LEDGER_PATH="$(dirname "$(dirname "$PWD")")/preparation/stage4r_20261203/resource_control/project-ledger.PRIVATE.json"
python_bin="${1:?hf-hpc python}"
"$python_bin" -B -m schema_study.formal_axis_extension.verify "$PWD/../inputs-$SLURM_JOB_ID.PRIVATE.json"
