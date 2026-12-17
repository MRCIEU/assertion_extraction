#!/bin/bash
set -euo pipefail
umask 077
export PATH=/usr/bin:/bin
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/repository/src:$PWD/repository/tests/granularity_analysis" MPLCONFIGDIR="$PWD/logs/mpl"
py="$(dirname "$(dirname "$PWD")")/miniforge3/envs/hf-hpc/bin/python"
case "$1" in
 audit|reconcile)
    if [[ "$1" == audit ]]; then "$py" -Bu -m schema_study.granularity_analysis.structure; fi
    "$py" -B -m unittest discover -s repository/tests/granularity_analysis
    "$py" -Bu -m schema_study.granularity_analysis.metrics
    exec "$py" -Bu -m schema_study.granularity_analysis.groups ;;
 tests) exec "$py" -B -m unittest discover -s repository/tests/granularity_analysis ;;
 metrics|structure|groups|publish) exec "$py" -Bu -m "schema_study.granularity_analysis.$1" ;;
 *) exit 2 ;;
esac
