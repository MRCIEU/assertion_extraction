#!/bin/bash
#SBATCH --job-name=p1-metrics
#SBATCH --partition=workq
#SBATCH --account=approved-project
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/approved/research-storage/studies/schema_granularity_v1/runs/formal/formal_matched_e0_e7/metrics-%j.out
set -euo pipefail
source /approved/conda/etc/profile.d/conda.sh
conda activate hf-hpc
cd /approved/code
export PYTHONPATH="/approved/code/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
exec /approved/research-storage/environments/analysis/bin/python -m schema_study.incremental_metrics
