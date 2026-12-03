#!/bin/bash
# One bounded controller step. The next step is submitted with sbatch --parsable
# and a job dependency, which Isambard documents for work beyond one walltime.
# It does not poll from a login node.
#SBATCH --job-name=p1-controller
#SBATCH --partition=workq
#SBATCH --account=approved-project
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --export=NIL

set -euo pipefail
set +x

source /approved/conda/etc/profile.d/conda.sh
conda activate hf-hpc
export PATH=/approved/conda/envs/hf-hpc/bin:/usr/bin:/bin
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH=/approved/code/src
export SCHEMA_STUDY_STORAGE_ROOT=/approved/research-storage
export SCHEMA_STUDY_PROGRAMME=formal_matched_e0_e7

cd /approved/code
# --control submits only when the approval file matches this checkout.
# Until then it exits 3 and this script does not requeue and does not call sbatch.
/approved/conda/envs/hf-hpc/bin/python -m schema_study.formal_launch matched --control
status=$?
exit "$status"
