#!/bin/bash
#SBATCH --job-name=p1-cuda-diagnostic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --export=NIL
set -euo pipefail
exec /bin/bash "$PWD/scripts/slurm/bp1_common.sh" cuda_diagnostic "${1:?manifest}" "${2:?absolute Python interpreter}"
