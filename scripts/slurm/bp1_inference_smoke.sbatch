#!/bin/bash
#SBATCH --job-name=p1-inference-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --export=NIL
#SBATCH --signal=B:USR1@60
# Account, partition, QOS, typed GRES, time, memory and CPUs are external.
set -euo pipefail
exec /bin/bash "$PWD/scripts/slurm/bp1_common.sh" inference_smoke "${1:?manifest}" "${2:?absolute Python interpreter}"
