#!/bin/bash
#SBATCH --job-name=joint-extraction
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --export=NIL
#SBATCH --signal=B:USR1@60
# Compatibility submission path; original pinned checkouts remain unchanged.
set -euo pipefail
exec bash "$PWD/scripts/slurm/experiment_runtime.sbatch" "$@"
