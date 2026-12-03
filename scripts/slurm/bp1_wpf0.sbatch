#!/bin/bash

# Compatibility submission path; original pinned checkouts remain unchanged.
set -euo pipefail
exec bash "$PWD/scripts/slurm/model_validation.sbatch" "$@"
