#!/bin/bash
#SBATCH --job-name=entity-hierarchy-audit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:50:00
# Supply account, approved CPU partition and external log paths at submission.
# Pass the absolute code root, Python executable, and the audit CLI arguments.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?CPU batch allocation required}"
code_root="$1"
analysis_python="$2"
shift 2
export PYTHONPATH="$code_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARROW_NUM_THREADS=1
exec "$analysis_python" -B "$code_root/scripts/audit_entity_hierarchies.py" "$@"
