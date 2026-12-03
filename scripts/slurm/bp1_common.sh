#!/bin/bash
# Shared body; no submission, activation scripts, downloads, retries or cleanup.
set -euo pipefail
set +x
umask 077
mode="$1"
manifest="$2"
python="$3"
[[ "$manifest" = /* && "$python" = /* && -f "$manifest" && -x "$python" ]]
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]
# sbatch copies the top-level script. --chdir must point to the pinned checkout.
repository="$PWD"
[[ -f "$repository/src/schema_study/bp1_runtime.py" ]]
export PYTHONPATH="$repository/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
# The chosen interpreter must be self-contained, as accepted by Stage 4B.
# TMPDIR remains an external, job-specific directory; preserve it after failure.
tmp_root="${SLURM_TMPDIR:-/tmp}"
export TMPDIR
TMPDIR=$(mktemp -d "$tmp_root/p1-bp1-${SLURM_JOB_ID}.XXXXXXXX")
runtime_module=schema_study.bp1_runtime
[[ "$mode" != cuda_diagnostic ]] || runtime_module=schema_study.cuda_diagnostic
"$python" -m "$runtime_module" "$mode" "$manifest" &
child=$!
trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
# A signal interrupts bash wait; wait again for this SAME child, never restart it.
status=0
while true; do
    wait "$child" && status=0 || status=$?
    kill -0 "$child" 2>/dev/null || break
done
exit "$status"
