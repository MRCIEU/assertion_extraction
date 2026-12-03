#!/bin/bash
# One matched-programme task. The historical formal_20261115 launcher does not call this script.
#SBATCH --job-name=p1-matched
#SBATCH --partition=workq
#SBATCH --account=approved-project
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --export=ALL
#SBATCH --signal=B:USR1@600

set -euo pipefail
set +x

source /approved/conda/etc/profile.d/conda.sh
conda activate hf-hpc
trap 'pkill -USR1 -P $$ || true; for pid in $(pgrep -P $$ || true); do pkill -USR1 -P "$pid" || true; done' USR1
export PATH=/approved/conda/envs/hf-hpc/bin:/usr/bin:/bin
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
CODE_ROOT="${SCHEMA_STUDY_CODE_ROOT:-/approved/code}"
export PYTHONPATH="${CODE_ROOT}/src"
export SCHEMA_STUDY_STORAGE_ROOT=/approved/research-storage
export SCHEMA_STUDY_PROGRAMME=formal_matched_e0_e7
export SCHEMA_STUDY_CODE_REVISION="${SCHEMA_STUDY_CODE_REVISION:-unknown}"

cd "$CODE_ROOT"
gpus="${SLURM_GPUS_ON_NODE:-${SLURM_GPUS:-1}}"
# Training stays on hf-hpc. Generation uses the separate vLLM 0.33 runtime.
# That runtime has its own PyTorch and is not the training stack.
case "$1" in
  zero_shot|few_shot|constrained|thinking|self_consistency|evidence|qualified|candidate_scoring|gpt_oss)
    export PYTHONPATH="${CODE_ROOT}/src"
    export PYTHONNOUSERSITE=1
    # The bundled nvcc is CUDA 13.5 and its headers report CUDA 13.0, so
    # FlashInfer JIT cannot compile. Use vLLM's native sampler and do not
    # expose that compiler. The CUDA runtime libraries stay on the library path.
    unset CUDA_HOME CUDA_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH CMAKE_PREFIX_PATH PKG_CONFIG_PATH
    export VLLM_USE_FLASHINFER_SAMPLER=0
    # Triton compiles land on local disk. A shared Lustre cache returns stale file handles.
    export TRITON_CACHE_DIR="/tmp/${SLURM_JOB_ID}/triton"
    export TORCHINDUCTOR_CACHE_DIR="/tmp/${SLURM_JOB_ID}/inductor"
    mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
    export PATH="/approved/research-storage/environments/vllm/bin:/usr/bin:/bin"
    export LD_LIBRARY_PATH="/approved/research-storage/environments/vllm/lib/python3.12/site-packages/nvidia/cu13/lib"
    setsid /approved/research-storage/environments/vllm/bin/python -m schema_study.production_dispatch run "$1" "$2" &
    child=$!
    trap 'kill -USR1 -"$child" 2>/dev/null || kill -USR1 "$child" 2>/dev/null || true' USR1
    set +e
    wait "$child"
    status=$?
    if [[ "$status" -gt 128 ]]; then
      wait "$child"
      status=$?
    fi
    exit "$status"
    ;;
esac
if [[ "$gpus" -gt 1 ]]; then
  setsid /approved/conda/envs/hf-hpc/bin/torchrun --nproc_per_node="$gpus" -m schema_study.production_dispatch run "$1" "$2" &
else
  setsid /approved/conda/envs/hf-hpc/bin/python -m schema_study.production_dispatch run "$1" "$2" &
fi
child=$!
trap 'kill -USR1 -"$child" 2>/dev/null || kill -USR1 "$child" 2>/dev/null || true' USR1
set +e
wait "$child"
status=$?
if [[ "$status" -gt 128 ]]; then
  wait "$child"
  status=$?
fi
exit "$status"
