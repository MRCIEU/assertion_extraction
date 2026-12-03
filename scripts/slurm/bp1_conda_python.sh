#!/bin/bash
# Explicit existing Conda activation; never change device visibility or install.
set -eo pipefail
conda_sh="$1"; prefix="$2"; shift 2
[[ "$conda_sh" = /* && "$prefix" = /* && -f "$conda_sh" && -x "$prefix/bin/python" ]]
# This hf-hpc activation hook otherwise creates optional GDB symlinks in the env.
# Skip that documented build-time hook during read-only runtime activation.
export CONDA_BUILD=stage4s_read_only_activation
source "$conda_sh"
conda activate "$prefix"
unset CONDA_BUILD
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
[[ "$CONDA_PREFIX" == "$prefix" ]]
exec "$prefix/bin/python" "$@"
