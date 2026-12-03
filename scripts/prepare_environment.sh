#!/usr/bin/env bash
# Create the project analysis environment on the storage filesystem.
# Does not modify hf-hpc, conda configuration, or shell startup files.
set -euo pipefail
PREFIX=/approved/research-storage/environments/analysis
CACHE=/approved/research-storage/cache/pip
if [[ -x "$PREFIX/bin/python" ]]; then
  echo "analysis environment already present: $PREFIX"
  exit 0
fi
mkdir -p "$CACHE" "$(dirname "$PREFIX")"
/approved/conda/bin/python -m venv "$PREFIX"
"$PREFIX/bin/python" -m pip install --cache-dir "$CACHE" \
  "numpy==2.2.6" "pandas==2.3.3" "pyarrow==22.0.0" "pyyaml==6.0.3" \
  "pytest==9.0.2" "matplotlib==3.10.8" "transformers==4.57.5" "tokenizers==0.22.2"
echo "created $PREFIX"
