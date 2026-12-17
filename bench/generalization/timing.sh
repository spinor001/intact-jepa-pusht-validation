#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
(cd ../.. && sha256sum -c checksums.txt)
sha256sum --quiet -c frozen.sha256
../../env/bin/python -u timing.py
