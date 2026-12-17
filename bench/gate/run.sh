#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
(cd ../.. && sha256sum -c checksums.txt)
sha256sum --quiet -c frozen.sha256
n=${1:-3}
pids=()
for ((i=0;i<n;i++)); do
    ../../env/bin/python -u experiment.py "$i" "$n" > "worker$i.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
