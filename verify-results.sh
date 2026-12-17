#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONOPTIMIZE
python_bin=$(command -v "${PYTHON:-python3}")
if [[ "$python_bin" != /* ]]; then python_bin="$PWD/$python_bin"; fi
for d in fifth adaptive four branch_value horizon path_cost generalization gate; do
    (cd "bench/$d" && sha256sum --quiet -c manifest.sha256)
    echo "$d verified"
done
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
tar --exclude=inputs --exclude=__pycache__ -cf - bench/horizon/results/cases.csv bench/generalization bench/gate | tar -C "$scratch" -xf -
for d in generalization gate; do
    (cd "$scratch/bench/$d"
     sha256sum --quiet -c frozen.sha256
     "$python_bin" audit.py --timed
     sha256sum --quiet -c manifest.sha256)
done
