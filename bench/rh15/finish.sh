#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
out="${1:-results}"
for script in metrics audit_sweep; do
    ../../env/bin/python "$script.py" "$out" | tee "$out/$script.log"
done
sha256sum *.py *.sh "$out"/*.csv "$out"/*.npz > "$out/run.sha256"
