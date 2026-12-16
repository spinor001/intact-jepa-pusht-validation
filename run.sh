#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH
exec env/bin/python predict.py "$@"
