#!/bin/bash
set -eu
cd "$(dirname "$0")/rh15"
exec ./run.sh "$@"
