#!/bin/bash
# Make random linear systems (matrix<n>.txt) in data/datasets/gaussian.
#
# Usage: generate.sh             n = 64 128 256 512 2048
#        generate.sh 4096        the sizes you name
GEN=$(cd "$(dirname "$0")" && pwd)
cd "$GEN/../../datasets/gaussian" || exit 1

[ $# -gt 0 ] || set -- 64 128 256 512 2048
for n in "$@"; do
    python3 "$GEN/matrixGenerator.py" "$n"
done
