#!/bin/bash
# Make synthetic meshes in data/datasets/cfd.
#
# Usage: generate.sh                  1K ... 2M elements
#        generate.sh 5000 250000      the element counts you name
GEN=$(cd "$(dirname "$0")" && pwd)
cd "$GEN/../../datasets/cfd" || exit 1

[ $# -gt 0 ] || set -- 1000 5000 10000 25000 50000 75000 150000 200000 250000 500000 750000 1000000 2000000
for elements in "$@"; do
    python3 "$GEN/cfd_gen.py" -s "$elements"
done
