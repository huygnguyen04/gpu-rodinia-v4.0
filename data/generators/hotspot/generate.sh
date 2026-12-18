#!/bin/bash
# Make temp_<n> and power_<n> in data/datasets/hotspot by enlarging the 64x64 input.
#
# Usage: generate.sh                         256 and 1024
#        generate.sh 2048 4096 8192 16384    the grid sizes you name (multiples of 64)
GEN=$(cd "$(dirname "$0")" && pwd)
make -s -C "$GEN" || exit 1
cd "$GEN/../../datasets/hotspot" || exit 1

[ $# -gt 0 ] || set -- 256 1024
for n in "$@"; do
    if ((n % 64 != 0)); then
        echo "Skipping $n: not a multiple of 64"
        continue
    fi
    "$GEN/hotspot_generator" 64 $((n / 64)) temp_64 power_64 "temp_$n" "power_$n" --quiet
done
