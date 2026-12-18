#!/bin/bash
# Make square checkerboard images (192.bmp ...) in data/datasets/dwt2d.
#
# Usage: generate.sh             192 256 512 1024
#        generate.sh 2048        the sizes you name
GEN=$(cd "$(dirname "$0")" && pwd)
cd "$GEN/../../datasets/dwt2d" || exit 1

[ $# -gt 0 ] || set -- 192 256 512 1024
for size in "$@"; do
    python3 "$GEN/bmp_generator.py" "$size" "$size" "$size.bmp"
done
