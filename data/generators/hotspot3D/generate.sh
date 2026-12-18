#!/bin/bash
# Make temp_<n>x<layers> and power_<n>x<layers> in data/datasets/hotspot3D from the
# 64x64 HotSpot input.
#
# Usage: generate.sh                  128x4 and 128x8
#        generate.sh 256x8 1024x8     the sizes you name (n must be a multiple of 64)
GEN=$(cd "$(dirname "$0")" && pwd)
make -s -C "$GEN" || exit 1
cd "$GEN/../../datasets/hotspot3D" || exit 1

[ $# -gt 0 ] || set -- 128x4 128x8
for size in "$@"; do
    n=${size%x*}; layers=${size#*x}
    if ((n % 64 != 0)); then
        echo "Skipping $size: $n is not a multiple of 64"
        continue
    fi
    if [ ! -f "temp_64x$layers" ]; then
        "$GEN/hotspot3D_generator" 2d-to-3d 64 "$layers" ../hotspot/temp_64 ../hotspot/power_64 \
            "temp_64x$layers" "power_64x$layers" --quiet || exit 1
    fi
    [ "$n" = 64 ] && continue
    "$GEN/hotspot3D_generator" expand-grid 64 "$layers" $((n / 64)) \
        "temp_64x$layers" "power_64x$layers" "temp_$size" "power_$size" --quiet
done
