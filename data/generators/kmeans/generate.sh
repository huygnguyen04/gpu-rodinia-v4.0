#!/bin/bash
# Make random point sets, <points>_<features>.txt, in data/datasets/kmeans.
#
# Usage: generate.sh 32              100K, 500K, 1M and 5M points with 32 features
#        generate.sh 32 128 1024     the same for each feature count you name
#        POINTS="10000 20000" generate.sh 64      other point counts
#
# 5M points with 1024 features need about 20 GB of GPU memory.
GEN=$(cd "$(dirname "$0")" && pwd)
if [ $# -eq 0 ]; then
    sed -n '2,/^GEN/s/^# \{0,1\}//p' "$GEN/generate.sh"
    exit 1
fi
make -s -C "$GEN" || exit 1
cd "$GEN/../../datasets/kmeans" || exit 1

for features in "$@"; do
    for points in ${POINTS:-100000 500000 1000000 5000000}; do
        echo "${points}_$features.txt"
        "$GEN/datagen" "$points" "$features"
    done
done
