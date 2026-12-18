#!/bin/bash
# Make matrices <n>.dat with their factors l-<n>.dat and u-<n>.dat in data/datasets/lud.
#
# Usage: generate.sh             512 1024 2048
#        generate.sh 4096        the sizes you name
GEN=$(cd "$(dirname "$0")" && pwd)
make -s -C "$GEN" || exit 1
cd "$GEN/../../datasets/lud" || exit 1

[ $# -gt 0 ] || set -- 512 1024 2048
for n in "$@"; do
    "$GEN/lud_gen" "$n"
done
