#!/bin/bash
# Make random graphs (the original Rodinia inputs) in data/datasets/bfs.
#
# Usage: generate.sh            graph1k.txt ... graph1M.txt
#        generate.sh 2M 16M     the sizes you name (k = 1024, M = 1024 x 1024 nodes)
GEN=$(cd "$(dirname "$0")" && pwd)
make -s -C "$GEN" || exit 1
mkdir -p "$GEN/../../../datasets/bfs" && cd "$GEN/../../../datasets/bfs" || exit 1

[ $# -gt 0 ] || set -- 1k 2k 4k 8k 16k 32k 64k 128k 256k 512k 1M
for size in "$@"; do
    case $size in
        *k) nodes=$((${size%k} * 1024)) ;;
        *M) nodes=$((${size%M} * 1048576)) ;;
        *)  nodes=$size ;;
    esac
    "$GEN/graphgen" "$nodes" "$size"
done
