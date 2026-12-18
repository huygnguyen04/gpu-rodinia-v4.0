#!/bin/bash
# Make RMAT graphs (Graph500 parameters) in data/datasets/bfs.
#
# Usage: generate.sh sparse             graph1k_sparse.txt ... graph32M_sparse.txt (8 edges per node)
#        generate.sh dense              graph1k_dense.txt  ... graph32M_dense.txt  (64 edges per node)
#        generate.sh sparse 1M 8M       only the sizes you name (k = 1024, M = 1024 x 1024 nodes)
#
# PaRMAT_gen is a 64-bit Linux program. Build it from https://github.com/farkhor/PaRMAT
# for other systems. The largest graphs need tens of GB of RAM and disk.
GEN=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$GEN/../../../datasets/bfs" && cd "$GEN/../../../datasets/bfs" || exit 1

kind=$1; shift
case $kind in
    sparse) edge_factor=8 ;;
    dense)  edge_factor=64 ;;
    *)      sed -n '2,/^GEN/s/^# \{0,1\}//p' "$GEN/generate.sh"; exit 1 ;;
esac

python3 -c "import numpy" 2>/dev/null || { echo "Python 3 needs NumPy: pip install numpy"; exit 1; }

[ $# -gt 0 ] || set -- 1k 2k 4k 8k 16k 32k 64k 128k 256k 512k 1M 2M 4M 8M 16M 32M
for size in "$@"; do
    case $size in
        *k) nodes=$((${size%k} * 1024)) ;;
        *M) nodes=$((${size%M} * 1048576)) ;;
        *)  nodes=$size ;;
    esac
    echo "graph${size}_$kind.txt: $nodes nodes, $((nodes * edge_factor)) edges"
    "$GEN/PaRMAT_gen" -nVertices "$nodes" -nEdges $((nodes * edge_factor)) \
        -a 0.57 -b 0.19 -c 0.19 -sorted -noDuplicateEdges -noEdgeToSelf -undirected \
        -output "rmat_$size.tmp" || exit 1
    python3 "$GEN/convert_rmat_to_csr.py" "rmat_$size.tmp" "graph${size}_$kind.txt" 0 || exit 1
    rm "rmat_$size.tmp"
done
