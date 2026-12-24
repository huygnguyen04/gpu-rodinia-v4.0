#!/bin/bash
# Make undirected RMAT graphs (Graph500 parameters) in data/datasets/bfs.
#
# Usage: generate.sh sparse             graph1k_sparse.txt ... graph32M_sparse.txt (edge factor 8)
#        generate.sh dense              graph1k_dense.txt  ... graph8M_dense.txt   (edge factor 64)
#        generate.sh sparse 1M 8M       only the sizes you name (k = 1024, M = 1024 x 1024 nodes)
#
# The edge factor is the number of undirected edges per node. Every edge is stored in both
# directions, so a file holds twice as many. PaRMAT picks new random edges on every run:
# keep the file if you want to repeat a measurement.
#
# PaRMAT_gen is a 64-bit Linux program. Build it from https://github.com/farkhor/PaRMAT
# for other systems. The largest graphs need tens of GB of RAM and disk.
GEN=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$GEN/../../../datasets/bfs" && cd "$GEN/../../../datasets/bfs" || exit 1

kind=$1; shift
sizes="1k 2k 4k 8k 16k 32k 64k 128k 256k 512k 1M 2M 4M 8M"
case $kind in
    sparse) edge_factor=8;  sizes="$sizes 16M 32M" ;;
    dense)  edge_factor=64 ;;
    *)      sed -n '2,/^GEN/s/^# \{0,1\}//p' "$GEN/generate.sh"; exit 1 ;;
esac

python3 -c "import numpy" 2>/dev/null || { echo "Python 3 needs NumPy: pip install numpy"; exit 1; }

[ $# -gt 0 ] || set -- $sizes
for size in "$@"; do
    case $size in
        *k) nodes=$((${size%k} * 1024)) ;;
        *M) nodes=$((${size%M} * 1048576)) ;;
        *)  nodes=$size ;;
    esac
    edges=$((nodes * edge_factor))
    if [ $((edges * 2)) -gt 2147483647 ]; then
        echo "graph${size}_$kind.txt would store $((edges * 2)) edges, the BFS programs can read 2147483647"
        exit 1
    fi
    echo "graph${size}_$kind.txt: $nodes nodes, $edges undirected edges"
    "$GEN/PaRMAT_gen" -nVertices "$nodes" -nEdges "$edges" \
        -a 0.57 -b 0.19 -c 0.19 -sorted -noDuplicateEdges -noEdgeToSelf -undirected \
        -output "rmat_$size.tmp" || exit 1
    python3 "$GEN/convert_rmat_to_csr.py" "rmat_$size.tmp" "graph${size}_$kind.txt" "$nodes" || exit 1
    rm "rmat_$size.tmp"
done
