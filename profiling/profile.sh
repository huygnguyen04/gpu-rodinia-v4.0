#!/bin/bash
# Profile a Rodinia benchmark with Nsight Systems and Nsight Compute.
#
# Usage: profile.sh <benchmark> <3.1|4.0|both> [dataset]
#
#   benchmark   dataset                                   settings
#   bfs         graph file                                SOURCES=64 searches (ncu: 1)
#   kmeans      data file (text)                          K=5  number of clusters
#   huffman     any file
#   nn          name of a list in data/datasets/nn        K=10 neighbours
#               (4.0 also takes base.fvecs)               QUERY=query.fvecs
#   hotspot     grid size, e.g. 1024                      PYRAMID=2  STEPS=100
#
# Options (environment variables):
#   TOOLS="nsys ncu"   which profilers to run
#   RUNS=5             nsys runs
#   DATASETS=...       dataset folder (default: data/datasets)
#   GPU=...            GPU name used in the output path (default: from nvidia-smi)
#
# Output: results/<benchmark>/raw/<dataset>/<gpu>/<version>/
#
# Example: K=64 ./profiling/profile.sh kmeans both data/datasets/kmeans/kdd_cup

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
DATASETS=${DATASETS:-$ROOT/data/datasets}

usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 1; }
fail()  { echo "Error: $*" >&2; exit 1; }

[ $# -ge 2 ] || usage
BENCH=$1
VERSION=$2
[ "$VERSION" = both ] && VERSION="3.1 4.0"

# Set NAME (dataset name used in the output path), CMD (command to profile) and,
# if the program must start in a certain folder, RUN_DIR.  $1 = version, $2 = dataset, $3 = tool
set_command() {
    local bin=$ROOT/cuda/$BENCH/${BENCH}_$1 data=$2
    RUN_DIR=
    case $BENCH in
    bfs)
        data=${data:-$DATASETS/bfs/graph1M_sparse.txt}
        NAME=$(basename "$data" .txt)
        local searches=64
        [ "$3" = ncu ] && searches=1              # ncu runs every kernel many times
        CMD=("$bin/bfs" "$data" -n "${SOURCES:-$searches}") ;;
    kmeans)
        data=${data:-$DATASETS/kmeans/kdd_cup}
        NAME=$(basename "$data" .txt)_k${K:-5}
        local exe=kmeans
        [ "$1" = 3.1 ] && exe=kmeans_large        # the 3.1 build that accepts wide data
        CMD=("$bin/$exe" -i "$data" -m "${K:-5}" -n "${K:-5}" -t 0.001 -l 1 -r -o) ;;
    huffman)
        data=${data:-$DATASETS/huffman/test1024_H2.206587175259.in}
        NAME=$(basename "$data")
        CMD=("$bin/huffman" "$data") ;;
    nn)
        data=${data:-filelist}
        [[ $data = */* ]] || data=$DATASETS/nn/$data
        data=${data%.txt}; data=${data%.fvecs}
        NAME=$(basename "$data")_k${K:-10}
        if [ "$1" = 3.1 ]; then
            data=$data.txt
            RUN_DIR=$(dirname "$data")            # the list names its files relative to itself
            CMD=("$bin/nn" "$(basename "$data")" -r "${K:-10}" -lat 30 -lng 90)
        else
            CMD=("$bin/nn" --db "$data.fvecs" --query "${QUERY:-${data}_query.fvecs}" -k "${K:-10}" --quiet)
            data=$data.fvecs
        fi ;;
    hotspot)
        local grid=${data:-512} dir=$DATASETS/hotspot
        data=$dir/temp_$grid
        NAME=${grid}_p${PYRAMID:-2}_t${STEPS:-100}
        CMD=("$bin/hotspot" "$grid" "${PYRAMID:-2}" "${STEPS:-100}" "$data" "$dir/power_$grid" /dev/null) ;;
    *)
        fail "unknown benchmark '$BENCH'" ;;
    esac
    [ -f "$data" ]     || fail "dataset not found: $data (see data/README.md)"
    [ -x "${CMD[0]}" ] || fail "${CMD[0]} is not built. Run: make -C $bin"
}

# Programs run inside the output folder, so make file arguments absolute.
absolute() { if [ -f "$1" ]; then echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; else echo "$1"; fi; }
DATA=$(absolute "$3")
[ -n "$QUERY" ] && QUERY=$(absolute "$QUERY")

if [ -z "$GPU" ]; then
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr ' /' '__')
fi
[ -n "$GPU" ] || fail "nvidia-smi found no GPU"

for v in $VERSION; do
    set_command "$v" "$DATA"
    OUT=$ROOT/results/$BENCH/raw/$NAME/$GPU/$v
    mkdir -p "$OUT"
    echo "=== $BENCH $v, $NAME, $GPU ==="
    for tool in ${TOOLS:-nsys ncu}; do
        set_command "$v" "$DATA" "$tool"
        (cd "${RUN_DIR:-$OUT}" && bash "$HERE/$tool.sh" "$OUT" "${CMD[@]}") || exit 1
    done
done

echo
echo "Next: python3 profiling/analysis/nsys_summary.py $BENCH"
echo "      python3 profiling/analysis/ncu_summary.py $BENCH"
