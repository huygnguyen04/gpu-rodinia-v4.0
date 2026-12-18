#!/bin/bash
# Time every HotSpot version over a range of grid sizes and iteration counts.
#
# Usage: hotspot_sweep.sh
#
# Options (environment variables):
#   GRIDS="1024 2048 4096"   grid sizes; create the inputs with
#                            bash data/generators/hotspot/generate.sh 1024 2048 4096
#   STEPS="100 500"          iteration counts
#   PYRAMID=2                pyramid height used by 3.1 and 4.0 v1
#   TRIALS=3                 repetitions
#
# Output: results/hotspot/sweep.csv. NVIDIA tools are not needed: 4.0 reports its own
# transfer and kernel times. 3.1 does not, so only its wall time is filled in, and that
# includes reading and writing the text files.

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=$ROOT/data/datasets/hotspot
OLD=$ROOT/cuda/hotspot/hotspot_3.1
NEW=$ROOT/cuda/hotspot/hotspot_4.0
CSV=$ROOT/results/hotspot/sweep.csv
mkdir -p "$(dirname "$CSV")"
echo "version,grid,steps,trial,wall_ms,e2e_ms,kernel_ms,h2d_ms,d2h_ms,gflops" > "$CSV"

# Read one number from the JSON line that 4.0 prints with --json.
field() { sed -n "s/.*\"$1\": *\([0-9.eE+-]*\).*/\1/p" <<< "$2"; }

# time_run <name> <grid> <steps> <trial> <program> [options...]
time_run() {
    local name=$1 grid=$2 steps=$3 trial=$4 program=$5; shift 5
    local start end json
    start=$(date +%s%N)
    json=$("$program" "$grid" "${PYRAMID:-2}" "$steps" "$DATA/temp_$grid" "$DATA/power_$grid" /dev/null "$@") ||
        { echo "  $name failed" >&2; return; }
    end=$(date +%s%N)
    json=$(tail -n 1 <<< "$json")
    echo "$name,$grid,$steps,$trial,$(((end - start) / 1000000)),$(field t_e2e_ms "$json"),$(field t_kernel_ms_total "$json"),$(field t_h2d_ms "$json"),$(field t_d2h_ms "$json"),$(field gflops "$json")" >> "$CSV"
}

for grid in ${GRIDS:-1024 2048 4096}; do
    if [ ! -f "$DATA/temp_$grid" ]; then
        echo "Skipping $grid: no input. Run: bash data/generators/hotspot/generate.sh $grid"
        continue
    fi
    for steps in ${STEPS:-100 500}; do
        echo "grid $grid, $steps steps"
        for ((trial = 1; trial <= ${TRIALS:-3}; trial++)); do
            time_run 3.1            "$grid" "$steps" "$trial" "$OLD/hotspot"
            time_run 4.0_v1         "$grid" "$steps" "$trial" "$NEW/hotspot_v1" --json
            time_run 4.0_k4         "$grid" "$steps" "$trial" "$NEW/hotspot" --json --depth=4
            time_run 4.0_k8         "$grid" "$steps" "$trial" "$NEW/hotspot" --json --depth=8
            time_run 4.0_k8_persist "$grid" "$steps" "$trial" "$NEW/hotspot" --json --depth=8 --persistent
        done
    done
done
echo "Written to $CSV"
