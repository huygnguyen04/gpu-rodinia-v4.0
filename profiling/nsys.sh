#!/bin/bash
# Time any CUDA program with Nsight Systems.
#
# Usage: nsys.sh <output_dir> <program> [args...]
#
# Runs the program once to warm up, then RUNS more times under nsys. Writes
#   run1.nsys-rep                timeline, open with nsys-ui
#   run1_cuda_api_gpu_sum.csv    time per kernel and per memory copy
#   ... one pair per run
#
# Options (environment variables):
#   RUNS=5         number of profiled runs
#   TRACE=cuda     what to trace, e.g. TRACE=cuda,nvtx

if [ $# -lt 2 ]; then
    sed -n '2,/^$/s/^# \{0,1\}//p' "$0"
    exit 1
fi
command -v nsys >/dev/null || { echo "nsys not found. Add Nsight Systems to PATH." >&2; exit 1; }

OUT=$1; shift
RUNS=${RUNS:-5}
mkdir -p "$OUT"
rm -f "$OUT"/run[0-9]*          # results of an earlier profile of the same setup

echo "[nsys] warm-up: $*"
"$@" > "$OUT/program_output.txt" || { echo "The program failed, see $OUT/program_output.txt" >&2; exit 1; }

for ((i = 1; i <= RUNS; i++)); do
    echo "[nsys] run $i of $RUNS"
    nsys profile --trace="${TRACE:-cuda}" --sample=none --force-overwrite=true \
         -o "$OUT/run$i" "$@" > "$OUT/nsys.log" || { tail "$OUT/nsys.log" >&2; exit 1; }
    nsys stats --report=cuda_api_gpu_sum --format=csv --force-export=true \
         -o "$OUT/run$i" "$OUT/run$i.nsys-rep" > "$OUT/nsys.log" || { tail "$OUT/nsys.log" >&2; exit 1; }
done
echo "[nsys] done: $OUT"
