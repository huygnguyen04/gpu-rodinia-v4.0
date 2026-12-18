#!/bin/bash
# Collect hardware counters for any CUDA program with Nsight Compute.
#
# Usage: ncu.sh <output_dir> <program> [args...]
#
# Writes
#   ncu.ncu-rep        full report, open with ncu-ui
#   ncu_metrics.csv    the metrics listed in ncu_metrics.txt, one row per kernel launch
#
# Options (environment variables):
#   NCU_ARGS="--launch-count 50"   extra ncu options; limiting the number of
#                                  launches keeps long programs manageable

if [ $# -lt 2 ]; then
    sed -n '2,/^$/s/^# \{0,1\}//p' "$0"
    exit 1
fi
command -v ncu >/dev/null || { echo "ncu not found. Add Nsight Compute to PATH." >&2; exit 1; }

OUT=$1; shift
mkdir -p "$OUT"
METRICS=$(grep -v '^#' "$(dirname "$0")/ncu_metrics.txt" | tr -d '\r' | grep . | paste -sd, -)

echo "[ncu] $*"
ncu --set full --target-processes all $NCU_ARGS -f -o "$OUT/ncu" "$@" \
    > "$OUT/ncu.log" || { tail "$OUT/ncu.log" >&2; exit 1; }
ncu --import "$OUT/ncu.ncu-rep" --page raw --csv --metrics "$METRICS" \
    --log-file "$OUT/ncu_metrics.csv" || exit 1
echo "[ncu] done: $OUT"
