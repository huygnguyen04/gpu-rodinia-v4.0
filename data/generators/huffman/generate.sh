#!/usr/bin/env bash
#
# generate.sh -- Generate the full Huffman benchmark test suite.
#
# This script invokes generate.py to produce a curated collection of test
# files spanning tiny edge-case inputs through large GPU-scale workloads.
#
# Usage:
#   bash generate.sh              # no args = full suite, all sizes up to 256 MB
#   bash generate.sh --small      # only files <= 1 MB  (quick, ~30 s)
#   bash generate.sh --medium     # only files <= 16 MB (~2 min)
#   bash generate.sh --large      # same as no args: all sizes up to 256 MB
#   bash generate.sh --custom 64M # cap at 64 MB
#
# Output goes to data/datasets/huffman/. Set OUT=/some/folder to write elsewhere.
# Existing files with the same name are silently overwritten.
#
# Memory (Slurm / cgroup): Part 1 builds multi-hundred-MB files. The generator
# uses chunked sampling so peak RAM stays near one output buffer (not multi-GB
# Python lists). If the job still OOMs, raise #SBATCH --mem (e.g. 4G) or use
#   bash generate.sh --medium
#   bash generate.sh --custom 64M

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEN="$SCRIPT_DIR/generate.py"
OUT="${OUT:-$SCRIPT_DIR/../../datasets/huffman}"
SEED=42

if ! command -v python3 &>/dev/null; then
    echo "Error: python3 not found. Please install Python 3.6+."
    exit 1
fi

# No arguments = full suite (same as --large). Otherwise "${1:-large}" became the
# word "large", which did not match --large) and the script exited with "Usage".
if [ $# -eq 0 ]; then
    set -- --large
fi

# Parse the size tier argument
MAX_SIZE=""
TIER="large"
case "${1}" in
    --small)  MAX_SIZE="1M";   TIER="small"  ;;
    --medium) MAX_SIZE="16M";  TIER="medium" ;;
    --large)  MAX_SIZE="";     TIER="large"  ;;
    --custom)
        if [ -z "${2:-}" ]; then
            echo "Usage: $0 --custom <max_size>  (e.g. 64M)"
            exit 1
        fi
        MAX_SIZE="$2"; TIER="custom ($2)"
        ;;
    *)
        echo "Usage: $0 [--small|--medium|--large|--custom <size>]"
        exit 1
        ;;
esac

echo "=============================================================="
echo " Huffman Test Suite Generator  (tier: $TIER, seed: $SEED)"
echo "=============================================================="
if [ "$TIER" = "large" ]; then
    echo " (full tier: largest files ~256 MB each — use --medium/--small if OOM on Slurm)"
fi
echo ""

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

# -----------------------------------------------------------------------
# Part 1: Full automated suite (core types x sizes + entropy sweep)
# -----------------------------------------------------------------------
echo ">>> Part 1: Automated suite via generate.py --suite"
SUITE_ARGS=(--suite --seed "$SEED" --out-dir "$OUT")
if [ -n "$MAX_SIZE" ]; then
    SUITE_ARGS+=(--max-size "$MAX_SIZE")
fi
python3 "$GEN" "${SUITE_ARGS[@]}"

echo ""

# -----------------------------------------------------------------------
# Part 2: Hand-picked extra files for targeted testing
# -----------------------------------------------------------------------
echo ">>> Part 2: Hand-picked extras"

# Tiny edge cases (always generated regardless of tier)
python3 "$GEN" --type constant   --size 1K   --seed $SEED -o "$OUT/edge_constant_1K.in"
python3 "$GEN" --type two_symbol --size 1K   --seed $SEED -o "$OUT/edge_two_sym_1K.in"
python3 "$GEN" --type uniform    --size 1K   --seed $SEED -o "$OUT/edge_uniform_1K.in"
python3 "$GEN" --type sawtooth_16 --size 4K  --seed $SEED -o "$OUT/edge_sawtooth16_4K.in"

# Specific entropy targets at 1M (useful for regression)
for H in 0.5 1.5 2.5 3.5 4.5 5.5 6.5 7.5; do
    python3 "$GEN" --type entropy --entropy $H --size 1M --seed $SEED \
        -o "$OUT/entropy_H${H}_1M.in"
done

# Stress tests: large files at extreme entropies
if [ "$TIER" != "small" ]; then
    python3 "$GEN" --type entropy   --entropy 1.0 --size 16M --seed $SEED \
        -o "$OUT/stress_lowH_16M.in"
    python3 "$GEN" --type entropy   --entropy 8.0 --size 16M --seed $SEED \
        -o "$OUT/stress_highH_16M.in"
    python3 "$GEN" --type blocks_mixed --size 16M --seed $SEED \
        -o "$OUT/stress_mixed_blocks_16M.in"
fi

# GPU-scale workloads (only for medium/large tiers)
if [ "$TIER" = "large" ] || [ "$TIER" = "custom (64M)" ] || [ "$TIER" = "custom (128M)" ] || [ "$TIER" = "custom (256M)" ]; then
    echo ""
    echo ">>> GPU-scale workloads (64M--256M)"
    python3 "$GEN" --type zipf      --size 64M  --seed $SEED -o "$OUT/gpu_zipf_64M.in"
    python3 "$GEN" --type text      --size 64M  --seed $SEED -o "$OUT/gpu_text_64M.in"
    python3 "$GEN" --type entropy   --entropy 3.0 --size 256M --seed $SEED \
        -o "$OUT/gpu_entropy_H3_256M.in"
    python3 "$GEN" --type uniform   --size 256M --seed $SEED -o "$OUT/gpu_uniform_256M.in"
fi

echo ""
echo "=============================================================="
echo " Suite generation complete."
echo " Files: $(find "$OUT" -name '*.in' | wc -l)"
echo " Total: $(du -sh "$OUT" | cut -f1)"
echo " Path:  $OUT"
echo "=============================================================="
echo ""
echo "Example: make -C cuda/huffman/huffman_4.0 && ./cuda/huffman/huffman_4.0/run $OUT/entropy_H4.5_1M.in"
