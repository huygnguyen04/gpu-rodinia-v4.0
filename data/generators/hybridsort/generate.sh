#!/bin/bash
# Make files of random floats (1K.txt ... 100M.txt) in data/datasets/hybridsort.
GEN=$(cd "$(dirname "$0")" && pwd)
cd "$GEN/../../datasets/hybridsort" || exit 1

python3 "$GEN/hybrid_gen.py" 1000      1K
python3 "$GEN/hybrid_gen.py" 10000     10K
python3 "$GEN/hybrid_gen.py" 100000    100K
python3 "$GEN/hybrid_gen.py" 1000000   1M
python3 "$GEN/hybrid_gen.py" 10000000  10M
python3 "$GEN/hybrid_gen.py" 100000000 100M
