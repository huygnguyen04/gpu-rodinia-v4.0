#!/bin/bash
# Make btree<size>.txt and command<size>.txt in data/datasets/b+tree.
# The 1K and 1M sets are already there.
GEN=$(cd "$(dirname "$0")" && pwd)
cd "$GEN/../../datasets/b+tree" || exit 1

python3 "$GEN/btreegen.py" 10000    10k
python3 "$GEN/btreegen.py" 100000   100k
python3 "$GEN/btreegen.py" 2000000  2M
python3 "$GEN/btreegen.py" 5000000  5M
python3 "$GEN/btreegen.py" 10000000 10M
