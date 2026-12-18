#!/bin/bash
# Make hurricane records in data/datasets/nn: cane<size>_<files>_<i>.db plus the file
# list list<size>_<files>.txt that nn reads.
#
# Usage: generate.sh                 64k ... 1024k records
#        generate.sh 8192k 32768k    the sizes you name (k = 1024 records)
#        FILES=1 generate.sh 64k     number of .db files per size (default 4)
#
# Every record takes 49 bytes, so 131072k records are about 6.5 GB.
GEN=$(cd "$(dirname "$0")" && pwd)
make -s -C "$GEN" || exit 1
cd "$GEN/../../datasets/nn" || exit 1

[ $# -gt 0 ] || set -- 64k 128k 256k 512k 1024k
for size in "$@"; do
    "$GEN/hurricanegen" $((${size%k} * 1024)) "${FILES:-4}"
done
