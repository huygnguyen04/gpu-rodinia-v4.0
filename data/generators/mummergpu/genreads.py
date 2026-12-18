#!/usr/bin/env python3
"""Sample reads of a fixed length from a FASTA reference and print them as multi-FASTA.

Usage: genreads.py [-s SEED] <reference file> <length of reads> <number of reads>

Created by Cole Trapnell and Michael Schatz.
"""

import argparse
import random
import sys


def main():
    ap = argparse.ArgumentParser(description="Sample fixed-length reads from a FASTA reference.")
    ap.add_argument("reference")
    ap.add_argument("read_length", type=int)
    ap.add_argument("num_reads", type=int)
    ap.add_argument("-s", "--seed", type=int, default=0, help="random seed (default 0)")
    args = ap.parse_args()

    with open(args.reference) as f:
        lines = f.readlines()
    if not lines or ">" not in lines[0]:
        sys.exit("File is not in FASTA format")
    seq = "".join(line.strip() for line in lines[1:])

    random.seed(args.seed)
    for rid in range(1, args.num_reads + 1):
        start = random.randint(0, len(seq) - args.read_length)
        end = start + args.read_length
        print(f">rid{rid} {start + 1}-{end + 1}")
        print(seq[start:end])


if __name__ == "__main__":
    main()
