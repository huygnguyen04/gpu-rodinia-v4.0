#!/usr/bin/env python3
"""
Crop a .fvecs file to the first N vectors (same TEXMEX binary layout).

Usage:
  python3 crop_fvecs.py --in sift_base.fvecs --out sift_base_50k.fvecs --max-vectors 50000
"""

from __future__ import annotations

import argparse
import struct
import sys


def main() -> None:
    p = argparse.ArgumentParser(description="Crop fvecs to first N vectors.")
    p.add_argument("--in", dest="inp", required=True, help="Input .fvecs path.")
    p.add_argument("--out", dest="outp", required=True, help="Output .fvecs path.")
    p.add_argument(
        "--max-vectors",
        type=int,
        required=True,
        help="Keep only the first N vectors.",
    )
    args = p.parse_args()

    if args.max_vectors < 1:
        sys.exit("--max-vectors must be >= 1")

    with open(args.inp, "rb") as fin, open(args.outp, "wb") as fout:
        written = 0
        while written < args.max_vectors:
            hdr = fin.read(4)
            if len(hdr) < 4:
                break
            (d,) = struct.unpack("<i", hdr)
            body = fin.read(4 * d)
            if len(body) < 4 * d:
                sys.exit(f"truncated vector after {written} records")
            fout.write(hdr)
            fout.write(body)
            written += 1

    print(f"Wrote {written} vectors to {args.outp}")


if __name__ == "__main__":
    main()
