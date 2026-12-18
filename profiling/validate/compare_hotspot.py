#!/usr/bin/env python3
"""Compare two HotSpot output files cell by cell.

The Rodinia HotSpot output format is one "<index>\t<temp>\n" per line in
row-major order. This script parses both files, ensures the row counts and
indices match, and reports max abs diff, mean abs diff, and RMSE.

Usage:
    python3 compare_hotspot.py <reference.out> <candidate.out> [--tol 1e-3]

Exit code is 0 iff max_abs_diff <= tol.
"""

import argparse
import math
import sys
from pathlib import Path


def load_output(path: Path):
    temps = []
    indices = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Bad line in {path}: {line!r}")
            idx = int(parts[0])
            t = float(parts[1])
            indices.append(idx)
            temps.append(t)
    return indices, temps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("cand", type=Path)
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="max abs diff tolerance (default 1e-3 C)")
    args = ap.parse_args()

    ri, rt = load_output(args.ref)
    ci, ct = load_output(args.cand)

    if len(ri) != len(ci):
        print(f"FAIL: line count differs ({len(ri)} vs {len(ci)})")
        sys.exit(1)
    if ri != ci:
        # Allow either source to use sequential indices regardless of value
        if any(a != b for a, b in zip(ri, ci)):
            print("FAIL: row indices differ")
            sys.exit(1)

    n = len(rt)
    max_d = 0.0
    sum_d = 0.0
    sq_d = 0.0
    arg_max = -1
    for k, (a, b) in enumerate(zip(rt, ct)):
        d = abs(a - b)
        sum_d += d
        sq_d += d * d
        if d > max_d:
            max_d = d
            arg_max = k

    rmse = math.sqrt(sq_d / n) if n else 0.0
    mean = sum_d / n if n else 0.0

    print(f"n           = {n}")
    print(f"max_abs_diff= {max_d:.6e}  (at idx {arg_max})")
    print(f"mean_abs_diff = {mean:.6e}")
    print(f"rmse        = {rmse:.6e}")
    print(f"tolerance   = {args.tol:.3e}")
    if max_d <= args.tol:
        print("PASS")
        sys.exit(0)
    else:
        print("FAIL: max_abs_diff exceeds tolerance")
        sys.exit(1)


if __name__ == "__main__":
    main()
