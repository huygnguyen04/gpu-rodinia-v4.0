#!/usr/bin/env python3
"""
Verify a .fvecs file truly came from the .db files referenced by a Rodinia nn
filelist (same parsing as cuda/nn).

Why: hurricanegen reseeds RNG every run, and Rodinia filelists are resolved
relative to the filelist's directory. It's easy to end up with a stale .fvecs
that was built from a different generation of the same-named .db files.

Exits non-zero if anything mismatches.
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys
from typing import Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify .fvecs matches filelist .db files.")
    p.add_argument("--filelist", required=True, help="nn filelist_*.txt path.")
    p.add_argument("--fvecs", required=True, help="db_*.fvecs path to verify.")
    p.add_argument(
        "--max-diff-print",
        type=int,
        default=10,
        help="Stop printing per-record mismatches after this many.",
    )
    p.add_argument(
        "--abs-tol",
        type=float,
        default=1e-3,
        help="Absolute float32 tolerance per coordinate.",
    )
    return p.parse_args()


def parse_lat_lng_like_original(line: str) -> Tuple[float, float]:
    return float(line[28:33]), float(line[33:38])


def iter_db_paths(filelist: pathlib.Path) -> Iterable[pathlib.Path]:
    base = filelist.parent
    with filelist.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            p = pathlib.Path(s)
            yield (base / p).resolve() if not p.is_absolute() else p


def load_db_records(filelist: pathlib.Path) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for db in iter_db_paths(filelist):
        if not db.exists():
            sys.exit(f"FAIL: filelist references missing file: {db}")
        with db.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                out.append(parse_lat_lng_like_original(line))
    return out


def load_fvecs(path: pathlib.Path) -> Tuple[int, List[Tuple[float, float]]]:
    rows: List[Tuple[float, float]] = []
    with path.open("rb") as f:
        data = f.read()
    pos = 0
    dim_seen = -1
    while pos < len(data):
        if pos + 4 > len(data):
            sys.exit(f"FAIL: truncated dim at byte {pos} in {path}")
        (d,) = struct.unpack_from("<i", data, pos)
        pos += 4
        if dim_seen < 0:
            dim_seen = d
        elif d != dim_seen:
            sys.exit(f"FAIL: ragged dims in {path}: {dim_seen} vs {d}")
        if pos + 4 * d > len(data):
            sys.exit(f"FAIL: truncated vector body at byte {pos} in {path}")
        if d != 2:
            sys.exit(
                f"FAIL: dim={d} in {path}; this verifier expects 2-D lat/lng fvecs."
            )
        x, y = struct.unpack_from("<2f", data, pos)
        pos += 4 * d
        rows.append((x, y))
    return dim_seen, rows


def main() -> None:
    args = parse_args()
    filelist = pathlib.Path(args.filelist).resolve()
    fvecs = pathlib.Path(args.fvecs).resolve()
    if not filelist.exists():
        sys.exit(f"FAIL: missing filelist: {filelist}")
    if not fvecs.exists():
        sys.exit(f"FAIL: missing fvecs: {fvecs}")

    db_rows = load_db_records(filelist)
    dim, fv_rows = load_fvecs(fvecs)

    print(f"filelist            : {filelist}")
    print(f"fvecs               : {fvecs}")
    print(f"records in DB files : {len(db_rows)}")
    print(f"records in fvecs    : {len(fv_rows)} (dim={dim})")

    if len(db_rows) != len(fv_rows):
        sys.exit(
            "FAIL: record count mismatch — fvecs is stale relative to current .db files. "
            "Re-run convert_filelist_to_fvecs.py against this filelist."
        )

    mismatches = 0
    for i, ((dlat, dlng), (flat, flng)) in enumerate(zip(db_rows, fv_rows)):
        if abs(dlat - flat) > args.abs_tol or abs(dlng - flng) > args.abs_tol:
            if mismatches < args.max_diff_print:
                print(
                    f"  diff at {i}: db=({dlat:.4f},{dlng:.4f}) "
                    f"fvecs=({flat:.4f},{flng:.4f})"
                )
            mismatches += 1

    if mismatches:
        sys.exit(
            f"FAIL: {mismatches} per-record mismatches — fvecs does not match current .db. "
            "Re-run the converter."
        )
    print("OK: fvecs matches filelist (counts and per-record values agree).")


if __name__ == "__main__":
    main()
