#!/usr/bin/env python3
"""
Convert a hurricane file list (the input of NN 3.1) into `.fvecs` files for NN 4.0.

This keeps parsing consistent with `cuda/nn/nn_3.1/src/nn_cuda.cu`:
  - read each .db line
  - take latitude from chars [28:33]
  - take longitude from chars [33:38]

Output for a list called NAME.txt, next to the list unless you pass other paths:
  - NAME.fvecs        (N vectors, dim=2, [lat, lng])
  - NAME_query.fvecs  (1 vector, dim=2, [query_lat, query_lng])
  - NAME_map.tsv      (vector number -> source file + line + raw record)

Example: python3 convert_filelist_to_fvecs.py filelist.txt --lat 30 --lng 90
"""

from __future__ import annotations

import argparse
import pathlib
import struct
from typing import Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert Rodinia nn filelist to fvecs.")
    p.add_argument(
        "filelist",
        help="File list read by NN 3.1, e.g. filelist.txt.",
    )
    p.add_argument("--lat", type=float, required=True, help="Query latitude.")
    p.add_argument("--lng", type=float, required=True, help="Query longitude.")
    p.add_argument(
        "--db-out",
        help="Output path for the database (default: NAME.fvecs).",
    )
    p.add_argument(
        "--query-out",
        help="Output path for the query (default: NAME_query.fvecs).",
    )
    p.add_argument(
        "--map-out",
        help="Output path for the row mapping (default: NAME_map.tsv).",
    )
    return p.parse_args()


def parse_lat_lng_like_original(line: str) -> Tuple[float, float]:
    # Original code reads fixed substrings from a 49-char record buffer.
    # Keep exact behavior first; fallback to token parsing if needed.
    try:
        lat = float(line[28:33])
        lng = float(line[33:38])
        return lat, lng
    except ValueError:
        toks = line.split()
        if len(toks) < 8:
            raise ValueError(f"Could not parse lat/lng from line: {line!r}")
        return float(toks[6]), float(toks[7])


def iter_db_paths(filelist: pathlib.Path) -> Iterable[pathlib.Path]:
    base = filelist.parent
    with filelist.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            p = pathlib.Path(s)
            yield (base / p).resolve() if not p.is_absolute() else p


def load_vectors(filelist: pathlib.Path) -> Tuple[List[Tuple[float, float]], List[str]]:
    vecs: List[Tuple[float, float]] = []
    mapping_rows: List[str] = []

    for db in iter_db_paths(filelist):
        if not db.exists():
            raise FileNotFoundError(f"DB file not found from filelist: {db}")
        with db.open("r", encoding="utf-8", errors="replace") as f:
            for line_no, line in enumerate(f, start=1):
                rec = line.rstrip("\n")
                if not rec:
                    continue
                lat, lng = parse_lat_lng_like_original(rec)
                idx = len(vecs)
                vecs.append((lat, lng))
                mapping_rows.append(f"{idx}\t{db}\t{line_no}\t{rec}")
    return vecs, mapping_rows


def write_fvecs(path: pathlib.Path, vectors: Iterable[Tuple[float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for x, y in vectors:
            f.write(struct.pack("<i", 2))
            f.write(struct.pack("<ff", float(x), float(y)))


def main() -> None:
    args = parse_args()
    filelist = pathlib.Path(args.filelist).resolve()
    base = filelist.with_suffix("")
    db_out = pathlib.Path(args.db_out or f"{base}.fvecs").resolve()
    query_out = pathlib.Path(args.query_out or f"{base}_query.fvecs").resolve()
    map_out = pathlib.Path(args.map_out or f"{base}_map.tsv").resolve()

    vecs, mapping_rows = load_vectors(filelist)
    if not vecs:
        raise RuntimeError("No vectors found in provided filelist.")

    write_fvecs(db_out, vecs)
    write_fvecs(query_out, [(args.lat, args.lng)])
    map_out.parent.mkdir(parents=True, exist_ok=True)
    map_out.write_text(
        "index\tsource_file\tline_number\traw_record\n" + "\n".join(mapping_rows) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote DB vectors:   {len(vecs)} -> {db_out}")
    print(f"Wrote query vector: 1 -> {query_out}  (lat={args.lat}, lng={args.lng})")
    print(f"Wrote index map:    {map_out}")


if __name__ == "__main__":
    main()
