#!/usr/bin/env python3
"""Check that NN 3.1 and NN 4.0 return the same nearest neighbours.

Uses the files that data/generators/nn/convert_filelist_to_fvecs.py makes from a list
(NAME = filelist by default, all in data/datasets/nn):
    NAME.txt          the .db files read by 3.1
    NAME.fvecs        the same records as vectors, read by 4.0
    NAME_query.fvecs  the query point
    NAME_map.tsv      vector number -> original record

NN 3.1 prints Euclidean distances and NN 4.0 squared distances, so the 3.1 values are
squared first. The check passes when both versions return the same set of records, or
when the records differ but every distance agrees (ties).

Usage: python3 compare_nn.py [NAME] [--lat 30] [--lng 90] [-k 5] [--method gemm]
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(cmd, cwd):
    result = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"Command failed: {' '.join(map(str, cmd))}\n{result.stdout}{result.stderr}")
    return result.stdout


def parse_legacy(text):
    """Lines look like '<record> --> Distance=1.234'. Returns [(record, squared distance)]."""
    matches = re.findall(r"^(.*?)\s*-->\s*Distance=([0-9eE+\-.]+)", text, re.M)
    return [(record.strip(), float(d) ** 2) for record, d in matches]


def parse_modern(text, records):
    """The line looks like 'Query 0:  [12]=1.5  [7]=2.0'. Returns [(record, squared distance)]."""
    line = re.search(r"^Query\s+0:(.*)$", text, re.M)
    pairs = re.findall(r"\[(\d+)\]=([0-9eE+\-.]+)", line.group(1)) if line else []
    return [(records.get(int(i), f"<unknown vector {i}>"), float(d)) for i, d in pairs]


def load_map(path):
    with open(path, encoding="utf-8") as f:
        next(f)                                     # header
        rows = (line.rstrip("\n").split("\t", 3) for line in f)
        return {int(r[0]): r[3].strip() for r in rows if len(r) == 4}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", default="filelist")
    ap.add_argument("--data", type=Path, default=ROOT / "data/datasets/nn", help="folder with the files")
    ap.add_argument("--lat", type=float, default=30, help="query latitude used for the conversion")
    ap.add_argument("--lng", type=float, default=90, help="query longitude used for the conversion")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--method", choices=("gemm", "streaming"), default="streaming",
                    help="distance method of 4.0; streaming is the more exact one for 2-D data")
    ap.add_argument("--tolerance", type=float, default=1e-3, help="relative tolerance on distances")
    args = ap.parse_args()

    data = args.data.resolve()
    legacy_bin = ROOT / "cuda/nn/nn_3.1/nn"
    modern_bin = ROOT / "cuda/nn/nn_4.0/nn"
    db, query = data / f"{args.name}.fvecs", data / f"{args.name}_query.fvecs"
    for path in (legacy_bin, modern_bin, data / f"{args.name}.txt", db, query, data / f"{args.name}_map.tsv"):
        if not path.exists():
            sys.exit(f"Missing: {path}")

    legacy = parse_legacy(run([legacy_bin, f"{args.name}.txt", "-r", args.k, "-lat", args.lat, "-lng", args.lng], data))
    modern = parse_modern(run([modern_bin, "--db", db, "--query", query, "-k", args.k, "--method", args.method], data),
                          load_map(data / f"{args.name}_map.tsv"))
    if not legacy or not modern:
        sys.exit("Could not read the neighbours from the program output.")

    print(f"{'rank':>4}  {'3.1 dist^2':>12}  {'4.0 dist^2':>12}  same record")
    distances_ok = True
    for rank, ((rec_a, d_a), (rec_b, d_b)) in enumerate(zip(legacy, modern), 1):
        distances_ok &= abs(d_a - d_b) <= args.tolerance * max(d_a, d_b, 1e-3)
        print(f"{rank:>4}  {d_a:>12.6f}  {d_b:>12.6f}  {'yes' if rec_a == rec_b else 'no'}")

    common = len({r for r, _ in legacy} & {r for r, _ in modern})
    same_set = common == len({r for r, _ in legacy}) and len(legacy) == len(modern)
    print(f"\nSame records: {common}/{len(legacy)}   distances within {args.tolerance:g}: {distances_ok}")
    if same_set:
        print("PASS")
    elif distances_ok:
        print("PASS (different records at equal distance)")
    else:
        sys.exit("FAIL")


if __name__ == "__main__":
    main()
