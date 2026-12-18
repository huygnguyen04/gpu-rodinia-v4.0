#!/usr/bin/env python3
"""Average the ncu metrics of a benchmark per kernel.

Reads   results/<benchmark>/raw/<dataset>/<gpu>/<version>/ncu_metrics.csv
Writes  results/<benchmark>/ncu/metrics.csv
        one row per dataset, GPU, version and kernel: <metric>_mean and <metric>_std

The first launch of each kernel is a warm-up and is left out, unless the kernel
ran only once.

Usage: python3 ncu_summary.py <benchmark> [--results DIR]
"""

import argparse
from pathlib import Path

import pandas as pd

# ncu metric -> column name. Metrics missing from a report are skipped.
METRICS = {
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "SM throughput (%)",
    "sm__instruction_throughput.avg.pct_of_peak_sustained_active": "SM busy (%)",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "Occupancy (%)",
    "sm__cycles_active.avg": "SM active cycles",
    "l1tex__t_sector_hit_rate.pct": "L1 hit rate (%)",
    "l1tex__throughput.avg.pct_of_peak_sustained_active": "L1 throughput (%)",
    "lts__t_sector_hit_rate.pct": "L2 hit rate (%)",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed": "L2 throughput (%)",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "Memory throughput (%)",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "DRAM throughput (%)",
    "dram__bytes.sum.per_second": "DRAM bandwidth",
}


def average_per_kernel(csv_file):
    df = pd.read_csv(csv_file, skiprows=[1])        # row 1 holds the units
    units = pd.read_csv(csv_file, nrows=1).iloc[0]
    present = [m for m in METRICS if m in df.columns]

    launch = df.groupby("Kernel Name").cumcount()
    launches = df.groupby("Kernel Name")["Kernel Name"].transform("size")
    df = df[(launch > 0) | (launches == 1)]

    rows = []
    for kernel, group in df.groupby("Kernel Name"):
        row = {"kernel": kernel.split("(")[0].strip(), "launches": len(group),
               "grid": group["Grid Size"].iloc[0], "block": group["Block Size"].iloc[0]}
        for m in present:
            name = METRICS[m]
            if m == "dram__bytes.sum.per_second":
                name = f"{name} ({units[m]})"
            values = pd.to_numeric(group[m], errors="coerce")
            row[f"{name}_mean"] = values.mean()
            row[f"{name}_std"] = values.std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("launches", ascending=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("benchmark", help="bfs, kmeans, huffman, nn or hotspot")
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[2] / "results")
    args = ap.parse_args()

    raw_dir = args.results / args.benchmark / "raw"
    tables = []
    for f in sorted(raw_dir.glob("*/*/*/ncu_metrics.csv")):
        table = average_per_kernel(f)
        version, gpu, dataset = f.parent.name, f.parents[1].name, f.parents[2].name
        for i, (column, value) in enumerate([("dataset", dataset), ("gpu", gpu), ("version", version)]):
            table.insert(i, column, value)
        tables.append(table)
    if not tables:
        raise SystemExit(f"No ncu results under {raw_dir}. Run profiling/profile.sh first.")

    out_dir = args.results / args.benchmark / "ncu"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(out_dir / "metrics.csv", index=False, float_format="%.6f")

    means = [c for c in result.columns if c.endswith("_mean")]
    print(result[["dataset", "gpu", "version", "kernel", "launches"] + means].to_string(index=False, float_format="%.2f"))
    print(f"\nWritten to {out_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
