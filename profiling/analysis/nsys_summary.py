#!/usr/bin/env python3
"""Average the nsys runs of a benchmark and compare version 3.1 with 4.0.

Reads   results/<benchmark>/raw/<dataset>/<gpu>/<version>/run*_cuda_api_gpu_sum.csv
Writes  results/<benchmark>/nsys/speedup.csv
        results/<benchmark>/nsys/speedup_{kernel,memory,total}_<gpu>.png

Kernel time is the sum of all CUDA kernels, memory time the sum of all copies and
memsets, and total is kernel + memory. CUDA API calls (host time) are not counted.
Speedup = time of 3.1 / time of 4.0, so a value above 1 means 4.0 is faster.

Usage: python3 nsys_summary.py <benchmark> [--results DIR] [--no-plots]
"""

import argparse
import re
from pathlib import Path

import pandas as pd

CATEGORIES = {"kernel": "CUDA_KERNEL", "memory": "MEMORY_OPER"}
METRICS = ["kernel", "memory", "total"]


def mean_times_ms(run_files):
    """Mean kernel, memory and total time in milliseconds over all runs."""
    runs = []
    for f in run_files:
        df = pd.read_csv(f)
        times = {name: df.loc[df["Category"] == cat, "Total Time (ns)"].sum() / 1e6
                 for name, cat in CATEGORIES.items()}
        times["total"] = times["kernel"] + times["memory"]
        runs.append(times)
    return pd.DataFrame(runs).mean()


def natural_key(text):
    """Sort 2M_32 before 10M_32: compare digit groups as numbers."""
    return [(0, int(t), "") if t.isdigit() else (1, 0, t.lower())
            for t in re.split(r"(\d+)", text) if t]


def summarize(raw_dir):
    rows = []
    for gpu_dir in sorted(raw_dir.glob("*/*/"), key=lambda p: natural_key(p.parent.name)):
        row = {"dataset": gpu_dir.parent.name, "gpu": gpu_dir.name}
        for version in ("3.1", "4.0"):
            files = sorted((gpu_dir / version).glob("run*_cuda_api_gpu_sum.csv"))
            row[f"runs_{version}"] = len(files)
            if files:
                for name, ms in mean_times_ms(files).items():
                    row[f"{name}_ms_{version}"] = ms
        if row["runs_3.1"] and row["runs_4.0"]:
            for name in METRICS:
                new = row[f"{name}_ms_4.0"]
                row[f"speedup_{name}"] = row[f"{name}_ms_3.1"] / new if new > 0 else None
        if row["runs_3.1"] or row["runs_4.0"]:
            rows.append(row)
    return pd.DataFrame(rows)


def plot(table, benchmark, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for gpu, group in table.groupby("gpu"):
        for name in METRICS:
            data = group.dropna(subset=[f"speedup_{name}"])
            if data.empty:
                continue
            fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(data)), 4.5))
            bars = ax.bar(data["dataset"], data[f"speedup_{name}"], width=0.65, color="#2c7bb6")
            ax.bar_label(bars, fmt="%.2f", fontsize=8)
            ax.axhline(1, color="gray", linestyle="--", linewidth=1)
            if data[f"speedup_{name}"].max() > 50 * data[f"speedup_{name}"].min():
                ax.set_yscale("log")
            ax.set_ylabel("Speedup (3.1 time / 4.0 time)")
            ax.set_title(f"{benchmark}: {name} speedup on {gpu.replace('_', ' ')}")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            fig.savefig(out_dir / f"speedup_{name}_{gpu}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("benchmark", help="bfs, kmeans, huffman, nn or hotspot")
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[2] / "results")
    ap.add_argument("--no-plots", action="store_true", help="only write the CSV")
    args = ap.parse_args()

    raw_dir = args.results / args.benchmark / "raw"
    table = summarize(raw_dir)
    if table.empty:
        raise SystemExit(f"No nsys results under {raw_dir}. Run profiling/profile.sh first.")

    out_dir = args.results / args.benchmark / "nsys"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "speedup.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False, float_format="%.3f"))
    if not args.no_plots and "speedup_total" in table:
        plot(table, args.benchmark, out_dir)
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
