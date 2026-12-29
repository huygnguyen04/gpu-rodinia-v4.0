#!/usr/bin/env python3
"""Draw the BFS figures from the tables in results/bfs.

Reads   results/bfs/timing.csv      search times, one row per GPU, graph and version
        results/bfs/counters.csv    hardware counters of one search (optional)
Writes  results/bfs/figures/*.pdf   for LaTeX
        results/bfs/figures/*.png   for the README

Usage: python3 bfs_figures.py [--results DIR]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"          # 4.0 and 3.1, can be told apart by colour-blind readers
GPU_SHADES = ["#a9cdf6", "#5fa2ea", "#257de0", "#154a87", "#0b2747"]
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
VERSIONS = [("3.1", ORANGE), ("4.0", BLUE)]
GRAPHS = {"rmat_1M": "RMAT, 1M nodes", "rmat_32M": "RMAT, 32M nodes", "grid": "Grid, 4M nodes"}
BASE_GPU = "RTX 2080 Ti"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.titlesize": 9, "legend.frameon": False, "pdf.fonttype": 42,
})


def label(value):
    return f"{value:.0f}×" if value >= 9.95 else f"{value:.1f}×"


def bars(ax, x, heights, color, name, width):
    ax.bar(x, heights, width * 0.92, color=color, label=name)
    for xi, h in zip(x, heights):
        ax.annotate(label(h), (xi, h), (0, 2), textcoords="offset points", ha="center", fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})


def finish(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(length=0)
    ax.margins(y=0.14)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(f"Written {out / name}.pdf and .png")


def speedup(times, out):
    """Speedup of 4.0 over 3.1 for every graph and GPU."""
    ratio = times["3.1"] / times["4.0"]
    gpus = [g for g in times.index.get_level_values("gpu").unique()
            if all((g, graph) in ratio.index for graph in GRAPHS)]
    shades = GPU_SHADES[-len(gpus):] if len(gpus) > 3 else GPU_SHADES[0:5:2][:len(gpus)]
    fig, ax = plt.subplots(figsize=(5.2, 2.3))
    width = 0.8 / len(gpus)
    for i, gpu in enumerate(gpus):
        x = [g + (i - (len(gpus) - 1) / 2) * width for g in range(len(GRAPHS))]
        bars(ax, x, [ratio[gpu, graph] for graph in GRAPHS], shades[i], gpu, width)
    ax.set_xticks(range(len(GRAPHS)), GRAPHS.values())
    finish(ax, "Speedup of 4.0 over 3.1")
    ax.legend(ncols=len(gpus), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "speedup")


def gpu_scaling(times, years, out):
    """How much faster each version gets on a newer GPU than on BASE_GPU."""
    gpus = [g for g in years.index if years[g] > years[BASE_GPU]
            and all((g, graph) in times.index for graph in GRAPHS)]
    fig, axes = plt.subplots(1, len(GRAPHS), figsize=(6.6, 2.2), sharey=True)
    for ax, (graph, title) in zip(axes, GRAPHS.items()):
        for i, (version, color) in enumerate(VERSIONS):
            gain = [times[version][BASE_GPU, graph] / times[version][g, graph] for g in gpus]
            bars(ax, [g + (i - 0.5) * 0.36 for g in range(len(gpus))], gain, color, version, 0.36)
        ax.axhline(1, color=MUTED, linewidth=1, linestyle=(0, (6, 4)))
        ax.set_xticks(range(len(gpus)), gpus)
        ax.set_title(title)
        finish(ax, f"Speed relative to {BASE_GPU}" if ax is axes[0] else "")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"BFS {n}" for n in names], ncols=2, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout()
    save(fig, out, "gpu_scaling")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[2] / "results")
    folder = ap.parse_args().results / "bfs"
    out = folder / "figures"
    out.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(folder / "timing.csv", dtype={"version": str})
    times = table.pivot(index=["gpu", "graph"], columns="version", values="mean_ms")
    years = table.drop_duplicates("gpu").set_index("gpu")["gpu_year"].sort_values(kind="stable")
    times = times.reindex(pd.MultiIndex.from_tuples(
        [(g, graph) for g in years.index for graph in table["graph"].unique() if (g, graph) in times.index],
        names=["gpu", "graph"]))
    speedup(times, out)
    gpu_scaling(times, years, out)


if __name__ == "__main__":
    main()
