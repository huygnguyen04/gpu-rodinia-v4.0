# BFS results: 3.1 against 4.0

BFS 4.0 is **23 to 53 times faster** than 3.1 on RMAT graphs and **4 to 10 times faster** on a
road-like grid. Both versions give the same distances.

## Speedup

![Speedup of BFS 4.0 over 3.1](figures/speedup.png)

Mean time of one search in milliseconds, 3.1 → 4.0:

| Graph | Stored edges | RTX 2080 Ti | H100 NVL | RTX 5080 |
|---|---|---|---|---|
| RMAT, 1M nodes | 17M | 14.6 → 0.49 (30×) | 13.9 → 0.30 (46×) | 10.7 → 0.22 (49×) |
| RMAT, 32M nodes | 537M | 411 → 17.7 (23×) | 216 → 4.1 (53×) | 239 → 5.7 (41×) |
| Grid, 4M nodes | 16M | 223 → 22.5 (9.9×) | 96 → 24.5 (3.9×) | 101 → 16.0 (6.4×) |

## Gain from newer GPUs

![Speed of each version relative to an RTX 2080 Ti](figures/gpu_scaling.png)

On the RMAT graphs 4.0 gains more from a newer GPU than 3.1 does: from the RTX 2080 Ti to the
H100, the 32M graph gets 4.4 times faster with 4.0 and 1.9 times faster with 3.1.

The grid shows the opposite. It has thousands of levels with few nodes each, so there
is too little work per level to fill a larger GPU.

## How it was measured

* **Time** is one search with the graph already on the GPU, including kernel launches. It is the mean
  over 64 start nodes (8 for the grid) and two runs. Reading the file and copying the graph are left out.
* **Graphs** are undirected. The RMAT graphs use the Graph500 parameters with 8 edges per node, the
  grid has 2000 × 2000 nodes. RMAT graphs were made again on each machine, so they have the same size
  but not the same edges.
* **Checks:** 4.0 was compared with a serial search on the CPU on every graph.
* **Limits:** the machines also have different CPUs. On the H100, a few of the 64 start nodes of the
  32M graph reach almost nothing, which lowers both means slightly.
* The [BFS report](../../docs/bfs/Rodinia_v4_0_BFS_Report.pdf) measured an earlier 4.0 in another way.
  Do not mix its numbers with these. Its real graphs have not been measured again yet.

## Files

| File | Content |
|---|---|
| `timing.csv` | Every time behind the tables and figures |
| `figures/` | Each figure as PDF for LaTeX and as PNG |

`python3 profiling/analysis/bfs_figures.py` draws the figures again from the table.
