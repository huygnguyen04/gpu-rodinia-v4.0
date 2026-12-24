# BFS 4.0

A frontier-based breadth-first search in the style of Gunrock (its own code, it does not use the
Gunrock library). It replaces the full scan over all nodes in [BFS 3.1](../bfs_3.1/README.md)
with a list of the nodes to visit next.

## Build and run

```bash
make
bash ../../../data/generators/bfs/random/generate.sh 64k     # once, to get a graph
./run                                                        # uses graph64k.txt
./bfs /path/to/graph.txt
```

Input files are the same as for 3.1. For graphs that keep a modern GPU busy, use the RMAT
generator: `bash data/generators/bfs/rmat/generate.sh sparse 8M`.

| Option | Meaning |
|---|---|
| `-n 64` | Number of searches, each from another start node (default: 64) |
| `-check` | Compare every result with a serial search on the CPU. Use it once on a new GPU or graph |

The distances of the first search go to `result_gunrock.txt`, in the same format as 3.1. To
check one version against the other:

```bash
cmp result_gunrock.txt ../bfs_3.1/result.txt && echo same
```

`make nvtx` builds `bfs_nvtx`, with NVTX ranges for the Nsight Systems timeline.

## What is measured

Both versions use the same code for this ([`bfs_common.h`](../../util/bfs_common.h)). As in
Graph500 and the GAP benchmark suite, a measurement is 64 searches from different start nodes:

* **Start nodes.** The node in the graph file, then random nodes with at least one edge. They are
  the same in every run and in both versions.
* **Search.** The time from resetting the distances to the last level, with the graph already on
  the GPU. One search runs before the timed ones, because CUDA loads kernels on first use.
* **Copies.** The graph copy and the copy of each result are timed separately. Host memory is
  pinned in both versions, so a slow copy does not look like a slow search.
* **GTEPS.** Billion edges per second, as harmonic mean. It counts the stored edges of the nodes
  that were reached. Graph500 counts an undirected edge once, so its number is half of this one.

## What changed from 3.1

* **Frontier queues.** Only nodes of the current level are processed.
* **Degree buckets.** Nodes with up to 32, up to 1024 and more edges go to different kernels, so
  one high-degree node does not hold up the others.
* **Push and pull.** Large frontiers switch to the pull direction (`ALPHA` and `BETA` in the
  source set when).
* **Many levels per launch.** Road networks have thousands of levels with few nodes each. While a
  frontier has at most 16K nodes and 64K edges, one kernel runs level after level without going
  back to the CPU, and its threads share the edges evenly (`NARROW_NODES`, `NARROW_EDGES` and
  `SOLO_EDGES` in the source). This needs a GPU from Pascal (2016) or later.
* **Bitmap of visited nodes.** One bit per node instead of one byte. In the pull direction a warp
  handles one 32-bit word of it, so it needs no atomics there and skips full words at once.
* **Edge count on the fly.** The push/pull decision needs the number of edges of the next
  frontier. The kernels count them in the same atomic add that gives a node its place in the
  queue.

Background, design and measurements: [BFS report](../../../docs/bfs/Rodinia_v4_0_BFS_Report.pdf).
The report measured an earlier version: one search from node 0, pageable memory in 3.1, two more
kernels per level and no multi-level kernel in 4.0, and RMAT graphs that stored each edge in one direction only.
