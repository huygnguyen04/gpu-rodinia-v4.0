# BFS 4.0

A frontier-based breadth-first search in the style of Gunrock. It replaces the full scan over
all nodes in [BFS 3.1](../bfs_3.1/README.md) with a list of the nodes to visit next.

## Build and run

```bash
make
bash ../../../data/generators/bfs/random/generate.sh 64k     # once, to get a graph
./run                                                        # uses graph64k.txt
./bfs /path/to/graph.txt
```

Input files are the same as for 3.1. For graphs that keep a modern GPU busy, use the RMAT
generator: `bash data/generators/bfs/rmat/generate.sh sparse 8M`.

The program prints its timings and writes the distances to `result_gunrock.txt`, in the same
format as 3.1. To check one version against the other:

```bash
cmp result_gunrock.txt ../bfs_3.1/result.txt && echo same
```

`make nvtx` builds `bfs_nvtx`, with NVTX ranges for the Nsight Systems timeline. It writes
`result_gunrock_style.txt`.

## What changed from 3.1

* **Frontier queues.** Only nodes of the current level are processed.
* **Degree buckets.** Nodes with up to 32, up to 1024 and more edges go to different kernels, so
  one high-degree node does not hold up the others.
* **Push and pull.** Large frontiers switch to the pull direction (`ALPHA` and `BETA` in the
  source set when).
* **Bitmap of visited nodes.** One bit per node instead of one byte.

Background, design and measurements: [BFS report](../../../docs/bfs/Rodinia_v4_0_BFS_Report.pdf).
