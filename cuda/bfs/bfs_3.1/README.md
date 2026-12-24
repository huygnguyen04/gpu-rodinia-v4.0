# BFS 3.1

The original Rodinia breadth-first search: level-synchronous and vertex-parallel, by
P. Harish and P. J. Narayanan (IIIT Hyderabad), "Accelerating Large Graph Algorithms on the
GPU using CUDA," HiPC 2007.

## Build and run

```bash
make
bash ../../../data/generators/bfs/random/generate.sh 64k     # once, to get a graph
./run                                                        # uses graph64k.txt
./bfs /path/to/graph.txt
```

Graphs are text files in the Rodinia CSR format. See
[data/generators/bfs](../../../data/generators/bfs/README.md) for the format and for larger graphs.

The program searches from 64 start nodes and prints the time of each search. `-n 8` runs 8
searches, and `-check` compares every result with a serial search on the CPU. The distances of
the first search go to `result.txt` (-1 for nodes that cannot be reached).

[BFS 4.0](../bfs_4.0/README.md#what-is-measured) has the same options and measures the same way.

`make nvtx` builds `bfs_nvtx`, the same code with NVTX ranges around the copies and every level,
to look at in the Nsight Systems timeline.

## How it works

One thread handles one node. Each level of the graph runs two kernels until no node is added:

1. `Kernel` visits the neighbours of the nodes in the current frontier and sets their distance.
2. `Kernel2` turns the nodes it found into the next frontier.

Both kernels scan all nodes at every level, even if the frontier is small.

The kernels are the original ones. The main program differs from Rodinia 3.1: it starts at the
node given in the graph file (the original always starts at node 0) and then at random nodes, the
graph is in pinned memory, and the state of a search is reset on the GPU instead of copied to it.

| File | Content |
|---|---|
| `src/bfs.cu` | Main program |
| `src/kernel.cu`, `src/kernel2.cu` | The two kernels |
| [`cuda/util/bfs_common.h`](../../util/bfs_common.h) | Options, start nodes, timing and check, shared with 4.0 |
