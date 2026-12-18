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

The program prints transfer and kernel times and writes the distance of every node to
`result.txt` (-1 for nodes that cannot be reached).

`make nvtx` builds `bfs_nvtx`, the same code with NVTX ranges around file reading, transfers
and every kernel launch, to look at in the Nsight Systems timeline.

## How it works

One thread handles one node. Each level of the graph runs two kernels until no node is added:

1. `Kernel` visits the neighbours of the nodes in the current frontier and sets their distance.
2. `Kernel2` turns the nodes it found into the next frontier.

Both kernels scan all nodes at every level, even if the frontier is small.

| File | Content |
|---|---|
| `src/bfs.cu` | Main program |
| `src/bfs_nvtx.cu` | Main program with NVTX ranges |
| `src/kernel.cu`, `src/kernel2.cu` | The two kernels |
