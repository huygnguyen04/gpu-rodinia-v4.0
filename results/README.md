# Results

Speedup is the time of version 3.1 divided by the time of 4.0, so a value below 1 means that 4.0 is
slower.

| Workload | Status | Speedup of 4.0 |
|---|---|---|
| [BFS](bfs/README.md) | Measured with the current code on 3 GPUs | RMAT graphs 23 to 53, grid 3.9 to 9.9 |
| KMeans | Preliminary | 0.45 to 3.44 (14 inputs, A100) |
| Huffman | Preliminary | 0.73 to 1.94 (17 inputs, A100) |
| KNN, HotSpot | Not measured yet | |

## Preliminary: KMeans and Huffman

These numbers belong to the first 4.0 versions. They will be measured again once the code is updated.

```
nsys_summary.csv       times measured with Nsight Systems (A100)
<workload>/nsys/       timing plots
<workload>/ncu/        hardware counters measured with Nsight Compute (H100)
```

In these files `original` is 3.1 and `opt` is 4.0. **Kernel** is the sum of all kernels, **memory** the
sum of all copies, and **total** both together. The work that KMeans 3.1 does on the CPU is not
counted. KMeans ran with 64 clusters, and its 3.1 baseline is `kmeans_large`.

| A100, speedup range over all inputs | Kernel | Memory | Total |
|---|---|---|---|
| KMeans (14 inputs) | 0.40 to 3.23 | 1.16 to 32.9 | 0.45 to 3.44 |
| Huffman (17 inputs) | 0.25 to 0.85 | 1.01 to 2.75 | 0.73 to 1.94 |

* Rows marked `missing original` or `missing opt` have no speedup.
* The `enwik9` row of Huffman 4.0 shows 0 ms, which is not a valid measurement.

To make new results, see [profiling](../profiling/README.md).
