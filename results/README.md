# Results

```
results/
  nsys_summary.csv        KMeans and Huffman times measured with Nsight Systems (A100)
  <benchmark>/nsys/       timing plots
  <benchmark>/ncu/        hardware counters measured with Nsight Compute (H100), tables and plots
  <benchmark>/raw/        raw profiles made by profiling/profile.sh (not in git)
```

In the files, `original` is version 3.1 and `opt` is version 4.0. KMeans ran with 64 clusters; its
3.1 baseline is `kmeans_large`.

* **Speedup** is the time of 3.1 divided by the time of 4.0, so a value below 1 means that 4.0 is
  slower.
* **Kernel** is the sum of all kernels, **mem** the sum of all copies, **total** both together.

| A100, speedup range over all inputs | Kernel | Memory | Total |
|---|---|---|---|
| KMeans (14 inputs) | 0.40 to 3.23 | 1.16 to 32.9 | 0.45 to 3.44 |
| Huffman (17 inputs) | 0.25 to 0.85 | 1.01 to 2.75 | 0.73 to 1.94 |

KMeans 4.0 is faster on the 1024-feature inputs and on three of the four real datasets, about equal
on most 128-feature inputs, and slower on the 32-feature ones. The Huffman 4.0 kernels are slower
than 3.1, so any gain comes from shorter copy times. In return, 4.0 also encodes inputs on which 3.1
stops with an error.

## Gaps in the data

* Rows marked `missing original` or `missing opt` in `nsys_summary.csv` have no speedup.
* The `enwik9` row of Huffman 4.0 shows 0 ms, which is not a valid measurement.
* BFS measurements are in the [BFS report](../docs/bfs/Rodinia_v4_0_BFS_Report.pdf). KNN and
  HotSpot results are not here yet.

To make new results, see [profiling](../profiling/README.md).
