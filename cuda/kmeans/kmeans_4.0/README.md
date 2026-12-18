# KMeans 4.0

A KMeans that stays on the GPU: assignment, centroid update and division all run there. The
kernels follow M. Krulis and M. Kratochvil, "Detailed Analysis and Optimization of CUDA K-means
Algorithm," ICPP 2020.

## Build and run

```bash
make
./run                                          # kdd_cup, 5 clusters
./run /path/to/points.txt -m 64 -n 64          # 64 clusters
```

Options and input files are the same as for [KMeans 3.1](../kmeans_3.1/README.md#options).

## What changed from 3.1

* **Register caching.** A thread computes the distance to several centres at once, so it loads
  each feature once per group of centres.
* **Centres in shared or constant memory**, whatever fits the problem size.
* **Centroid update on the GPU** with atomics, so the labels stay on the GPU until the end.
* **Fused kernel.** Assignment and update read the points only once per iteration.
* **No limit on features or clusters** other than memory.

## Build options

| Option | Effect |
|---|---|
| `make separate=1` | Separate assignment and update kernels, to profile each step |
| `make rclusters=32` | Centres handled per pass (default 16) |
| `make blocksize=512` | Threads per block in the assignment kernels |
| `make blocksize_update=512` | Threads per block in the update kernels |
| `make dbg=1` | Debug build |

Run `make clean` before you change an option.

To check the clustering against 3.1, save the output of both programs and run
[compare_kmeans.py](../../../profiling/validate/compare_kmeans.py).
Measurements are in [results/kmeans](../../../results/README.md).
