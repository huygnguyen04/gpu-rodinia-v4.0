# KMeans 3.1

The original Rodinia KMeans. The GPU assigns points to clusters and the CPU computes the new
cluster centres.

## Build and run

```bash
make
./run                                                      # kdd_cup, 5 clusters
EXE=kmeans_large ./run /path/to/points.txt -m 64 -n 64     # wide data or more clusters
```

`make` builds two programs from the same algorithm:

| Program | Limits | Use |
|---|---|---|
| `kmeans` | 34 features, 32 clusters, rows up to 1 KB of text | The unchanged benchmark |
| `kmeans_large` | Rows up to 64 KB of text, any number of features and clusters | Baseline to compare with [KMeans 4.0](../kmeans_4.0/README.md) |

## Options

```
-i file        data to cluster (required)
-m max         largest number of clusters to try     [default 5]
-n min         smallest number of clusters to try    [default 5]
-t count       stop when at most this many points
               change cluster in an iteration        [default 0.001]
-l nloops      repetitions per number of clusters    [default 1]
-b             the input file is binary
-r             compute the RMSE                      [default off]
-o             print the cluster centres             [default off]
```

With the default `-t`, the program stops when no point moves any more, or after 500 iterations.

The input format and generators are described in
[data/generators/kmeans](../../../data/generators/kmeans/README.md).
