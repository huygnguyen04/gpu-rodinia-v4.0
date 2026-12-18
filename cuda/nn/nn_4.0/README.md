# NN 4.0

An exact k-nearest-neighbour search on dense `float` vectors. It answers many queries at once and
does both the distances and the selection on the GPU.

## Build and run

```bash
make                                                             # needs cuBLAS (part of the toolkit)
./run                                                            # 100K random vectors, 1K queries
./nn -n 1000000 -m 1000 -d 128 -k 10 --quiet                     # other sizes
./nn --db sift_base.fvecs --query sift_query.fvecs -k 100        # real data (SIFT1M, GIST1M, ...)
```

| Option | Meaning | Default |
|---|---|---|
| `-n N` | Database vectors (random data) | 100000 |
| `-m M` | Queries | 1000 |
| `-d D` | Dimensions | 128 |
| `-k K` | Neighbours per query, up to 512 | 10 |
| `--db`, `--query` | Read `.fvecs` files instead of making random data | |
| `--method gemm` or `streaming` | How distances are computed | `gemm` |
| `--tile T` | Database vectors per tile | 16384 |
| `--validate` | Compare with a CPU reference | off |
| `--timing` | Time every kernel (adds synchronization) | off |
| `--tf32` | Let cuBLAS use TF32 Tensor Cores | off |
| `--seed S` | Random seed | 42 |
| `--quiet` | Do not print the neighbours | off |

`.fvecs` is the format of the TEXMEX datasets: for each vector, its length as a 32-bit integer and
then the values as 32-bit floats. To run [NN 3.1](../nn_3.1/README.md) and 4.0 on the same points,
convert the hurricane records as described in
[data/generators/nn](../../../data/generators/nn/README.md).

## How it works

The squared distance is split as `|q|^2 + |x|^2 - 2 q.x`, so the expensive part is a matrix product.

1. Compute the norms of all queries and database vectors.
2. Send the database to the GPU tile by tile. One tile is uploaded while the previous one is
   processed, so the database can be larger than GPU memory.
3. For each tile, cuBLAS computes `-2 Q X^T`. One kernel then adds the norms and merges the tile
   into the current top k of each query, with a bitonic sort in shared memory.

`--method streaming` computes each distance directly, without cuBLAS. It is limited by
memory bandwidth, which makes it a useful contrast to the compute-bound matrix product.

## What changed from 3.1

| 3.1 | 4.0 |
|---|---|
| 2-D latitude/longitude records | Vectors of any dimension |
| One query | Batches of queries |
| Distance per record | Matrix product with cuBLAS |
| Selection sort on the CPU | Top k on the GPU |
| Blocking copies from normal memory | Overlapped copies from pinned memory |

## Precision

Subtracting large, nearly equal numbers loses digits, so the `gemm` method is less exact for
vectors that almost coincide. `--validate` allows a difference of 1e-3 for this reason. Use
`--method streaming` for plain FP32 distances. With `--tf32`, report recall@k, since neighbours at
almost the same distance can change places.

## References

* J. Johnson, M. Douze, H. Jegou, "Billion-scale similarity search with GPUs," arXiv:1702.08734, 2017.
* S. Li, N. Amenta, "Brute-Force k-Nearest Neighbors Search on the GPU," SISAP 2015.
* RAPIDS cuVS, brute-force kNN and select_k: https://docs.rapids.ai/api/cuvs/stable/
