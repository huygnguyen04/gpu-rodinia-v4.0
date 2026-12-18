# Data

```
data/
  generators/<benchmark>/    scripts that make inputs (start with generate.sh)
  datasets/<benchmark>/      the inputs themselves
```

Small inputs come with the repository. To make more, run the benchmark's `generate.sh` from
any folder; it builds what it needs and writes to `data/datasets/<benchmark>/`:

```bash
bash data/generators/bfs/random/generate.sh 64k 1M     # random graphs
bash data/generators/kmeans/generate.sh 32 128         # point sets with 32 and 128 features
bash data/generators/hotspot/generate.sh 2048 4096     # 2048x2048 and 4096x4096 grids
```

The generators need `g++`, `make` and Python 3. Large ready-made datasets are on
[Box](https://virginia.app.box.com/s/gvyjdq8qt9ei0ojyd3itokngq7pr2al2/folder/360365743023).

| Benchmark | Included | Generator |
|---|---|---|
| bfs | none, graphs are too large for git | [random, RMAT and real graphs](generators/bfs/README.md) |
| kmeans | `kdd_cup` (34 features), `100` | [random points, converters for SIFT, GloVe, HIGGS ...](generators/kmeans/README.md) |
| huffman | 1 MB test file | [18 byte distributions, 1 KB to 256 MB](generators/huffman/README.md) |
| nn | 4 hurricane files | [hurricane records, conversion to vectors](generators/nn/README.md) |
| hotspot | 64, 128, 320, 512 grids | [any multiple of 64](generators/hotspot/README.md) |
| b+tree | 1K, 1M | [sequential keys](generators/b+tree/README.md) |
| cfd | 97K, 100K, 193K, 0.2M meshes | [synthetic meshes](generators/cfd/README.md) |
| dwt2d | 4 to 128, `rgb.bmp` | [checkerboard images](generators/dwt2d/README.md) |
| gaussian | 3, 4, 16, 208, 1024 | [random systems](generators/gaussian/README.md) |
| hotspot3D | 64x8, 512x2, 512x4, 512x8 | [larger grids, more layers](generators/hotspot3D/README.md) |
| hybridsort | 100, 500000 values | [random floats](generators/hybridsort/README.md) |
| lud | 64, 128, 256 | [random matrices with known factors](generators/lud/README.md) |
| mummergpu | reference genome, 25-base reads | [reads sampled from a reference](generators/mummergpu/README.md) |
| myocyte, srad | all inputs | none |
| heartwall, leukocyte | none, download the videos from Box | none |

Git ignores new files in `datasets/`, so generated data is never committed by accident. To
publish a small input, add its name to [`datasets/.gitignore`](datasets/.gitignore).
