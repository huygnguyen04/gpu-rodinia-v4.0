# LUD matrices

`<n>.dat` holds the size n on the first line and then the n x n matrix A, as text. The
generator also writes the exact factors, `l-<n>.dat` and `u-<n>.dat` (A = L x U, with ones on
the diagonal of L). The 64, 128 and 256 matrices are in `data/datasets/lud/`.

```bash
bash generate.sh 512 1024 2048
```

All three files together take about 15 n^2 bytes, so roughly 60 MB for n = 2048.
