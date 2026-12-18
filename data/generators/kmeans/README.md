# KMeans point sets

Text files with one point per line: an ID (ignored by the benchmark) followed by the
features, separated by spaces.

In `data/datasets/kmeans/`: `kdd_cup` (the standard Rodinia input, 34 features), `100`
(100 points, 34 features) and `glove_10.txt` (10 word vectors, to test a converter).

## Random points

```bash
bash generate.sh 32 128 1024                    # 100K, 500K, 1M and 5M points per feature count
POINTS="10000 20000" bash generate.sh 64        # other point counts
```

Files are named `<points>_<features>.txt`. `./datagen 1000 34 -f` makes random floats in
[0, 1] instead of integers in [0, 255].

## Real datasets

Download the file, then convert it:

| Dataset | Command |
|---|---|
| SIFT1M, GIST1M (`.fvecs`) | `python3 convert_fvecs.py sift_base.fvecs sift.txt [max_vectors]` |
| GloVe | `python3 convert_glove.py glove.6B.50d.txt glove.txt [max_rows]` |
| Covertype | `python3 convert_covtype.py covtype.data covtype.txt [max_rows]` |
| HIGGS | `python3 convert_higgs.py HIGGS.csv higgs.txt [max_rows]` |
| US Census 1990 | `python3 convert_uscensus.py USCensus1990.data.txt uscensus.txt [max_rows]` |
