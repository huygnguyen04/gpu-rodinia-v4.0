# Nearest-neighbour data

## Hurricane records (NN 3.1)

`data/datasets/nn/filelist.txt` lists four small files, `cane4_0.db` to `cane4_3.db`. The
names in a list are relative to the folder that holds it, so run `nn` from that folder
(`cuda/nn/nn_3.1/run` does this).

```bash
bash generate.sh 1024k 8192k     # cane1024k_4_0.db ... and list1024k_4.txt
```

Each record is one line:

```
YYYY MM DD HH NN NAME       LAT   LON  SPD  PRS
1992  3 22  0  7 ALBERTO    66.5  79.2  129  899
```

## Vectors (NN 4.0)

NN 4.0 reads `.fvecs` files: for each vector, its length as a 32-bit integer and then that
many 32-bit floats. SIFT1M and GIST1M are available in this format at
http://corpus-texmex.irisa.fr/. NN 4.0 can also make random vectors itself.

To run both versions on the same points, convert a hurricane list:

```bash
cd data/datasets/nn
python3 ../../generators/nn/convert_filelist_to_fvecs.py filelist.txt --lat 30 --lng 90
```

This writes `filelist.fvecs`, `filelist_query.fvecs` and `filelist_map.tsv`, the names that
`profiling/profile.sh` and `profiling/validate/compare_nn.py` look for.

| Script | Purpose |
|---|---|
| `convert_filelist_to_fvecs.py` | Hurricane list to `.fvecs` |
| `check_fvecs.py` | Check that a `.fvecs` file still matches its list |
| `crop_fvecs.py` | Keep the first N vectors of a `.fvecs` file |
