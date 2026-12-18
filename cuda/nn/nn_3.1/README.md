# NN 3.1

The original Rodinia nearest-neighbour search. It finds the hurricane records closest to one
latitude/longitude. The GPU computes the distances and the CPU picks the nearest ones.

## Build and run

```bash
make                # make TIMING=1 also prints transfer and kernel times
./run
```

`run` starts the program inside `data/datasets/nn`, because the file lists name their `.db` files
relative to that folder. By hand:

```bash
cd ../../../data/datasets/nn
../../../cuda/nn/nn_3.1/nn filelist.txt -r 5 -lat 30 -lng 90
```

```
filelist       text file that lists the .db files (required, first argument)
-r N           number of records to return        [default 10]
-lat X         latitude of the query              [default 0]
-lng X         longitude of the query             [default 0]
-h             help
```

File names in a list can have at most 63 characters. To make larger inputs, see
[data/generators/nn](../../../data/generators/nn/README.md).
