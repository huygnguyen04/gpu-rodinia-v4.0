# HotSpot3D grids

Each input is a pair of text files, `temp_<n>x<layers>` and `power_<n>x<layers>`, with one
value per line. Value `(row, column, layer)` is on line `row*n + column + layer*n*n`.
The 64x8, 512x2, 512x4 and 512x8 grids are in `data/datasets/hotspot3D/`.

```bash
bash generate.sh 256x8 1024x8       # n must be a multiple of 64
```

`hotspot3D_generator` (built with `make`) has three modes:

| Mode | Arguments | Effect |
|---|---|---|
| `2d-to-3d` | n, layers, temp in, power in, temp out, power out | Stack a 2-D HotSpot grid into layers |
| `expand-grid` | n, layers, multiplier, temp in, power in, temp out, power out | Enlarge each layer |
| `change-layers` | n, layers in, layers out, temp in, power in, temp out, power out | Change the number of layers |

Add `--quiet` for less output.
