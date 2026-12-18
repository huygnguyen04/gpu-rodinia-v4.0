# HotSpot 3.1

The original Rodinia thermal simulation. It computes how the temperature of a chip develops on a
2-D grid, from a starting temperature and the power used in each cell. Each kernel launch advances
several time steps at once (the pyramid height).

## Build and run

```bash
make
./run                     # 512x512 grid, pyramid height 2, 2 steps
./run 320 2 100           # grid size, pyramid height, steps
```

Or directly:

```bash
./hotspot <grid_size> <pyramid_height> <steps> <temp_file> <power_file> <output_file>
```

The 64, 128, 320 and 512 grids come with the repository. Make larger ones with
`bash data/generators/hotspot/generate.sh 2048 4096`
([details](../../../data/generators/hotspot/README.md)).

The output file holds one `<index> <temperature>` pair per line, row by row.

## Block size

The kernel uses blocks of 16 x 16 threads. To try another size:

```bash
make clean
make KERNEL_DIM="-DRD_WG_SIZE_0=32"
```
