# HotSpot grids

Each input is a pair of text files, `temp_<n>` (°C) and `power_<n>` (W), with one value per
line for an n x n grid in row-major order. The 64, 128, 320 and 512 grids are in
`data/datasets/hotspot/`.

```bash
bash generate.sh 1024 2048 4096     # any multiples of 64
```

The script enlarges the 64x64 grid by repeating its cells. To start from another grid or to
check a file, use the generator itself:

```bash
make
cd ../../datasets/hotspot
../../generators/hotspot/hotspot_generator 512 3 temp_512 power_512 temp_1536 power_1536
../../generators/hotspot/hotspot_generator 512 3 temp_512 power_512 temp_1536 power_1536 --verify-only
```

Arguments: input size, multiplier, temperature in, power in, temperature out, power out.
Options: `--quiet`, `--no-verify`, `--verify-only`.
