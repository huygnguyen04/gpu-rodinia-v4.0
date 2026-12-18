# HotSpot 4.0

Two modern versions of the HotSpot stencil. Both take the same arguments and write the same output
format as [HotSpot 3.1](../hotspot_3.1/README.md).

| Program | Source | What it is |
|---|---|---|
| `hotspot` | `src/hotspot_modern_v2.cu` | **v2**, the main version: 4 or 8 time steps per launch, unrolled at compile time (AN5D and EBISU style), with an optional persistent kernel |
| `hotspot_v1` | `src/hotspot_modern.cu` | **v1**: the Rodinia kernel rewritten with 32x32 tiles, double buffers in shared memory and asynchronous copies |

The design and the papers behind it: [notes](../../../docs/hotspot/MODERNIZATION_NOTES.md),
[literature](../../../docs/hotspot/LITERATURE.md).

## Build and run

```bash
make                                # both programs; make hotspot or make hotspot_v1 for one
./run                               # v2, 512x512 grid, 2 steps
./run 512 2 100 --depth=8           # grid, pyramid height, steps, then any option below
EXE=hotspot_v1 ./run 512 2 100      # v1
```

Or directly:

```bash
./hotspot <grid_size> <pyramid_height> <steps> <temp_file> <power_file> <output_file> [options]
```

v2 reads `pyramid_height` but ignores it; `--depth` sets the number of steps per launch.

| Option | Effect | Programs |
|---|---|---|
| `--depth=4` or `8` | Time steps per kernel launch (default 4) | `hotspot` |
| `--persistent` | One launch for the whole run, synchronized on the GPU | `hotspot` |
| `--cpu-verify` | Compare with a CPU reference and print the RMSE | both |
| `--repeat=N` | Run N times and report the best time | both |
| `--json` | Print the timings as one line of JSON | both |

Both print the transfer times, kernel time, end-to-end time and derived rates (cells per second,
GFLOP/s, effective bandwidth).

Larger grids: `bash data/generators/hotspot/generate.sh 2048 4096 8192`.

## Compare with 3.1

```bash
make -C ../hotspot_3.1
../hotspot_3.1/run 512 2 100 && mv output_512.out output_512_3.1.out
./run 512 2 100
python3 ../../../profiling/validate/compare_hotspot.py output_512_3.1.out output_512.out
```

To time every version over many grid sizes, use
[profiling/hotspot_sweep.sh](../../../profiling/README.md).

## Build options

| Option | Effect |
|---|---|
| `make BLOCK=32` | Tile size of v1 (even, at least 4) |
| `make HMV2_B=32` | Tile size of v2 |
| `make NCU=1` | Line information for the source view of Nsight Compute |
| `make VERBOSE=1` | Print the registers and memory each kernel uses |
| `make DEBUG=1` | Debug build |
