# Huffman 3.1

The original Rodinia Huffman encoder (PAVLE, A. Balevic 2009), with a CPU encoder to compare with.

Two fixes were added: codewords are limited to 16 bits, and the program stops with an error when a
block does not fit its fixed 8192-bit buffer. Before, such inputs gave a wrong result without a
warning. [Huffman 4.0](../huffman_4.0/README.md) has no such limit.
Details: [HUFFMAN_FIXES.md](../../../docs/huffman/HUFFMAN_FIXES.md).

### Key files (in `src/`)
- `main_test_cu.cu`: entry point, timing, and end-to-end pipeline
- `vlc_kernel_sm64huff.cu`: GPU VLC encoder kernel
- `scan.cu`, `pack_kernels.cu`: prefix-sum and packing helpers (used in testing/validation)
- `cpuencode.cpp/.h`: CPU reference encoder
- `huffTree.h`, `hist.cu`, `load_data.h`: build codebook from input (GPU histogram + CPU tree)

### Build
```bash
make
```
Useful options:
- `make TESTING=1`: also check the GPU output against the CPU, bit for bit
- `make CACHECWLUT=1`: cache the codeword table in shared memory
- `make DEBUG=1`: debug build

Run `make clean` before you change an option.

### Usage
```bash
./run                   # the 1 MB test file
./huffman <input_file>
```
Note: An input file is required. The file is read as raw bytes. Internally, encoding operates on 32-bit words and processes 4 byte-symbols per word; non-multiple-of-4 sizes are truncated to the largest multiple of 4.

### What it does
1) Reads input and builds a 256-symbol Huffman codebook: GPU histogram (`hist.cu`) → CPU tree (`huffTree.h`).
2) Runs CPU encoder for reference and reports encoded byte size/time.
3) Runs GPU encoder and reports time. With `TESTING`, performs prefix-sum/packing and verifies GPU vs CPU output.

### Compile-time flags (see `parameters.h` and `Makefile`)
- `TESTING`: enables extra buffers, packing, and verification
- `CACHECWLUT`: cache codeword LUT in shared memory (affects shared memory size)
- `DPT`: data dwords per thread (default 4)
- `NUM_SYMBOLS`: fixed at 256

### Output
- Console timing for CPU/GPU and encoded size
- With `TESTING`, verification results (and optional debug prints if enabled)
- Stats logs may be emitted via `stats_logger` as text files in the CWD
