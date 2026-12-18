# Huffman 4.0

A modernized GPU-accelerated Huffman encoder for the Rodinia benchmark suite,
implementing the **reduce-merge-shuffle** encoding scheme from Tian et al.
(IPDPS 2021). This replaces the legacy PAVLE encoder with a design that:

- Handles **all entropy levels** (H=1 through H=8) without shared-memory overflow
- Uses **constant-memory codebook** caching instead of shared-memory atomics
- Produces **coalesced memory writes** via typed-word merging
- Employs **CUB** for efficient prefix scan (replacing hand-rolled scan kernels)
- Uses **canonical Huffman codes** (standard in DEFLATE, JPEG, etc.)
- Always **verifies** GPU output against a CPU reference encoder

## Pipeline

```
Input bytes
  -> GPU histogram (256-bin byte frequency)
  -> CPU canonical Huffman codebook (tree + canonical code generation)
  -> GPU reduce-merge encoding (per-block dense bitstreams)
  -> GPU gather (CUB prefix sum + bit-packing into final output)
  -> Verify against CPU serial encoder
```

## Algorithm Overview

### Reduce-Merge Phase (per CUDA block)
Each thread is assigned `2^r` input bytes, where `r` (the reduction factor)
is computed from the average codeword bitwidth. The thread looks up each
byte's codeword and concatenates them into a 64-bit accumulator via
bit-shifting. After this phase, each thread holds a merged codeword of
roughly 16-32 bits.

### Shuffle-Merge / Packing Phase (per CUDA block)
The merged codewords from all threads in the block are bit-packed into a
dense bitstream in shared memory. The packed output is copied to global
memory with coalesced writes.

### Gather Phase (global)
A CUB exclusive prefix sum over per-block bit counts produces global bit
offsets. A gather kernel stitches all per-block bitstreams into a single
contiguous output buffer.

## Requirements

- CUDA Toolkit 11.0+ (CUB is included)
- GPU with compute capability >= 7.0 (Volta or newer recommended)
- C++14 compiler for host code

## Build

```bash
make                    # detects the GPU
make ARCH=sm_80         # or name the architecture
make DEBUG=1            # debug build
```

## Usage

```bash
./run                   # the 1 MB test file
./huffman <input_file>
```

The input is any raw binary file. It is read as bytes and encoded per-byte
with Huffman coding. File sizes are truncated to the nearest multiple of
1024 bytes (the chunk size).

### Examples

```bash
# Make test data: 18 distributions, files up to 1 MB (leave out --small for up to 256 MB)
bash ../../../data/generators/huffman/generate.sh --small
./run ../../../data/datasets/huffman/entropy_H5_1M.in
./run ../../../data/datasets/huffman/zipf_1M.in
```

## Output

```
---------------------------------------------------
Modern GPU Huffman Encoder (Reduce-Merge-Shuffle)
---------------------------------------------------
Input: test_1M_H5.0.bin (1048576 bytes, using 1048576 bytes, 1024 blocks)
Entropy: 5.0012 bits/symbol
Avg codeword length: 5.0124 bits
Max codeword length: 18 bits
Reduction factor r: 2 (merging 4 symbols/thread)
Shuffle factor s: 8

CPU Encode: 12.345 ms, 5253120 bits (656640 bytes, ratio 1.60:1)
GPU Encode: 0.234 ms (4.48 GB/s), 5253120 bits (656640 bytes, ratio 1.60:1)
GPU Gather: 0.089 ms

--- Verification ---
PASSED: GPU output matches CPU reference.

--- Timing Summary ---
  Histogram:  0.456 ms
  Codebook:   0.023 ms
  GPU Encode: 0.234 ms (4.48 GB/s)
  GPU Gather: 0.089 ms
  CPU Encode: 12.345 ms (reference)
  Total GPU:  0.802 ms
```

## Files in `src/`

| File | Purpose |
|------|---------|
| `main.cu` | Entry point, pipeline orchestration, verification |
| `encode_kernel.cu/.h` | GPU reduce-merge-shuffle encoder + gather kernels |
| `encode_cpu.cpp/.h` | Serial CPU reference encoder for verification |
| `histogram.cu/.h` | GPU 256-bin byte histogram |
| `huffman_codebook.h` | CPU Huffman tree + canonical code generation |
| `cuda_utils.h` | CUDA error checking macros |
| `parameters.h` | Compile-time constants (chunk size, symbol count) |

## Compile-time parameters (`src/parameters.h`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `NUM_SYMBOLS` | 256 | Fixed byte alphabet size |
| `CHUNK_MAGNITUDE` | 10 | log2(chunk size); each block processes 2^10 = 1024 bytes |
| `NUM_TIMING_RUNS` | 10 | GPU kernel timing iterations |

## Key Differences from Legacy PAVLE Encoder

| Aspect | PAVLE (legacy) | This implementation |
|--------|---------------|---------------------|
| Encoding scheme | Prefix-sum + atomicOr in shared memory | Reduce-merge-shuffle into typed words |
| Shared memory overflow | Fails when encoded bits/block > 8192 | No fixed buffer limit |
| Codeword length limit | Max 16 bits (by design) | Arbitrary (up to 32-bit words with 64-bit accumulator) |
| Codebook caching | Optional shared memory (`CACHECWLUT`) | Constant memory (always cached) |
| Output packing | atomicOr contention on shared mem | Sequential bit-pack per block (no contention) |
| Prefix scan | 500-line hand-rolled scan kernels | CUB DeviceScan (ships with CUDA) |
| Verification | Conditional (`#ifdef TESTING`) | Always on |
| CUDA APIs | Legacy (`CUDA_SAFE_CALL`, `cudaThreadSynchronize`) | Modern (`cudaDeviceSynchronize`, CUB) |

More background: [notes](../../../docs/huffman/HUFFMAN_MODERN_CATCHUP.md),
[fixes](../../../docs/huffman/HUFFMAN_FIXES.md), [measurements](../../../results/README.md).

## References

1. J. Tian, C. Rivera, S. Di, J. Chen, X. Liang, D. Tao, and F. Cappello,
   "Revisiting Huffman Coding: Toward Extreme Performance on Modern GPU
   Architectures," in *Proc. IPDPS*, 2021.
   DOI: [10.1109/IPDPS49936.2021.00097](https://doi.org/10.1109/IPDPS49936.2021.00097)

2. M. Shah, X. Yu, S. Di, M. Becchi, and F. Cappello, "Lightweight Huffman
   Coding for Efficient GPU Compression," in *Proc. ICS*, 2023.
   DOI: [10.1145/3577193.3593736](https://doi.org/10.1145/3577193.3593736)

3. D. Yamamoto et al., "Huffman Coding with Gap Arrays for GPU
   Acceleration," in *Proc. ICPP*, 2020.

4. A. Balevic, "Parallel Variable-Length Encoding on GPGPUs," in *Proc.
   HPC&S*, 2009. (Original PAVLE implementation)

## License

MIT License (following the original PAVLE license).
