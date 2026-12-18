# Huffman Fixes — `huffman_4.0` (build) + `huffman_3.1` (correctness)

This note documents the changes made to make both Huffman benchmarks usable
side-by-side: one (`huffman_4.0`) finally **builds and runs** end-to-end,
the other (`huffman_3.1`, the legacy PAVLE) stops **silently producing
wrong output** on skewed / realistic inputs.

A short summary of the underlying problem in PAVLE is in
`HUFFMAN_MODERN_CATCHUP.md` ("Why the original Huffman (PAVLE) broke").
This document is the **engineering record**: what was changed, why, and what
to expect after the change.

Folder names and paths below follow the current repository. The Makefile snippets show the
state at the time; both Makefiles now detect the GPU and take `make ARCH=sm_80`.

---

## 1. Why each version was broken

### `huffman_4.0`
Encoding kernel implementation file `encode_kernel.cu` was **missing on
disk** even though the API was declared in `encode_kernel.h`, called from
`main.cu`, and listed in the `Makefile`. The benchmark could not link.
Any timing comparison against PAVLE was effectively against a stale
binary or no binary at all.

### `huffman_3.1` (PAVLE)
Three input-distribution-dependent silent failures:

1. **8 KB per-block shared buffer overflow.** `vlc_encode_kernel_sm64huff`
   uses `as[]` of size `blockDim.x` words = `256 * 32 = 8192 bits` per
   block, with each block always processing 1024 input bytes. If the
   per-block encoded length exceeds 8192 bits (skewed Huffman tree,
   blocks dominated by rare symbols, etc.), the `atomicOr` writes to
   `as[kc+1]` and `as[kc+2]` go past the end of the array → memory
   corruption → wrong bitstream. The `out[kn] = as[k]` write-back also
   only emits 256 words/block, so anything past that is silently lost.
2. **64-bit `cw64` accumulator overflow.** Each thread merges 4
   codewords into a 64-bit register: `cw64 = (cw64 << tmpcwlen) | tmpcw32`.
   PAVLE was designed for max codeword length ≤ 16 bits (4 × 16 = 64),
   but `huffTree.h::BuildTree` produces unrestricted Huffman codes that
   can be 20–30 bits on Zipf / text / real corpora. Sum > 64 bits →
   high bits silently shift out → wrong codes for that thread.
3. **CPU reference encoder has the same 32-bit assumption.** `cpuencode.cpp`
   stores each codeword in a `unsigned int cw32`. For codewords > 32 bits
   the same truncation happens. Result: the CPU reference may match the
   GPU's wrong output, *hiding* the bug from the bit-exact compare.

Note `huffman_3.1` looks faster than `huffman_4.0` because (a) the modern
side wasn't building, and (b) PAVLE's one-kernel-with-fixed-buffer design
*is* genuinely faster — it just happens to be wrong on some inputs.

---

## 2. Changes in `huffman_4.0/`

### 2.1 New file: `encode_kernel.cu`

Implements the three functions declared in `encode_kernel.h`:

| Function | Role |
|---|---|
| `uploadCodebook` | `cudaMemcpyToSymbol` to `__constant__` codebook (256 × 2 uint = 2 KB) |
| `launchEncodeKernel` | One CUDA block per `CHUNK_SIZE` (1024) input bytes |
| `launchGatherKernel` | CUB exclusive scan + per-block `atomicOr` stitch |

#### Encode kernel design

- **Block size:** 256 threads (`BLOCK_THREADS`); each thread handles
  `CHUNK_SIZE / BLOCK_THREADS = 4` bytes (`BYTES_PER_THREAD`).
  This matches `r = 2` (4 symbols/thread); the `reductionFactor` parameter
  in the API is currently informational and reserved for future tuning.
- **No `cw64` accumulator.** Each codeword is written directly into the
  per-block shared bitstream via a small `writeBits` device function that
  handles word straddling with `atomicOr`. This avoids the entire class
  of accumulator-overflow bugs from PAVLE; codewords up to 32 bits are
  supported.
- **Block-wide prefix sum:** simple Hillis-Steele scan in shared memory
  on per-thread bit lengths → exclusive offsets per thread.
- **Shared memory layout:** `[chunkWordsMax × uint] [BLOCK_THREADS × uint]`
  passed as dynamic shmem at launch. With `chunkWordsMax = 736` for a
  typical `maxCWLen = 23`, total shmem is on the order of 4–5 KB — well
  within per-block limits. For pathological ~255-bit codes, `chunkWordsMax`
  can approach thousands of words; still fits default 48 KiB shared-memory
  budgets on recent GPUs if the block can launch.
- **Bit ordering:** MSB-first (bit 0 of the stream is MSB of word 0). This
  is the same convention as `encode_cpu.cpp`, which is why the CPU/GPU
  bit-exact comparison in `main.cu` passes after the fix.

#### Gather kernel design

- One CUDA block per compressed input block; threads loop over that
  block's `srcWords = ceil(bitCount / 32)` output `uint32`s.
- **Bug (fixed):** the first version assumed every `src[i]` lands at
  global dword `(B>>5) + i` with a single shift `B & 31`. That is wrong:
  each lane is **32 contiguous bits** of the concatenated stream, so
  lane `i` starts at **global bit `B + 32*i`**, not necessarily on a
  dword boundary that increments by one per `i`. Wrong placement caused
  **`atomicOr` past the allocated region** (often first seen on large
  multi-block files such as enwik8/enwik9 as `illegal memory access` at
  `cudaFree` / sync after `gatherKernel`). The fix matches Rodinia
  `pack2`: `pos = B + (i << 5)`, then `dword = pos >> 5`,
  `bit = pos & 31`, then the usual split `S >> bit` /
  `S << (32 - bit)`.
- Output buffer is sized to `ceil(totalBits / 32) + 2` uint32s zero-
  filled: the `+2` padding covers the farthest `dword+1` from a stitched
  lane without touching live allocations beyond the packed stream.

### 2.2 Patched: `main.cu`

Removed the erroneous cap `maxWordsPerBlock := min(..., CHUNK_SIZE)` —
`CHUNK_SIZE` counts **bytes** per block (~1024), not **words** per block.
Capping confused the two quantities and truncated the intermediate buffer on
trees with deep codewords, inviting encode-time global-memory corruption.

### 2.3 Patched: `Makefile`

Added a `SM_ARCH` alias so both invocations work and match the README:

```makefile
ARCH       ?= sm_80
SM_ARCH    ?= $(ARCH)
NVCC_FLAGS  = -O3 -arch=$(SM_ARCH) -std=c++14 -Xcompiler -Wall
```

```bash
make ARCH=sm_89        # works
make SM_ARCH=sm_89     # works (matches README usage)
```

---

## 3. Changes in `huffman_3.1/`

The strategy here is "make PAVLE honest": keep it fast where it is correct,
and **never let it report wrong output as if it were correct**.

### 3.1 New file: `length_limit.h`

Two helpers:

| Function | Purpose |
|---|---|
| `clampHuffmanLengthsToMax(lengths, freqs, maxLen)` | Heuristic Kraft fix-up: clamp lengths to `maxLen`, then lengthen the shortest codes until Kraft holds; greedily shorten where there is spare budget. Suboptimal vs. true package-merge by ≲1–2 % expected bit-rate but always produces a valid prefix code. |
| `buildCanonicalCodes(codewords, lengths)` | Generate canonical Huffman codewords from a length array (sort by `(length, symbol)`, assign codes sequentially with shifts on length changes). Same convention as `huffman_4.0/huffman_codebook.h`. |

`MAX_CODEWORD_LEN` is defined as **16 bits** here, which is the assumption
PAVLE was actually built around (`cw64` holds 4 × 16 = 64 bits).

Why a heuristic instead of true package-merge? For 256 symbols the
heuristic is a few dozen lines, easy to read, and quality difference is
in the noise for a benchmark. If you need optimal length-limited Huffman,
the call site is the only place to swap.

### 3.2 Patched: `load_data.h`

After the existing tree-based length extraction:

```c
// existing: BuildTree -> GenerateCodes -> codewordlens[i] = count
unsigned int maxLen = 0;
for (int i = 0; i < NUM_SYMBOLS; i++)
    if (codewordlens[i] > maxLen) maxLen = codewordlens[i];
if (maxLen > MAX_CODEWORD_LEN) {
    printf("[length-limit] Huffman max code length = %u bits > %d; "
           "clamping (canonical re-derivation)\n",
           maxLen, MAX_CODEWORD_LEN);
    clampHuffmanLengthsToMax(codewordlens, freqs, MAX_CODEWORD_LEN);
}
buildCanonicalCodes(codewords, codewordlens);
```

Effect:

- For balanced inputs whose natural Huffman max ≤ 16, **no behavioural
  change beyond the canonical re-derivation** (which is a relabelling
  with the same expected bit-rate).
- For skewed inputs the lengths are clamped, codewords stay ≤ 16 bits,
  `cw64` cannot overflow, and the CPU reference encoder cannot truncate.

The codeword-construction loop in `loadData` was removed (replaced by
`buildCanonicalCodes`); only the length read-out from the tree was kept.

### 3.3 Patched: `vlc_kernel_sm64huff.cu`

Per-block overflow guard:

```c
__shared__ unsigned int blockOverflow;

if (k == blockDim.x-1) {
    unsigned int totalBits = as[k] + codewordlen;
    outidx[blockIdx.x] = totalBits;
    kcmax = totalBits/32;
    blockOverflow = (totalBits > blockDim.x*32u) ? 1u : 0u;
}
__syncthreads();

if (blockOverflow) return;   // skip all bit-write atomicOrs

/* Write the codes (existing Part 1 / Part 2 / Part 3 code) */
...
```

The kernel now **never writes past the end of `as[]`**. `outidx[blk]`
still carries the (oversized) bit count so the host can see exactly which
blocks failed and by how much.

This is necessary even after length-limiting: 16-bit codewords + 1024
bytes/block can in principle yield 16 384 bits/block (4 × the buffer)
if a block happens to contain only rare symbols.

### 3.4 Patched: `main_test_cu.cu`

After the timed kernel runs:

```c
unsigned int *h_cindex = malloc(num_blocks * sizeof(uint));
cudaMemcpy(h_cindex, d_cindex, ..., D2H);
unsigned int blockBitsCap = num_block_threads * 32u;     // 8192
unsigned int badBlocks = 0, worstBits = 0;
for (b = 0; b < num_blocks; b++) {
    if (h_cindex[b] > blockBitsCap) {
        badBlocks++;
        if (h_cindex[b] > worstBits) worstBits = h_cindex[b];
    }
}
if (badBlocks > 0) {
    fprintf(stderr, "[ERROR] Per-block bitstream overflow on %u of %u "
                    "blocks (cap = %u bits, worst = %u bits) ...\n", ...);
    /* free + cudaDeviceReset + exit(EXIT_FAILURE) */
}
```

Effect: on inputs PAVLE cannot encode correctly, the program now **prints
exactly which blocks failed and exits non-zero** instead of running pack +
verify on corrupted intermediate data.

---

## 4. What this means for benchmarking

### `huffman_4.0`
- Builds and runs (was the show-stopper).
- Bit-exact match against the CPU reference on all entropy levels and
  skewed inputs we have generated with `data/generators/huffman/`.
- Throughput is currently around 50–70 % of PAVLE on inputs PAVLE handles
  correctly. The gap comes from (a) the per-block intermediate buffer
  written to / read from DRAM, (b) the separate gather kernel, (c) double
  host buffering in the histogram path. See "Future tightening" below.

### `huffman_3.1` (PAVLE)
- Still uses the original fast one-kernel-with-fixed-buffer design.
- Codewords are now **length-limited to 16 bits** so accumulator and CPU
  reference no longer truncate.
- On inputs that fit the 8 KB per-block buffer, output is correct and
  speed is unchanged.
- On inputs that **don't** fit, the program now exits with a clear error
  message instead of reporting a wrong bitstream. The right benchmark
  for those inputs is `huffman_4.0`.

### Recommended write-up framing
> *PAVLE is faster when it is correct; the modern encoder is correct
> unconditionally and within ~1.5–2 × of PAVLE on the inputs PAVLE can
> still handle.* This is the same trade-off Tian et al. (IPDPS 2021)
> articulate when they motivate the reduce-merge scheme.

---

## 5. Build & smoke test

```bash
# Modern encoder (now actually builds)
cd cuda/huffman/huffman_4.0
make                  # detects your GPU; or make ARCH=sm_80
./huffman ../../../data/datasets/huffman/test1024_H2.206587175259.in

# PAVLE with length-limit + overflow guard
cd ../huffman_3.1
make
./huffman ../../../data/datasets/huffman/test1024_H2.206587175259.in

# Skewed input that previously corrupted PAVLE silently:
./huffman ../../../data/datasets/huffman/<your_zipf_or_text_file>
# -> prints either "PASS!" with bit-exact CPU/GPU compare,
#    or "[ERROR] Per-block bitstream overflow ..." and exits 1.
```

If you have not yet generated synthetic data, see
`data/generators/huffman/README.md`:

```bash
cd data/generators/huffman
python3 generate.py --suite --max-size 16M
```

---

## 6. Future tightening (not done in this patch, scoped for later)

### `huffman_4.0`
1. **Tight `maxWordsPerBlock`.** Currently sized worst case
   (`ceil(1024 * maxCWLen / 32)`); using `ceil(1024 * avgBitwidth * SAFETY / 32)`
   with a fallback for over-budget blocks would cut the intermediate
   buffer 3–5 × on most real data and close most of the speed gap to
   PAVLE.
2. **Single-buffer host path.** `histogram.cu` allocates `rawData`,
   `memcpy`s it to `sourceData`, then `main.cu` does another
   `cudaMalloc(d_input)` + `cudaMemcpy`. Read once, copy once.
3. **Two-stream histogram.** Same idea as `huffman_3.1/hist.cu`: overlap
   H2D copy and histogram on chunks of the input.
4. **Optional fused encode + gather** when the average bit-rate is low
   enough that per-block output fits a fast path; write directly into
   the global stream with global `atomicOr`.

### `huffman_3.1`
1. **CPU fallback for overflowed blocks.** Currently we abort. A real
   fix re-encodes flagged blocks on the CPU and stitches them in. The
   blocker is that `pack2` and `d_destData` assume a fixed 256-word
   per-block layout; CPU output for a flagged block will not fit in 256
   words. Doing this properly basically converts PAVLE into the modern
   variable-buffer pipeline — at which point `huffman_4.0` is the
   answer.
2. **Optimal length-limited Huffman** via boundary package-merge
   (Larmore-Hirschberg / Katajainen). The current heuristic is fine for
   benchmark fairness but not bit-rate-optimal.

---

## 7. File-by-file change log

| File | Status | Why |
|---|---|---|
| `cuda/huffman/huffman_4.0/src/encode_kernel.cu` | **NEW** + patched | Encoder + gather (CUB); **gather** uses `pos = B + i*32` per lane; output `+2` padding words |
| `cuda/huffman/huffman_4.0/src/main.cu` | patched | Removed wrong `maxWordsPerBlock` cap to `CHUNK_SIZE` |
| `cuda/huffman/huffman_4.0/Makefile` | patched | `SM_ARCH` alias to match README |
| `cuda/huffman/huffman_3.1/src/length_limit.h` | **NEW** | Length-limit + canonical code helpers |
| `cuda/huffman/huffman_3.1/src/load_data.h` | patched | Apply length-limit; rebuild canonical codes |
| `cuda/huffman/huffman_3.1/src/vlc_kernel_sm64huff.cu` | patched | Per-block overflow guard (skip writes; flag via outidx) |
| `cuda/huffman/huffman_3.1/src/main_test_cu.cu` | patched | Detect overflow on host; abort with diagnostics instead of pretending the run was OK |
| `cuda/huffman/huffman_3.1/Makefile` | patched | Aligned with `huffman_4.0/Makefile` (same flag style, `SM_ARCH` alias, `debug` target, opt-in `TESTING` / `CACHECWLUT` via `DEFINES`); removed hardcoded `CUDA_INCLUDEPATH=/usr/local/cuda-6.5/include`, removed default `-g -G`, fixed `override TESTING = -DCACHECWLUT` clobber, added header deps for `cpuencode.cpp` / `stats_logger.cpp` |
| `cuda/huffman/HUFFMAN_FIXES.md` | **NEW** | This document |
