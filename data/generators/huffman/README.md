# Huffman Benchmark Data

Generator for the Rodinia **Huffman coding** benchmark.

## Quick Start

```bash
# Generate a small test suite (files up to 1 MB, takes ~30 s)
bash generate.sh --small

# Generate the full suite (up to 256 MB files)
bash generate.sh
```

All files land in `data/datasets/huffman/`. `OUT=/big/disk bash generate.sh` writes them elsewhere.

## Generator CLI

`generate.py` is a self-contained Python 3 script (no external deps) that can
produce individual files or the full automated suite.

```bash
# Full suite, capped at 16 MB per file
python3 generate.py --suite --max-size 16M

# Single file: Zipf distribution, 8 MB
python3 generate.py --type zipf --size 8M -o zipf_8M.in

# Single file: controlled entropy at 3.5 bits/symbol, 4 MB
python3 generate.py --type entropy --entropy 3.5 --size 4M

# List all distribution types
python3 generate.py --list
```

### Distribution Types

| Type | Entropy | Description |
|------|---------|-------------|
| `uniform` | ~8.0 | Uniform random (worst case, incompressible) |
| `entropy` | 0.5--8.0 | Geometric dist tuned to a target entropy |
| `constant` | 0.0 | Single repeated byte (edge case) |
| `two_symbol` | ~0.5 | Two symbols, 90/10 split |
| `two_symbol_eq` | 1.0 | Two symbols, 50/50 |
| `spike` | ~4.7 | One symbol at 50%, rest uniform |
| `spike_extreme` | ~0.6 | One symbol at 95% |
| `zipf` | ~4.0 | Zipf power-law (alpha=1.5) |
| `zipf_steep` | ~2.1 | Zipf power-law (alpha=3.0) |
| `text` | ~4.4 | Synthetic English text |
| `binary_mix` | ~5.5 | Alternating structured/random 1 KB blocks |
| `repetitive` | ~4.1 | Short repeating pattern |
| `sawtooth` | 8.0 | Ascending cycle mod 256 |
| `sawtooth_16` | 4.0 | Ascending cycle mod 16 |
| `blocks_mixed` | ~4.5 | Blocks alternate H~1 and H~8 |
| `ascending` | 8.0 | Sequential bytes 0..255 repeating |
| `clustered` | ~5.0 | 8 Gaussian clusters |
| `clustered_few` | ~3.0 | 3 Gaussian clusters |

### Size Tiers (Suite Mode)

| Tier | Sizes generated | Typical time | Disk |
|------|-----------------|-------------|------|
| `--small` | 1K -- 1M | ~30 s | ~80 MB |
| `--medium` | 1K -- 16M | ~2 min | ~1.5 GB |
| `--large` (default) | 1K -- 256M | ~10 min | ~8 GB |

## File Naming Convention

**Suite files** follow the pattern `<type>_<size>.in`:

```
uniform_1M.in          # uniform random, 1 MB
entropy_H4_64K.in      # geometric dist targeting H=4, 64 KB
blocks_mixed_16M.in    # alternating-entropy blocks, 16 MB
```

**Hand-picked extras** use prefixes:

```
edge_constant_1K.in    # edge case: all zeros, 1 KB
entropy_H3.5_1M.in     # half-integer entropy target
stress_lowH_16M.in     # 16 MB at H=1 (long codewords)
gpu_zipf_64M.in        # GPU-scale Zipf workload
```

## Pre-existing Files

| File | Size | Entropy | Notes |
|------|------|---------|-------|
| `test1024_H2.206587175259.in` | 1 MB | 2.21 | Original Rodinia test file |

## What to Test

**Correctness sweep** -- run every `edge_*` and `entropy_H*_1M.in` file and
verify `PASSED` (run from the repository root):

```bash
cd data/datasets/huffman
for f in edge_*.in entropy_H*_1M.in; do
    ../../../cuda/huffman/huffman_4.0/huffman "$f"
done
```

**Performance scaling** -- same distribution, increasing size:

```bash
for f in zipf_64K.in zipf_256K.in zipf_1M.in \
         zipf_4M.in zipf_16M.in; do
    ../../../cuda/huffman/huffman_4.0/huffman "$f"
done
```

**Entropy sensitivity** -- same size, varying entropy:

```bash
for f in entropy_H*_1M.in; do
    ../../../cuda/huffman/huffman_4.0/huffman "$f"
done
```

**Stress / edge** -- files designed to trigger corner cases:

```bash
../../../cuda/huffman/huffman_4.0/huffman edge_constant_1K.in       # single symbol
../../../cuda/huffman/huffman_4.0/huffman edge_two_sym_1K.in        # two symbols only
../../../cuda/huffman/huffman_4.0/huffman stress_mixed_blocks_16M.in # per-block variance
```

## File Format

All `.in` files are raw binary (byte values 0--255, no header). Sizes are
aligned to 1024 bytes to match the encoder's `CHUNK_SIZE`.

---
*Part of the Rodinia Benchmark Suite*
