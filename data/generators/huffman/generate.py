#!/usr/bin/env python3
"""
Unified Huffman benchmark data generator.

Generates raw binary files (.in) for testing GPU Huffman encoding across a
wide range of entropy levels, data distributions, file sizes, and edge cases.
All output is chunk-aligned to 1024 bytes (matching the encoder's CHUNK_SIZE).

No external dependencies beyond Python 3's standard library.

Usage examples:
    # Generate a single file
    python generate.py --type entropy --entropy 4.0 --size 1M -o myfile.in

    # Generate the full standard test suite (small -> large, diverse)
    python generate.py --suite

    # List available distribution types
    python generate.py --list
"""

import argparse
import gc
import math
import os
import random
import sys
from collections import Counter

CHUNK = 1024  # must match encoder CHUNK_SIZE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def align(n):
    """Round *up* to the nearest multiple of CHUNK."""
    return ((n + CHUNK - 1) // CHUNK) * CHUNK


def parse_size(s):
    """Parse human-readable size string (e.g. '64K', '1M', '256m', '2G')."""
    s = s.strip().upper()
    multipliers = {"K": 1024, "M": 1024**2, "G": 1024**3}
    if s[-1] in multipliers:
        return int(float(s[:-1]) * multipliers[s[-1]])
    return int(s)


def format_size(n):
    """Pretty-print a byte count."""
    if n >= 1024**3:
        return f"{n / 1024**3:.1f} GB"
    if n >= 1024**2:
        return f"{n / 1024**2:.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} B"


def entropy(data):
    """Shannon entropy in bits/symbol."""
    if len(data) == 0:
        return 0.0
    c = Counter(data)
    total = len(data)
    H = -sum((v / total) * math.log2(v / total) for v in c.values())
    return max(H, 0.0)


def unique_symbols(data):
    return len(set(data))


def write_file(path, data, label=""):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    H = entropy(data)
    u = unique_symbols(data)
    print(f"  {os.path.basename(path):48s}  {format_size(len(data)):>10s}  "
          f"H={H:5.3f}  syms={u:3d}  {label}")


# random.choices(..., k=n) builds a Python list of length n. For n ≈ 256M that is
# multi-GB RAM and gets OOM-killed under Slurm / small cgroup limits. Sample in chunks.
_CHOICES_CHUNK = 1 << 20  # 1M — keeps each temporary list small


def _bytearray_from_weighted_choices(rng, population, weights, size):
    """Weighted sampling into a bytearray without allocating a length-`size` list."""
    data = bytearray(size)
    pos = 0
    while pos < size:
        n = min(_CHOICES_CHUNK, size - pos)
        chunk = rng.choices(population, weights=weights, k=n)
        data[pos : pos + n] = chunk
        pos += n
    return data


# ---------------------------------------------------------------------------
# Distribution generators -- each returns a bytearray of exactly `size` bytes
# ---------------------------------------------------------------------------

def gen_entropy(size, target_entropy, seed=42):
    """Geometric-distribution tuned to hit a target entropy (0.1 -- 8.0)."""
    rng = random.Random(seed)
    size = align(size)
    if target_entropy >= 7.9:
        return bytearray(rng.getrandbits(8) for _ in range(size))

    lo, hi = 0.001, 0.999
    for _ in range(120):
        mid = (lo + hi) / 2
        w = [mid ** i for i in range(256)]
        tw = sum(w)
        H = -sum((p / tw) * math.log2(p / tw) for p in w if p > 0)
        if H < target_entropy:
            lo = mid
        else:
            hi = mid

    ratio = (lo + hi) / 2
    w = [ratio ** i for i in range(256)]
    return _bytearray_from_weighted_choices(rng, range(256), w, size)


def gen_uniform(size, seed=42):
    """Uniform random over all 256 byte values (H ~ 8.0)."""
    rng = random.Random(seed)
    return bytearray(rng.getrandbits(8) for _ in range(align(size)))


def gen_constant(size, value=0x00):
    """Single repeated byte value (H = 0, edge case)."""
    return bytearray([value & 0xFF]) * align(size)


def gen_two_symbol(size, p=0.9, seed=42):
    """Two symbols with probability p and 1-p (very low entropy)."""
    rng = random.Random(seed)
    size = align(size)
    return _bytearray_from_weighted_choices(rng, [0x00, 0xFF], [p, 1 - p], size)


def gen_spike(size, hot_symbol=0x42, hot_prob=0.5, seed=42):
    """One dominant symbol at `hot_prob`, rest uniform among 255 others."""
    rng = random.Random(seed)
    size = align(size)
    cold = 1.0 - hot_prob
    w = [cold / 255.0] * 256
    w[hot_symbol] = hot_prob
    return _bytearray_from_weighted_choices(rng, range(256), w, size)


def gen_zipf(size, alpha=1.5, seed=42):
    """Zipf (power-law) distribution over 256 symbols."""
    rng = random.Random(seed)
    size = align(size)
    w = [1.0 / (i + 1) ** alpha for i in range(256)]
    return _bytearray_from_weighted_choices(rng, range(256), w, size)


def gen_text(size, seed=42):
    """Synthetic English-like text (H ~ 4.2 -- 4.7)."""
    rng = random.Random(seed)
    size = align(size)
    letters = "etaoinshrdlcumwfgypbvkjxqz"
    chars, weights = [], []
    for i, c in enumerate(letters):
        chars.extend([ord(c), ord(c.upper())])
        w = 26 - i
        weights.extend([w, w // 3])
    for c in " .,!?;:\n\t":
        chars.append(ord(c))
        weights.append(10 if c == " " else 2)
    for d in range(10):
        chars.append(ord(str(d)))
        weights.append(5)
    return _bytearray_from_weighted_choices(rng, chars, weights, size)


def gen_binary_mix(size, seed=42):
    """
    Alternating structured / random 1 KB chunks.
    Creates wide per-block variance -- stress test for the gather kernel.
    """
    rng = random.Random(seed)
    size = align(size)
    data = bytearray()
    for i in range(0, size, CHUNK):
        n = min(CHUNK, size - i)
        if i % (4 * CHUNK) < 2 * CHUNK:
            pat = bytearray([0x00, 0xFF, 0x55, 0xAA] * (n // 4 + 1))
            data.extend(pat[:n])
        else:
            data.extend(bytearray(rng.getrandbits(8) for _ in range(n)))
    return data[:size]


def gen_repetitive(size, seed=42):
    """Short repeating pattern (H ~ 4.1, but trivially compressible)."""
    pat = b"ABCDABCDABCDABCD1234567890!@#$%^&*()"
    data = (pat * (align(size) // len(pat) + 1))[:align(size)]
    return bytearray(data)


def gen_sawtooth(size, period=256, seed=42):
    """
    Sawtooth: cycles through `period` ascending byte values.
    Uniform within the active set; H = log2(period) when period <= 256.
    """
    size = align(size)
    period = min(period, 256)
    vals = list(range(period))
    return bytearray(vals[i % period] for i in range(size))


def gen_blocks_mixed_entropy(size, seed=42):
    """
    Per-block entropy varies dramatically:
    blocks alternate between H~1 (nearly constant) and H~8 (random).
    Stresses codebook + gather; exposes bit-count variance bugs.
    """
    rng = random.Random(seed)
    size = align(size)
    data = bytearray()
    block_idx = 0
    while len(data) < size:
        n = min(CHUNK, size - len(data))
        if block_idx % 2 == 0:
            data.extend(bytearray(rng.choices([0x00, 0x01], weights=[0.95, 0.05], k=n)))
        else:
            data.extend(bytearray(rng.getrandbits(8) for _ in range(n)))
        block_idx += 1
    return data[:size]


def gen_ascending(size, seed=42):
    """Ascending bytes mod 256 (H = 8.0 for large files, sequential access)."""
    size = align(size)
    return bytearray(i & 0xFF for i in range(size))


def gen_clustered(size, num_clusters=8, seed=42):
    """
    Gaussian clusters: `num_clusters` byte centres with small spread.
    Creates multimodal distributions (H ~ 4--6 depending on cluster count).
    """
    rng = random.Random(seed)
    size = align(size)
    centres = [rng.randint(0, 255) for _ in range(num_clusters)]
    data = bytearray(size)
    for i in range(size):
        c = rng.choice(centres)
        v = int(rng.gauss(c, 3))
        data[i] = max(0, min(255, v))
    return data


# ---------------------------------------------------------------------------
# Registry -- maps type name -> (generator_fn, extra_kwargs, description)
# ---------------------------------------------------------------------------

GENERATORS = {
    "uniform":        (gen_uniform,               {},                            "Uniform random (H~8)"),
    "entropy":        (gen_entropy,               {},                            "Controlled entropy via geometric dist"),
    "constant":       (gen_constant,              {"value": 0x00},               "Single byte repeated (H=0)"),
    "two_symbol":     (gen_two_symbol,            {"p": 0.9},                    "Two symbols, p=0.9/0.1 (H~0.47)"),
    "two_symbol_eq":  (gen_two_symbol,            {"p": 0.5},                    "Two symbols, equal prob (H=1)"),
    "spike":          (gen_spike,                 {"hot_prob": 0.5},             "One hot symbol at 50% (H~4.7)"),
    "spike_extreme":  (gen_spike,                 {"hot_prob": 0.95},            "One hot symbol at 95% (H~0.6)"),
    "zipf":           (gen_zipf,                  {"alpha": 1.5},                "Zipf alpha=1.5 (H~4.0)"),
    "zipf_steep":     (gen_zipf,                  {"alpha": 3.0},                "Zipf alpha=3.0 (H~2.1)"),
    "text":           (gen_text,                  {},                            "Synthetic English text (H~4.4)"),
    "binary_mix":     (gen_binary_mix,            {},                            "Alternating struct/random blocks"),
    "repetitive":     (gen_repetitive,            {},                            "Short repeating pattern"),
    "sawtooth":       (gen_sawtooth,              {"period": 256},               "Ascending cycle mod 256 (H=8)"),
    "sawtooth_16":    (gen_sawtooth,              {"period": 16},                "Ascending cycle mod 16 (H=4)"),
    "blocks_mixed":   (gen_blocks_mixed_entropy,  {},                            "Blocks alternate H~1 / H~8"),
    "ascending":      (gen_ascending,             {},                            "Sequential 0..255 repeating"),
    "clustered":      (gen_clustered,             {"num_clusters": 8},           "Gaussian clusters (H~5)"),
    "clustered_few":  (gen_clustered,             {"num_clusters": 3},           "3 Gaussian clusters (H~3)"),
}


# ---------------------------------------------------------------------------
# Suite generation
# ---------------------------------------------------------------------------

SUITE_SIZES = [
    (      1 * 1024,   "1K"),
    (      4 * 1024,   "4K"),
    (     64 * 1024,  "64K"),
    (    256 * 1024, "256K"),
    (   1024 * 1024,   "1M"),
    (   4 * 1024**2,   "4M"),
    (  16 * 1024**2,  "16M"),
    (  64 * 1024**2,  "64M"),
    ( 256 * 1024**2, "256M"),
]

# Core types that always get generated at every size
CORE_TYPES = [
    "uniform", "constant", "two_symbol", "spike", "zipf",
    "text", "binary_mix", "blocks_mixed", "clustered",
]

# Entropy sweep values
ENTROPY_SWEEP = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

# Extra types only generated at 1M (keep total count manageable)
EXTRA_TYPES = [
    "two_symbol_eq", "spike_extreme", "zipf_steep",
    "repetitive", "sawtooth", "sawtooth_16",
    "ascending", "clustered_few",
]


def _call_gen(fn, size, kw, seed):
    """Call a generator function, passing seed only if it accepts one."""
    import inspect
    sig = inspect.signature(fn)
    call_kw = dict(kw)
    if "seed" in sig.parameters:
        call_kw["seed"] = seed
    return fn(size, **call_kw)


def generate_suite(out_dir, max_size_bytes=None, seed=42):
    """Generate the full test suite."""
    os.makedirs(out_dir, exist_ok=True)
    total_bytes = 0
    file_count = 0

    print("=" * 90)
    print(" Huffman Benchmark Test Suite Generator")
    print("=" * 90)
    print(f"  Output directory : {os.path.abspath(out_dir)}")
    if max_size_bytes:
        print(f"  Max file size    : {format_size(max_size_bytes)}")
    print(f"  Seed             : {seed}")
    print()

    sizes = [(s, n) for s, n in SUITE_SIZES
             if max_size_bytes is None or s <= max_size_bytes]

    # --- 1. Core distribution types at every size ---
    print("-" * 90)
    print(" Core distributions x sizes")
    print("-" * 90)
    for sz, sn in sizes:
        for tname in CORE_TYPES:
            fn, kw, _ = GENERATORS[tname]
            fname = f"{tname}_{sn}.in"
            data = _call_gen(fn, sz, kw, seed)
            write_file(os.path.join(out_dir, fname), data, tname)
            total_bytes += len(data)
            file_count += 1
            del data
            gc.collect()

    # --- 2. Entropy sweep at select sizes ---
    sweep_sizes = [(s, n) for s, n in sizes if s in
                   (64 * 1024, 1024 * 1024, 16 * 1024**2, 256 * 1024**2)]
    if not sweep_sizes:
        sweep_sizes = sizes[:2]

    print()
    print("-" * 90)
    print(" Entropy sweep (H=1..8)")
    print("-" * 90)
    for sz, sn in sweep_sizes:
        for H in ENTROPY_SWEEP:
            fname = f"entropy_H{H:.0f}_{sn}.in"
            data = gen_entropy(sz, target_entropy=H, seed=seed)
            write_file(os.path.join(out_dir, fname), data, f"target H={H:.1f}")
            total_bytes += len(data)
            file_count += 1
            del data
            gc.collect()

    # --- 3. Extra / edge-case types at 1M only ---
    ref_size = 1024 * 1024
    if max_size_bytes is None or ref_size <= max_size_bytes:
        print()
        print("-" * 90)
        print(" Extra / edge-case distributions (1M only)")
        print("-" * 90)
        for tname in EXTRA_TYPES:
            fn, kw, _ = GENERATORS[tname]
            fname = f"{tname}_1M.in"
            data = _call_gen(fn, ref_size, kw, seed)
            write_file(os.path.join(out_dir, fname), data, tname)
            total_bytes += len(data)
            file_count += 1
            del data
            gc.collect()

    print()
    print("=" * 90)
    print(f" Done: {file_count} files, {format_size(total_bytes)} total")
    print(f" Output: {os.path.abspath(out_dir)}")
    print("=" * 90)


# ---------------------------------------------------------------------------
# Single-file generation
# ---------------------------------------------------------------------------

def generate_single(args):
    tname = args.type
    if tname not in GENERATORS and tname != "entropy":
        print(f"Unknown type '{tname}'. Use --list to see options.", file=sys.stderr)
        sys.exit(1)

    size = parse_size(args.size)
    seed = args.seed

    if tname == "entropy":
        if args.entropy is None:
            print("--entropy is required when --type=entropy", file=sys.stderr)
            sys.exit(1)
        data = gen_entropy(size, target_entropy=args.entropy, seed=seed)
    else:
        fn, kw, _ = GENERATORS[tname]
        data = _call_gen(fn, size, kw, seed)

    out = args.output
    if out is None:
        out = f"{tname}_{args.size}.in"

    write_file(out, data, tname)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Huffman benchmark data generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate.py --suite                          # full test suite
  python generate.py --suite --max-size 16M           # cap at 16 MB files
  python generate.py --type zipf --size 8M -o z8.in   # single Zipf 8 MB file
  python generate.py --type entropy --entropy 3.5 --size 4M
  python generate.py --list                           # show distribution types
""")

    p.add_argument("--suite", action="store_true",
                   help="Generate the full standard test suite")
    p.add_argument("--max-size", default=None,
                   help="When generating the suite, cap individual file size "
                        "(e.g. 16M, 64M). Default: no cap.")
    p.add_argument("--out-dir", default=None,
                   help="Output directory (default: data/datasets/huffman for suite, "
                        "cwd for single)")
    p.add_argument("--type", default=None,
                   help="Distribution type (see --list)")
    p.add_argument("--entropy", type=float, default=None,
                   help="Target entropy for --type=entropy (0.5 -- 8.0)")
    p.add_argument("--size", default="1M",
                   help="File size (e.g. 64K, 1M, 256M). Default: 1M")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed for reproducibility. Default: 42")
    p.add_argument("-o", "--output", default=None,
                   help="Output filename (single-file mode)")
    p.add_argument("--list", action="store_true",
                   help="List available distribution types and exit")

    args = p.parse_args()

    if args.list:
        print(f"{'Type':<20s} {'Description'}")
        print("-" * 60)
        for name, (_, _, desc) in sorted(GENERATORS.items()):
            print(f"  {name:<18s} {desc}")
        return

    if args.suite:
        out_dir = args.out_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "datasets", "huffman")
        max_sz = parse_size(args.max_size) if args.max_size else None
        generate_suite(out_dir, max_size_bytes=max_sz, seed=args.seed)
        return

    if args.type is None:
        p.print_help()
        return

    generate_single(args)


if __name__ == "__main__":
    main()
