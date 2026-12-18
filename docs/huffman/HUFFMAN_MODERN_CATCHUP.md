# Rodinia Huffman Update — Quick Catch-Up

Simple notes so you can remember what changed and where things live.

## What we did

- Added a **new benchmark** next to the old one: **`huffman_4.0/`** (encoding only).
- Left the **legacy PAVLE** code in **`huffman_3.1/`** for comparison.
- Refreshed **synthetic test data** under **`data/generators/huffman/`** (unified generator + scripts).

## Why

- Legacy Rodinia Huffman (PAVLE, ~2009) could **mis-encode or corrupt** some inputs; see the next section.
- Goal: a **self-contained, educational** GPU encoder that reflects **more modern** ideas (reduce-merge style packing, canonical Huffman, CUB scans) while staying a **Rodinia-style** benchmark.

## Why the original Huffman (PAVLE) broke — “large” data in two senses

**1. Per-block output too big for a fixed buffer (the main bug)**

- PAVLE packs each 1024-byte chunk in a **fixed-size shared-memory buffer** (on the order of **256 × 32-bit words ≈ 8192 bits** of space for the packed stream in that stage).
- Huffman output length **depends on the data**: if many bytes in a chunk map to **long codewords** (skewed symbol frequencies, or blocks that look “random” while the **global** codebook is very skewed), the **encoded bit length for that one block** can exceed 8192 bits.
- When that happens, the kernel **writes past the end of the shared buffer** → **memory corruption** and a **wrong bitstream** (mismatches vs CPU), even on a **small** file. So the failure is **input distribution / per-block bit count**, not “GB-sized files” by itself.
- Example from testing: **`binary_64K_H5.5.in`** (mixed structured + random chunks) failed, while **uniform high-entropy** data often still passed — because the latter tends to use **more balanced** codewords so each block stays under the cap.

**2. Huge files on the GPU (separate issue — mostly the new code)**

- The **legacy** code could still be slow or memory-heavy on multi-GB inputs, but the **show-stopper bug** above is the **fixed per-block cap**.
- The **modern** encoder had to be fixed separately so **very large inputs** did not **over-allocate** device memory (e.g. reserving a uint32 array as big as the **input** for the packed stream). That is why **`huffman_4.0`** sizes the **intermediate** buffer with a **tight bound** and allocates the **final** packed buffer **after** the real **total bit count** is known (see below).

## What `huffman_4.0` does (pipeline)

1. **GPU histogram** — 256-bin counts over raw bytes.
2. **CPU codebook** — build Huffman tree → lengths → **canonical** codewords.
3. **GPU encode** — **reduce-merge** style kernel: merge symbols into 64-bit words, pack bits (constant-memory codebook).
4. **GPU gather** — prefix sum of per-block bit counts (CUB), then stitch blocks into one bitstream (`atomicOr` at word boundaries; MSB-first packing was debugged here).
5. **CPU reference encode** — same semantics; used to **verify** GPU output.

## Memory / robustness (large files)

- Intermediate buffer sized with a **tight bound** from max codeword length × chunk size (not “one uint32 per input byte” for the block buffer).
- Final output allocated **after** the true bit length is known (prefix sum), so **big inputs** do not reserve multi-GB for the packed stream unnecessarily.

## Test data (`data/generators/huffman/`)

- **`generate.py`** — one Python script, no extra packages: many **distribution types** (uniform, Zipf, text-like, edge cases, entropy sweeps), **sizes** from 1K to 256M, `--suite` or single-file mode.
- **`generate.sh`** — convenience wrapper (small / medium / large tiers).
- **`README.md`** there — how to run generators and name patterns.
- Old **`generate_test_data.py`** (under `huffman_4.0`) and **`generated/huffman_generator.py`** were removed in favor of this.

## Real-world / benchmark datasets (papers + what we exercised)

**Viewing raw bytes as hex** (any OS with typical Unix tools):

```bash
hexdump -C filename
```

### What we actually ran on the modern encoder (large-GPU stress tests)

- **`enwik9`** — text from the **Large Text Compression Benchmark** (LTTCB / Matt Mahoney’s pages). Often prepared as a `.in` slice for Rodinia (e.g. `enwik9_pavle.in`): first **10^9** bytes of the English Wikipedia XML dump (same family as **enwik8** = first **10^8** bytes). Sources: LTTCB “About the Test Data” and benchmark download pages.
- **`Flan_1565`** — sparse matrix from **SuiteSparse Matrix Collection**, **Janna** group: 3D mechanical steel flange FE problem. Raw bytes are often taken from the Matrix Market archive (e.g. `Flan_1565_pavle.in`). Dataset: [SuiteSparse Flan_1565](https://suitesparse-collection-website.herokuapp.com/MM/Janna/Flan_1565.tar.gz) (`wget` that URL for the `.tar.gz`).

These complement the **synthetic** files from `data/generators/huffman/` (entropy sweeps, skewed blocks, etc.).

### Datasets named in *Revisiting Huffman Coding* (Tian et al., IPDPS 2021)

| Name | Origin | Notes |
|------|--------|--------|
| **enwik8** | **Large Text Compression Benchmark** | First **10^8** bytes of the March 3, 2006 English Wikipedia XML dump. |
| **enwik9** | **LTTCB** | First **10^9** bytes of the same Wikipedia dump. |
| **nci** | **Silesia compression corpus** | Chemical database of structures (one file inside Silesia). Corpus zip: [Silesia](https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip) |
| **mr** | **Silesia** | Medical MRI sample (file inside the same corpus). |
| **Flan_1565** | **SuiteSparse** | 3D flange FE matrix; see table above. |
| **Nyx-Quant** | **SDRBench** (NYX cosmology) | In the paper, **quantization codes** produced by **SZ** on NYX **baryon_density**; the public base data is the **NYX** dataset in **SDRBench**. The “Quant” stream is a **derived** intermediate (SZ output), not always a single named public file—reproduce from NYX + SZ pipeline if you need an exact match. |

### Datasets named in *Lightweight Huffman Coding* (Shah et al., ICS 2023)

| Name | Origin | Notes |
|------|--------|--------|
| **gbbct1.seq** | **GenBank (NCBI)** | Bacterial sequence entries (often shipped as `gbbct1.seq.gz` on the GenBank FTP). |
| **QTensor tensor data** | **QTensor** (quantum circuit simulation) | Paper/poster describe tensor data generated by QTensor; there may be **no single fixed public archive** identical to the paper’s run—often **regenerated** from QTensor rather than downloaded as one bundle. |

### Quick download hints (verify URLs on the official sites)

- **Silesia (nci, mr, …):** `wget https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip`
- **Flan_1565:** `wget https://suitesparse-collection-website.herokuapp.com/MM/Janna/Flan_1565.tar.gz`
- **LTTCB / enwik8 / enwik9:** use the **Large Text Compression Benchmark** pages (“About the Test Data” + downloads).
- **SDRBench / NYX:** use the SDRBench NYX entry and project metadata for the cosmology dataset; derive **Nyx-Quant** via SZ on `baryon_density` if you follow the paper’s setup.

## Where to look

| Item | Path |
|------|------|
| Modern encoder | `cuda/huffman/huffman_4.0/` |
| Legacy PAVLE | `cuda/huffman/huffman_3.1/` |
| Data + generators | `data/generators/huffman/`, `data/datasets/huffman/` |

## Papers used (what we read / cited)

These guided the **modern encoder** design and the write-up; the implementation is still **self-contained** (no vendor code copied in).

| Paper | Role in this project |
|--------|----------------------|
| **J. Tian et al.,** *“Revisiting Huffman Coding: Toward Extreme Performance on Modern GPU Architectures,”* **IPDPS 2021.** [DOI 10.1109/IPDPS49936.2021.00097](https://doi.org/10.1109/IPDPS49936.2021.00097) | Main reference: **reduce-merge–style** GPU encoding, shuffle factors, motivation vs atomics-heavy packing. Closest match to the **`encode_kernel`** approach. |
| **M. Shah et al.,** *“Lightweight Huffman Coding for Efficient GPU Compression,”* **ICS 2023.** [DOI 10.1145/3577193.3593736](https://doi.org/10.1145/3577193.3593736) | Context on **lean GPU Huffman** and practical compression pipelines (complements Tian). |
| **D. Yamamoto et al.,** *“Huffman Coding with Gap Arrays for GPU Acceleration,”* **ICPP 2020.** | Extra background on GPU-oriented Huffman variants (gap arrays); not implemented verbatim here. |
| **Huffman Lit Review** (PDF you provided) | Broad **survey / terminology** while planning the update. |
| **A. Balevic,** *“Parallel Variable-Length Encoding on GPGPUs,”* **HPC&S 2009.** | Describes the **original Rodinia PAVLE** baseline we kept under `cuda/huffman/huffman_3.1/`. |

**Also used in code (not papers):** **canonical Huffman** on the CPU for the 256-symbol alphabet; **NVIDIA CUB** `DeviceScan` for exclusive prefix sums in the gather step.

Full bibliographic list with links: `huffman_4.0/README.md` → **References**.

## One-line build/run (typical)

```bash
cd cuda/huffman/huffman_4.0 && make
./huffman ../../../data/datasets/huffman/test1024_H2.206587175259.in
```

Generate data:

```bash
cd data/generators/huffman && python3 generate.py --suite --max-size 16M
```

## DONE

- **`huffman_4.0/`** — GPU Huffman encoder (encoding only).
- CPU reference encoder + bit-exact verification vs GPU.
- **`data/generators/huffman/generate.py`** — unified synthetic data generator (CLI + `--suite`).
- **`generate.sh`** — batch script for small → large test files.
- **`huffman_4.0/README.md`** and **`data/generators/huffman/README.md`** — build and usage docs.
- **`HUFFMAN_MODERN_CATCHUP.md`** — this catch-up: papers, real datasets, PAVLE vs modern notes.
- Fixes for **large-input GPU memory** (tight bounds, allocate packed output after bit count).
- Documented why **legacy PAVLE** could fail (fixed per-block shared buffer) vs skewed inputs.

## TODO

- Generate synthetic data to run (e.g. `generate.sh`, then benchmark runs).
- Ask Prof. Skadron which metrics to collect.

---

*This file is only a memory aid; full detail is in `huffman_4.0/README.md` and `data/generators/huffman/README.md`.*
