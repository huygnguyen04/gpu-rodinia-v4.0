# Modernizing Rodinia Benchmark Suite v4.0 for Contemporary GPUs

Original Rodinia Link: https://rodinia.cs.virginia.edu/

Download Link: https://www.cs.virginia.edu/~skadron/lava/rodinia/downloads.html


## Documentation

### 📄 **[Rodinia BFS Report](https://drive.google.com/file/d/1i8x5kvpJm-GqTta-PAp6gsCNFZhNlsTO/view?usp=drivesdk)** – Full technical analysis of BFS modernization

### 📊 **[Rodinia BFS Poster](https://drive.google.com/file/d/1YG8SX2vVxliddAujH-RensdoWd9EAUKf/view?usp=sharing)** – BFS Modernization Poster

### **[BFS Presentation Slides](https://docs.google.com/presentation/d/1xvqU5VuZZwTaW6En_GH2kvEB1uqpemKHGwTH0Ou_qU4/edit?usp=sharing)** – Slide deck summarizing key findings

### **[Rodinia Large Dataset](https://virginia.app.box.com/s/gvyjdq8qt9ei0ojyd3itokngq7pr2al2/folder/360365743023)** – Box with newly added large-scale datasets

### **[Original Rodinia Paper (IEEE)](https://ieeexplore.ieee.org/document/5306797)** – Che et al., IISWC 2009

## Overview
This repository contains an ongoing effort to **modernize the Rodinia benchmark suite** for **contemporary GPU architectures**. Rodinia has been widely used in architecture studies and GPU simulators since 2009, but its kernels and datasets were designed for early CUDA-era GPUs and increasingly fail to stress modern hardware capabilities.

Our goal is not simply to replace old algorithms with faster ones, but to **guide GPU architecture evaluation** by providing implementations that:
1. Scale to stress modern GPU resources (high SM counts, large caches, high memory bandwidth)
2. Exercise architectural features relevant to current and future designs
3. Enable meaningful comparisons across GPU generations

This project is part of my **Capstone Project and Graduation Thesis (CS 4980, Spring 2025)** at the University of Virginia, advised by Professor Kevin Skadron.

## Modernization Approach
For each benchmark, we follow a systematic pipeline:
- **Algorithm & CUDA Features Update:** Modernize kernels using current CUDA features while retaining legacy versions and algorithm variants for fair comparison.
- **Dataset Scaling:** Add synthetic and real-world inputs that scale to modern GPU memory and bandwidth, replacing outdated toy datasets.
- **Explicit Metric Definitions:** Standardize timing (kernel-only vs. end-to-end GPU time) using NVTX ranges for consistent measurement.
- **Profiling Pipeline:** Use Nsight Systems and Nsight Compute with automated scripts to enable reproducible end-to-end and kernel-level profiling.

## Modernization Status

| Benchmark | Legacy (Rodinia 3.1) | Modern version | Where |
|---|---|---|---|
| BFS | Harish & Narayanan vertex-parallel | Gunrock-style frontier BFS (degree buckets, direction-optimizing push/pull, bitmap visited set) | `cuda/bfs/` (this branch) |
| KMeans | Rodinia 3.1 | Krulis & Kratochvil-style fused assign/update | Coming soon (separate branch) |
| Huffman | PAVLE (fails fast on overflow) | Block-scan encoder + CUB gather | Coming soon (separate branch) |
| KNN | 2-D nearest neighbor | Dense-vector exact kNN (cuBLAS GEMM + GPU top-k) | Coming soon (separate branch) |
| HotSpot | Pyramid stencil | Tiled / temporally blocked stencil | Coming soon (separate branch) |

## Repository Layout

```
cuda/                 Rodinia 3.1 CUDA benchmarks (legacy, unchanged behaviour)
  bfs/
    bfs_3.1/          legacy BFS: src/ (timed build) + profiling/ (NVTX build)
    bfs_frontier/     modern Gunrock-style BFS: src/ + profiling/ (NVTX build)
    script/           profiling.sh (Nsight Systems + Nsight Compute driver)
  cuda_unused/        benchmarks not currently maintained (backprop, dwt2d, heartwall, leukocyte, srad)
openmp/, opencl/      Rodinia 3.1 OpenMP and OpenCL versions (legacy)
data/                 inputs and generators (large inputs live on Box, see links above)
  bfs/rmat_graphs/    PaRMAT RMAT generator + CSR converter (sparse EF=8, dense EF=64)
  bfs/dataset_graphs/ SNAP / DIMACS-10 / Network Repository converters
  bfs/legacy_graphs/  original Rodinia random-graph generator
common/               shared make.config (set CUDA_DIR here)
```

Build outputs (executables, `*.o`, `*.out`) are not committed; each benchmark's
`Makefile` rebuilds them. Data-generator scripts build their generator on first run.

### Quick start (BFS)

```bash
# 1. Point common/make.config at your CUDA install (CUDA_DIR)
# 2. Build the timed and the NVTX-instrumented binaries (pick your GPU/arch)
make -C cuda/bfs/bfs_3.1/src
make -C cuda/bfs/bfs_frontier/src       GPU=a100 ARCH=sm_80
make -C cuda/bfs/bfs_frontier/profiling GPU=a100 ARCH=sm_80
# 3. Generate (or download) a graph and run
(cd data/bfs/rmat_graphs && ./rmat_gen_sparse.sh)
./cuda/bfs/bfs_frontier/src/bfs_gunrock_a100.out data/bfs/rmat_graphs/graph1M_sparse.txt
# 4. Profile with Nsight Systems / Compute
BFS_IMPL=bfs_frontier GPU_TAG=a100 DATASET_PATH=... ./cuda/bfs/script/profiling.sh
```

## Tools & Environment
- **GPUs:** RTX 6000 (Turing), A100 (Ampere), H100 (Hopper).
- **Software:** GPGPU-Sim, CUDA 12.8, Nsight Systems 2024.4, Nsight Compute 2024.4
- **Infrastructure:** UVA Computer Science GPU Servers

## Future Work
- Publish the modernized KMeans, Huffman, KNN and HotSpot code (described in the Part II report)
- Extend modernization pipeline to additional Rodinia benchmarks (SRAD, LUD)
- Validate trends in GPU simulators (GPGPU-Sim)
- Explore multi-GPU configurations
- Add automated result aggregation and reproducibility checks
- Add microbenchmarks to isolate and study specific GPU architectural features

## Acknowledgments
- Professor Kevin Skadron and Farzana (LAVA Lab, UVA)
- Professor Xinyao Yi (NeoRodinia insights)
- UVA Computer Science Portal and GPU Servers
