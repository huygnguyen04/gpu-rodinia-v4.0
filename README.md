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

Each modernized benchmark has two versions: `_3.1` is the original Rodinia code, `_4.0` the new one.

| Benchmark | 3.1 (original) | 4.0 (modern) |
|---|---|---|
| [BFS](cuda/bfs) | Vertex-parallel search (Harish & Narayanan) | Gunrock-style frontier search: degree buckets, push/pull, bitmap of visited nodes |
| [KMeans](cuda/kmeans) | GPU assignment, CPU centroid update. `kmeans_large` accepts wide data | Everything on the GPU: register-cached, fused kernel after Krulis & Kratochvil, CUDA Graph |
| [Huffman](cuda/huffman) | PAVLE encoder with a fixed buffer per block | Block-level encoder with a CUB prefix scan, works for every input distribution |
| [KNN](cuda/nn) | 2-D points, one query, selection on the CPU | Dense vectors, many queries, cuBLAS distances, top-k on the GPU |
| [HotSpot](cuda/hotspot) | Pyramid stencil | 32x32 tiles, compile-time temporal blocking, optional persistent kernel |

## Repository Layout

```
cuda/
  bfs/  kmeans/  huffman/  nn/  hotspot/     modernized benchmarks, each with
    <name>_3.1/                              the original version
    <name>_4.0/                              the modern version
      Makefile  run  README.md  src/
  b+tree/  cfd/  lud/  nw/ ...               Rodinia 3.1 benchmarks, not modernized yet
  cuda_unused/                               benchmarks that are not maintained
data/
  generators/<name>/                         scripts that make inputs
  datasets/<name>/                           the inputs
profiling/                                   Nsight scripts, analysis and correctness checks
results/<name>/                              measurements and plots
docs/                                        reports and design notes
common/make.config                           compiler settings shared by all Makefiles
openmp/  opencl/                             Rodinia 3.1 OpenMP and OpenCL versions
```

## Quick Start

You need an NVIDIA GPU, the CUDA Toolkit, `make`, `g++` and Python 3 on Linux. The Makefiles find
CUDA and your GPU by themselves.

```bash
# Build and run one version with a small input
cd cuda/kmeans/kmeans_4.0
make
./run
```

The other benchmarks work the same way. BFS needs a graph first:

```bash
bash data/generators/bfs/random/generate.sh 64k
```

If CUDA is not on your `PATH`, or you build for another GPU:

```bash
make CUDA_DIR=/opt/cuda ARCH=sm_90
```

| I want to | Go to |
|---|---|
| Know the options of a benchmark | the `README.md` in its folder |
| Make or download larger inputs | [data/README.md](data/README.md) |
| Profile both versions with Nsight | [profiling/README.md](profiling/README.md) |
| See the measurements so far | [results/README.md](results/README.md) |
| Read about the design | [docs/README.md](docs/README.md) |

## Tools & Environment
- **GPUs:** RTX 6000 (Turing), A100 (Ampere), H100 (Hopper).
- **Software:** GPGPU-Sim, CUDA 12.8, Nsight Systems 2024.4, Nsight Compute 2024.4
- **Infrastructure:** UVA Computer Science GPU Servers

## Future Work
- Publish the large KMeans, Huffman, KNN and HotSpot datasets
- Add KNN and HotSpot measurements to `results/`
- Extend modernization pipeline to additional Rodinia benchmarks (SRAD, LUD)
- Validate trends in GPU simulators (GPGPU-Sim)
- Explore multi-GPU configurations
- Add microbenchmarks to isolate and study specific GPU architectural features

## Acknowledgments
- Professor Kevin Skadron and Farzana (LAVA Lab, UVA)
- Professor Xinyao Yi (NeoRodinia insights)
- UVA Computer Science Portal and GPU Servers
