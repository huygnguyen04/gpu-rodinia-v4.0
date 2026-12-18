# Literature backing the modernized HotSpot

This file enumerates the published work that motivates each design choice
in [`hotspot_modern.cu`](../../cuda/hotspot/hotspot_4.0/src/hotspot_modern.cu) (v1, modernized baseline) and
[`hotspot_modern_v2.cu`](../../cuda/hotspot/hotspot_4.0/src/hotspot_modern_v2.cu) (v2, deep-temporal-blocking
SOTA implementation). It is referenced from
[`MODERNIZATION_NOTES.md`](MODERNIZATION_NOTES.md).

---

## Direct ancestors of the algorithm

1. **W. Huang, M. R. Stan, K. Skadron, et al. "HotSpot: a compact thermal
   modeling methodology for early-stage VLSI design." IEEE TVLSI 2006.**
   The original HotSpot algorithm: 2D / 3D RC-thermal model with the
   five-point Laplacian + ambient term that the Rodinia kernel implements.
   The math we preserve byte-for-byte.

2. **S. Che, M. Boyer, J. Meng, D. Tarjan, J. W. Sheaffer, S.-H. Lee, and
   K. Skadron. "Rodinia: A benchmark suite for heterogeneous computing."
   IISWC 2009.** [PDF](https://www.cs.virginia.edu/~skadron/Papers/rodinia_iiswc09.pdf).
   Source of the existing CUDA implementation in
   [`cuda/hotspot/hotspot_3.1/src/hotspot.cu`](../../cuda/hotspot/hotspot_3.1/src/hotspot.cu).

3. **J. Meng and K. Skadron. "Performance modeling and automatic ghost
   zone optimization for iterative stencil loops on GPUs." ICS 2009.**
   The "ghost zone" / pyramid temporal-blocking scheme used by the
   original Rodinia HotSpot kernel and by both v1 and v2 here.

---

## State-of-the-art temporal blocking on GPUs

4. **K. Matsumura, H. R. Zohouri, M. Wahib, T. Endo, and S. Matsuoka.
   "AN5D: automated stencil framework for high-degree temporal blocking
   on GPUs." CGO 2020.** arXiv [2001.01473](https://arxiv.org/abs/2001.01473);
   open-source artifact at
   [github.com/khaki3/AN5D](https://github.com/khaki3/AN5D).
   Demonstrates that pushing the temporal-blocking degree from the typical
   PY=2-4 of pre-2020 work up to PY=10 yields large speedups on V100;
   Rodinia HotSpot is one of their explicit benchmarks. Key insights we
   use: (a) treat temporal depth as a *first-class compile-time tuning
   knob*, (b) pair each step of deep blocking with double-buffered SMEM
   and minimum syncs, (c) use a performance model to balance redundant
   border compute against HBM-traffic savings.

5. **L. Sano, T. Boku, J. Tabuchi, et al. "Revisiting temporal blocking
   stencil optimizations." ICS 2023.** arXiv
   [2305.07390](https://arxiv.org/pdf/2305.07390).
   The "EBISU" method: argues that on Ampere/Hopper the abundant SMEM
   (164 KB/SM A100, 228 KB/SM H100) tilts the optimum toward
   *low-occupancy execution with very deep temporal blocking on large
   tiles*. Justifies the v2 design choice of opting into >48 KB
   dynamic SMEM via `cudaFuncSetAttribute`.

6. **P. Rawat, M. Vaidya, A. Sukumaran-Rajam, M. Ravishankar,
   V. Grover, A. Rountev, L.-N. Pouchet, and P. Sadayappan. "Domain-
   specific optimization and generation of high-performance GPU code for
   stencil computations." Proceedings of the IEEE, 2018.** STENCILGEN.
   Codifies the rule-of-thumb that 2D iterative stencils on GPUs are
   memory-bound at scale and that the achievable speedup tracks the
   reduction in HBM traffic, not FLOPs.

7. **S. Krishnamoorthy, M. Baskaran, U. Bondhugula, J. Ramanujam,
   A. Rountev, and P. Sadayappan. "Effective automatic parallelization
   of stencil computations." PLDI 2007.** Time skewing / overlapped tiling
   - the formal foundation of the redundant-border trade-off we exploit.

---

## Asynchronous data movement and cooperative groups

8. **NVIDIA. "CUDA C++ Programming Guide." Sections on
   `cuda::memcpy_async`, `cuda::pipeline`, and Cooperative Groups.**
   - `cuda::memcpy_async` with `cuda::aligned_size_t<16>` issues
     hardware async-copy (`cp.async`) on sm_80+, freeing registers
     compared to a load-into-register-then-store-to-shared sequence.
   - `cuda::pipeline<...,N>` provides N-stage producer/consumer
     pipelining of those copies, used in v2 to prefetch the next halo
     while the current pyramid-step computes.
   - `cooperative_groups::this_grid().sync()` (with `-rdc=true` and
     `cudaLaunchCooperativeKernel`) is the foundation of the optional
     persistent-kernel mode in v2.

9. **B. Bauer, S. Treichler, and A. Aiken. "Singe: leveraging warp
   specialization for high performance on GPUs." PPoPP 2014;** plus
   recent work like **CUTLASS 3.x warp-specialized GEMM** and
   **Tawa: Automatic Warp Specialization for Modern GPUs** (CGO 2026,
   [csl.cornell.edu/~zhiruz/pdfs/tawa-cgo2026.pdf](https://www.csl.cornell.edu/~zhiruz/pdfs/tawa-cgo2026.pdf)).
   Establish the producer/consumer pattern (some warps load via TMA /
   `memcpy_async`, others compute). v2 uses a lightweight version
   (whole-block `memcpy_async` then compute), with a `_WS_` macro hook
   for full warp specialization on sm_90 left as future work.

---

## Recent stencil work on A100 / H100 specifically

10. **Y. Pang, J.-L. Gaudiot, et al. "Benchmarking the NVIDIA GPU
    lineage: from early K80 to modern A100, with asynchronous data
    movement focus." 2021.** arXiv
    [2106.04979](https://arxiv.org/pdf/2106.04979).
    Explicitly identifies that the *original* Rodinia HotSpot is
    runtime-too-short on A100 to expose any modern-GPU bottleneck and
    that pre-Ampere optimizations (small tiles, ghost-zone) leave most
    of A100's HBM idle. Confirms the framing in v1 / v2 that the value
    of a modernized HotSpot is in re-exposing HBM bandwidth and warp
    scheduler stalls as the actual bottlenecks.

11. **D. Ernst, W. Wei, et al. "Evaluation of programming models and
    performance for stencil computations on Grace Hopper Superchip."
    PMBS 2024.** arXiv
    [2404.04441](https://arxiv.org/pdf/2404.04441).
    Compares CUDA, OpenMP target, Kokkos, and SYCL on A100, T4, and
    Grace Hopper. Specifically calls out "overlapped tiling, time
    skewing, and 3.5D blocking" as the SOTA techniques and shows
    `cuda::memcpy_async` + thread-block cluster (Hopper TMA) produces
    the highest sustained HBM utilization.

---

## How each paper feeds the v2 design

| Paper                            | What v2 uses from it                                              |
|----------------------------------|-------------------------------------------------------------------|
| Meng-Skadron 2009 (#3)           | Pyramid ghost-zone scheme (kept)                                  |
| AN5D 2020 (#4)                   | Temporal depth K as a *compile-time* knob, K up to 8-10           |
| EBISU 2023 (#5)                  | Opt-in `cudaFuncAttributeMaxDynamicSharedMemorySize > 48 KB`      |
| STENCILGEN 2018 (#6)             | "Optimize for HBM-traffic reduction, not FLOPs" - sets metric     |
| Krishnamoorthy 2007 (#7)         | Trade-off model used in `eff_bw_GB_s` reporting                   |
| NVIDIA programming guide (#8)    | `cuda::pipeline<2>` for halo prefetch; `cg::this_grid().sync()`   |
| Tawa CGO 2026 (#9)               | Warp-specialization hook (compile-time `HMV2_WARP_SPEC`, future)  |
| GPU lineage 2021 (#10)           | Justifies the entire modernization effort for Rodinia v4.0        |
| Grace Hopper PMBS 2024 (#11)     | Confirms `memcpy_async`+aligned_size_t<16> is the right primitive |

---

## Relationship to existing open-source HotSpot implementations

- **Rodinia v3.0/v3.1 cuda/hotspot/hotspot_3.1/src/hotspot.cu** - our baseline.
- **AN5D-Artifact, `benchmarks/2d/hotspot/`** - reference SOTA. Their
  generated kernel is auto-tuned per-architecture; for V100 they pick
  `BLOCK=64x4`, `TEMPORAL_DEGREE=10`. v2 here is a hand-written
  approximation of that pattern (single-source, no auto-tuning, but
  the same algorithmic shape).
- **PolyMage, STENCILGEN, Brick** - other auto-tuners that target
  similar kernels. Out of scope for our hand-written reference but
  provide useful comparison points if the user wants to extend.
