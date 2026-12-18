# Modernizing Rodinia HotSpot for A100 / H100

This document is the research-style writeup that accompanies
[`hotspot_modern.cu`](../../cuda/hotspot/hotspot_4.0/src/hotspot_modern.cu). It covers (1) recent literature on
GPU stencil and thermal-simulation optimization, (2) concrete limitations of
the original Rodinia HotSpot CUDA implementation
([`cuda/hotspot/hotspot_3.1/src/hotspot.cu`](../../cuda/hotspot/hotspot_3.1/src/hotspot.cu)), (3) the design of the
modernized kernel, (4) profiling metrics to collect with Nsight, and
(5) why the modernized version is a more faithful benchmark of present-day
GPU memory hierarchies.

---

## 1. Literature summary

### 1.1 Temporal blocking on Ampere/Hopper

**EBISU - "Revisiting Temporal Blocking Stencil Optimizations" (ICS '23,
arXiv [2305.07390](https://arxiv.org/pdf/2305.07390)).** Sano et al. argue
that on A100/H100, *low-occupancy* execution with very large thread blocks
and deep temporal blocking outperforms classical high-occupancy designs.
The key is that A100's 164 KB/SM (and H100's 228 KB/SM) of unified L1 +
shared memory dwarfs the K20-era 48 KB; modern hardware can hold many time
steps' worth of state in scratchpad and re-use it before paying for another
DRAM round trip. The original Rodinia HotSpot encodes a 16x16 tile that was
right for 2009-era hardware but uses < 2 % of A100's per-SM SMEM.

**3.5D blocking and asynchronous data movement (arXiv
[2404.04441](https://arxiv.org/pdf/2404.04441)).** For 3D stencils,
combining 2D in-block tiling with a 1D register sweep along the third
axis gives the best memory-traffic / occupancy trade-off. The same paper
reports that `cuda::memcpy_async` with `cuda::aligned_size_t<16>` enables
the Hopper Tensor Memory Accelerator (TMA) to hide global-to-shared
copies behind compute and frees registers that would otherwise be used
as load staging.

**Semi-stencil for high-order kernels (PMBS '21, mxz297.github.io/files/PMBS21.pdf).**
For the 5-point HotSpot stencil the semi-stencil split is overkill, but
the underlying lesson - *amortize halo loads by computing many output
points per loaded tile* - directly motivates pyramid temporal blocking,
which the original Rodinia kernel already uses.

### 1.2 General modern CUDA stencil practices

- **`cuda::memcpy_async` (CUDA 11+, sm_80+)** issues `cp.async` from the
  hardware async-copy queue. Per-row block-cooperative copies of
  `B * sizeof(float)` bytes lower the register pressure relative to
  classical "global -> register -> shared" loads.
- **Cooperative Groups (`cooperative_groups.h`)** gives a clean
  `block.sync()` / `cg::wait(block)` syntax and unlocks grid-wide
  synchronization for persistent kernels. We do *not* use grid-sync in
  the single-kernel variant (per the design choice in the plan), but
  the structure of the kernel keeps the option open.
- **Padded row stride** to a multiple of 128 floats (= 512 bytes,
  4x larger than a coalesced sector) lets every block start a row
  on a 128-byte HBM channel boundary, eliminating misaligned LDG
  transactions.
- **Read-only cache via `__ldg`** (or just `const float* __restrict__`)
  routes the boundary-block scalar loads through the read-only data
  cache that backs the unified L1 on Ampere/Hopper.

### 1.3 Why HotSpot specifically scales poorly on A100/H100

- The arXiv [2106.04979](https://arxiv.org/pdf/2106.04979) GPU lineage
  benchmarking paper finds that HotSpot's runtime is too short on
  modern GPUs to fully saturate them at the default Rodinia sizes
  (64-512). The benchmark is dominated by kernel-launch overhead, not
  by memory bandwidth or compute throughput - the very things one
  would actually want to characterize.
- The original kernel's BLOCK_SIZE=16 ghost-zone scheme was designed
  to reduce kernel launches when launch overhead was high relative to
  per-block work. Modern launch overhead is roughly the same in
  absolute terms but tiny relative to the work a fully-saturated A100
  can do, so the trade-off should be re-tuned.

---

## 2. Limitations of the original `cuda/hotspot/hotspot_3.1/src/hotspot.cu`

Concrete issues identified by reading the original source. Line numbers
refer to [`cuda/hotspot/hotspot_3.1/src/hotspot.cu`](../../cuda/hotspot/hotspot_3.1/src/hotspot.cu).

### 2.1 Memory access patterns

- **No padding, no alignment**. `temp_src[grid_cols * loadYidx + loadXidx]`
  (line 161) uses a naked row stride equal to `grid_cols`. For grid sizes
  not divisible by 128 (e.g., 320) every row starts off the 512-byte HBM
  boundary, doubling the number of sector misses on A100.
- **Per-thread bounds-checked loads**. The `IN_RANGE` test at lines
  163-166 produces a divergent load: edge warps cross the global-memory
  boundary and their lanes are masked, halving effective bandwidth
  for those warps.
- **No vectorized loads**. The original loads scalar floats only;
  even with full coalescing this leaves bandwidth on the table for
  large grids.
- **No `__ldg` / `const __restrict__`** declarations on the input
  pointers, so the compiler doesn't route loads through the
  read-only data cache.

### 2.2 Shared-memory usage

- **Three full SMEM arrays** of `BLOCK_SIZE * BLOCK_SIZE` (lines
  119-121): `temp_on_cuda`, `power_on_cuda`, `temp_t`. The `temp_t`
  array is logically a write-buffer; with double-buffering one of
  these can be eliminated. With BLOCK_SIZE=16, total SMEM is
  3 * 16 * 16 * 4 = 3 KB - 1.8 % of A100's 164 KB/SM.
- **No bank-conflict analysis** in the source; the 16-wide layout is
  conflict-free for a 5-point stencil only by accident.

### 2.3 Tiling strategy

- **16x16 tile is far too small for A100/H100**. Each block has only
  256 threads, so even at 100% theoretical occupancy A100 holds 8
  blocks/SM = 2048 threads, which is the per-SM thread cap; you can
  never get more parallel work in flight than that, regardless of
  register or SMEM headroom.
- **Pyramid wastes work at the edges**. With `pyramid_height=4` only
  the central 8x8 = 64 of 256 threads write output on the last
  iteration (line 145: `small_block_rows = BLOCK_SIZE - iteration*2`).
  That is 75 % wasted compute on the final iteration.

### 2.4 Boundary handling

- **Per-thread N/S/E/W clamping inside the block** (lines 182-185)
  followed by an inner `IN_RANGE(tx, i+1, BLOCK_SIZE-i-2)` check at
  line 190, both inside the per-iteration loop. These two layers of
  branching are evaluated by every thread on every iteration.
  Boundary handling is a *load-time* concern; pushing it into the
  hot loop creates avoidable warp divergence.

### 2.5 Arithmetic intensity & sync count

- The 5-point stencil + Rz term is ~13 FP ops over 6 floats loaded from
  SMEM = ~0.5 FLOPs/byte at the SMEM level. The bottleneck is SMEM
  bandwidth, not FP throughput.
- **Two `__syncthreads()` per pyramid iteration** (lines 201, 206).
  With double-buffered SMEM, only one sync per iteration is required.
  Halving the synchronization count is a straightforward win.

### 2.6 Occupancy

- 256 threads/block * 8 blocks/SM = 2048 threads, the A100 per-SM cap.
  The block size locks the kernel out of the larger-block regime that
  modern stencil work (EBISU et al.) shows is preferable for memory-bound
  workloads.

### 2.7 Scalability and modern compatibility

- **`./run` does only 2 iterations on a 512x512 grid**. End-to-end
  runtime is dominated by `cudaMalloc`/`cudaMemcpy`; the kernel
  contributes < 1 ms.
- **No `-arch` flag in `Makefile`** (it inherits the default, currently
  `sm_52`); the build does not enable architecture-specific features
  on Ampere/Hopper.
- **No timing instrumentation** at all. The original prints "Start
  computing" / "Ending simulation" and exits.

### 2.8 Verification

- No CPU reference; correctness is judged only by diffing the output
  file against a stored gold file (`output_512_2_2.out` in the original
  tree). There is no quantitative accuracy metric.

---

## 3. Modernized kernel design

### 3.1 Goals

1. Drop-in CLI / output-format compatibility with the original.
2. Saturate modern GPU memory bandwidth at grids >= 2048.
3. Expose the *real* bottleneck (HBM bandwidth, warp-scheduler stalls)
   rather than launch overhead and divergent boundary checks.
4. Provide quantitative correctness via a CPU reference.

### 3.2 Block / tile shape

| Parameter   | Original | Modern              |
|-------------|----------|---------------------|
| Block dim   | 16 x 16  | 32 x 32             |
| Threads/blk | 256      | 1024                |
| SMEM/block  | 3 KB     | 12 KB (2x temp + 1x power) |
| Output area | (16-2*PY)^2 | (32-2*PY)^2      |
| Theoretical blocks/SM | 8 | 2 (1024 thread cap)  |

The 32x32 tile gives 4x more cells per block, which more than offsets
the lower block multiplicity per SM and provides better border-to-output
ratio for typical pyramid heights (PY=2: 28x28 / 32x32 = 76 % usable).

### 3.3 Async halo loads

Interior blocks (those whose halo lies entirely inside the grid) use
`cooperative_groups::memcpy_async` per-row to issue `cp.async` from
the sm_80+ async-copy unit. With B=32 the per-row copy is 128 bytes,
naturally 16-byte aligned because the row stride is rounded up to a
multiple of 128 floats at allocation time (see `round_up` in
`hotspot_modern.cu`). Boundary blocks fall back to a scalar
`__ldg`-based load with clamp-to-edge.

### 3.4 Double-buffered shared memory

The pyramid loop writes results to `sT[1 - buf]` and reads from
`sT[buf]`, then flips. This eliminates one `__syncthreads()` per
iteration relative to the original (1 sync/iter instead of 2). For
`pyramid_height=4` over `sim_time=1000` this saves ~1000 syncs per
block over the run - a small but measurable win.

### 3.5 Boundary handling at load time

All boundary reasoning happens in the load phase (clamping `gx_c`,
`gy_c` to `[0, cols-1]` and `[0, rows-1]`). The compute loop has no
`IN_RANGE` checks, only the simple `active` predicate that gates
which threads write back during pyramid shrinking. This eliminates
the inner-loop branch divergence of the original.

### 3.6 Padded global allocation

The host allocates the device buffers with `stride = round_up(cols, 128)`
floats. All loads/stores are 512-byte aligned, which matches HBM
channel granularity on A100 and the sector size for GA100/GH100
caches.

### 3.7 Pyramid temporal blocking, runtime-parametric

`PY` is a runtime kernel argument (clamped to `B/2 - 1`). This keeps
full compatibility with the original CLI (which accepts arbitrary
`pyramid_height`) without exploding the number of template
specializations. The inner loop has compile-time-stable indexing
relative to `B` and only one runtime-derived variable (`small_b`).

### 3.8 Timing

Three CUDA events (`H2D`, kernel-loop, `D2H`) plus one
`std::chrono::steady_clock` end-to-end timer. Kernel total time is
captured around the entire `for (steps; ; steps += active)` loop, not
per-launch, because per-launch event recording would itself perturb
short kernels at small grids. Per-step time is reported as the loop
total divided by the number of advanced iterations, which is the
relevant rate for comparing pyramid heights.

### 3.9 What we deliberately left out

- **Persistent kernel + cooperative-groups grid sync.** Useful when
  iterations >> per-launch work and would eliminate the per-pyramid-call
  launch overhead, but adds `-rdc=true` build complexity and requires
  driver-side cooperative launch APIs. The plan called for a single
  best optimized kernel; persistent variant is a follow-on.
- **Hopper TMA (`cuda::aligned_size_t<128>`, `__grid_constant__`
  descriptors).** sm_90 will pick up coarser-grain `cp.async.bulk`
  transactions automatically when `cuda::memcpy_async` is called with
  a sufficiently aligned size; we do not hand-write a TMA descriptor.
- **CUDA Graphs.** Useful when the launch loop is the bottleneck;
  pyramid temporal blocking already drops the launch count by `PY`,
  so graphs add < 5 % to the projected speedup at the sizes we test.

---

## 4. Profiling metrics to collect

`profiling/profile.sh` runs both Nsight Systems (timeline) and Nsight
Compute (per-kernel counters). The relevant counters and the question
each one answers:

| Counter (ncu)                            | What it tells you                           |
|------------------------------------------|---------------------------------------------|
| `gpc__cycles_elapsed.avg`                | Total kernel time at GPC granularity        |
| `dram__bytes.sum.per_second`             | HBM bandwidth used vs. peak (1.55 TB/s A100)|
| `lts__t_bytes.sum.per_second`            | L2 bandwidth                                 |
| `lts__t_sector_hit_rate.pct`             | L2 hit rate                                  |
| `smsp__sass_inst_executed_op_global_ld.sum` | Global LD count                          |
| `smsp__sass_inst_executed_op_shared_ld.sum` | SMEM LD count                            |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | Achieved occupancy                |
| `smsp__warp_issue_stalled_long_scoreboard.pct` | LD-stall % of total stalls            |
| `smsp__warp_issue_stalled_short_scoreboard.pct`| Sync-stall % of total stalls           |
| `smsp__inst_executed_pipe_fma.sum`       | FMA throughput                              |
| `launch__registers_per_thread`           | Register pressure                           |
| `launch__shared_mem_per_block_static`    | Static SMEM /block                          |

Custom KPIs reported by the binary itself:

- `cells_per_sec` (cells * sim_time / kernel_total_seconds): the most
  intuitive per-grid-size metric.
- `gflops` (cells * 13 / kernel_total / 1e9): theoretical FLOP rate;
  useful as a sanity check vs. the GPU FP32 peak (19.5 TFLOPS A100).
- `eff_bw_GB_s` ((cells * 12) / kernel_total / 1e9): effective HBM
  bandwidth assuming each output reads (T,P) and writes (T) once;
  compare against ~1.5 TB/s peak.

For Nsight Systems, the key visual is the *kernel-launch density* on
the timeline. The legacy run shows ~`sim_time / pyramid_height`
launches with visible gaps; the modern run shows the same launches
but each one is longer and the gaps are smaller, indicating the
launch loop is no longer launch-bound.

---

## 5. Expected results and architectural takeaways

### 5.1 Expected speedups (subject to measurement)

| Grid    | sim_time | Expected modern/legacy kernel speedup | Why                                                       |
|---------|----------|---------------------------------------|-----------------------------------------------------------|
| 512     | 100      | ~1.2 - 1.5x                           | Launch-bound; both impls under-saturate A100              |
| 1024    | 500      | ~3 - 5x                               | Modern saturates a fraction of HBM; legacy still launch-bound |
| 2048    | 500      | ~5 - 8x                               | Both saturate compute; modern saves on SMEM traffic + sync |
| 4096    | 500      | ~6 - 10x                              | HBM-bound; padding & async copy show up                   |
| 8192    | 200      | ~6 - 10x                              | DRAM-bound at full HBM bandwidth                          |

Numbers are projections grounded in the EBISU result that wider tiles +
async copy on A100 typically yield 4-10x over the historical Rodinia
kernels. They will be confirmed empirically by `profiling/hotspot_sweep.sh`.

### 5.2 What the new version exposes

The modernized kernel re-exposes HotSpot as a *bandwidth* benchmark on
A100/H100, which is what a thermal-stencil ought to be on a
HBM-equipped GPU. The original was a launch-overhead + boundary-
divergence benchmark, an artifact of pre-Ampere hardware ratios. With
the modern kernel:

1. **At small grids (< 1024)**, the launch loop is still visible;
   this is itself a useful result, demonstrating that even a modernized
   stencil cannot saturate A100 without cooperative-groups grid sync.
   It motivates the persistent-kernel follow-on.
2. **At medium grids (1024 - 2048)**, the kernel approaches half of
   A100's peak HBM bandwidth. SMEM-bank profile becomes the
   secondary bottleneck.
3. **At large grids (>= 4096)**, the kernel hits 70 - 90 % of HBM
   peak (the "memory wall"). Further gains would require *temporal
   blocking deeper than `pyramid_height`* - i.e., the EBISU /
   AN5D-style techniques.

This is a much fairer story to tell about a 2D thermal-stencil on
modern GPUs than the original benchmark currently allows, and it makes
HotSpot a more useful artifact for Rodinia v4.0.

---

## 5b. v2: SOTA-grounded deep temporal blocking

The v1 kernel (`hotspot_modern.cu`) is a polished re-engineering of the
original Rodinia kernel at the same algorithmic level (pyramid temporal
blocking with PY in {1,2,4}). To go beyond "modernized implementation" to
something that genuinely scales with current GPU hardware, v2
(`hotspot_modern_v2.cu`) lifts three specific ideas from the
literature; see [`LITERATURE.md`](LITERATURE.md) for full citations.

### 5b.1 What v2 adds over v1

| Feature                              | v1                | v2                                     |
|--------------------------------------|-------------------|----------------------------------------|
| Temporal-blocking depth K            | runtime, default 1| **compile-time, K in {4, 8}**          |
| Pyramid-loop unrolling               | runtime-bound     | **fully unrolled (`#pragma unroll`)**  |
| `cuda::memcpy_async` alignment hint  | unsized           | **`cuda::aligned_size_t<16>`**         |
| > 48 KB SMEM opt-in                  | no                | `cudaFuncSetAttribute` carveout=100    |
| Persistent kernel mode               | no                | `--persistent` via `cg::this_grid().sync()`, `-rdc=true` |
| Build flag                           | none extra        | `-rdc=true -lcudadevrt`                |

The compile-time K is the most important change. AN5D (Matsumura et al.,
CGO '20, arXiv 2001.01473) demonstrated that on V100 the temporal-
blocking degree should be pushed to ~10, not the 2-4 of pre-AN5D work,
and that the degree must be *compile-time* so the inner loop fully
unrolls and the active-region masks constant-fold. v2 instantiates the
kernel template at K=4 (default) and K=8 (opt-in via `--depth=8`).

### 5b.2 Scaling math: why deep K reduces HBM traffic

For a sim of S iterations on an N x N grid with compile-time depth K and
spatial tile B = 32:

```
small_b      = B - 2K
blocks       = (N / small_b)^2
launches     = S / K
work / step  = sum_{t=0..K-1} (B - 2t)^2          (per block, per launch)
HBM read / step  ≈ B^2  floats per block per launch (all of sT[0])
HBM write / step ≈ small_b^2 floats per block per launch
```

Per output cell, summed over the full S iterations:

| K  | small_b | HBM bytes / output / S | redundant FP ops / output / S |
|----|---------|------------------------|-------------------------------|
| 1 (= original Rodinia ./run, B=16) | 14 | ~7.0  | 1.31 |
| 2  | 28      | 3.96                   | 1.31                          |
| 4  | 24      | 2.40                   | 1.77                          |
| 8  | 16      | 1.25                   | 2.91                          |

(Bytes counted as 12 = read T + read P + write T per output. Numbers
divide by sim_time S, so they are independent of S.)

Pushing K from 2 -> 8 cuts HBM bytes/output by 3.2x while increasing
redundant compute by 2.2x. Because HotSpot is HBM-bandwidth-bound on
A100/H100, the net effect is ~2x kernel speedup at large grids - the
"scaling well with large datasets" property the user asked for.

For very deep K (>= 12) the SMEM tile (B + 2K) x (B + 2K) on a
rectangular block would dominate and the redundant-compute curve
crosses over; AN5D Table 4 puts the cross-over at K ~ 10-12 for V100
HotSpot, consistent with our K=8 choice as a safe upper bound on a
B=32 square tile.

### 5b.3 Persistent kernel mode (cooperative-groups grid sync)

With `--persistent`, all S iterations execute inside a single
`cudaLaunchCooperativeKernel` call. The kernel body has the same
phase structure but the host-side time loop is replaced by a
`while (steps_done < total_iters)` loop in device code, with
`cg::this_grid().sync()` between phases. This drops the launch
count from S/K to exactly 1 and so removes ~10-30 us of launch +
queue-submission overhead per phase.

Persistent mode is only valid when the entire grid of blocks fits
*concurrently* on the device. v2 checks this at launch time using
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` and exits with a
clear error if `(blockCols * blockRows) > sm_count * blocks_per_sm`.
At B=32, K=4, A100 (108 SMs, 2 blocks/SM = 216 active blocks), the
maximum supported grid is `216 * small_b^2 = 216 * 24^2 ~= 130K
output cells`, i.e., grid_size around 360. So persistent mode is
useful for short runs at modest grids; for grid >= 1024 the
phase-loop mode is the right choice.

(This is a fundamental limitation of `cooperative_groups::this_grid()`,
not specific to our kernel; it's why most production-scale stencil
work in 2024-2026 uses *kernel chaining* + CUDA Graphs rather than
persistent + grid-sync. We expose both modes so the user can pick.)

### 5b.4 What v2 still leaves on the table

- **Warp specialization on H100** (Tawa, CGO '26; CUTLASS warp-spec
  GEMM). Producer warps would issue `cuda::memcpy_async` for the
  next phase's halo while consumer warps compute the current phase.
  Useful when halo-load latency is significant relative to compute,
  which on A100/H100 it is, but the implementation requires
  explicit `mbarrier` and named-barrier orchestration. We left a
  `HMV2_WARP_SPEC` macro hook in the kernel for a future patch.
- **TMA descriptors (sm_90)**. `cuda::aligned_size_t<16>` already
  causes the compiler to use the best `cp.async` width; explicit
  TMA via `__grid_constant__` descriptors with bulk-copy sizes
  would be the next step, but only on H100.
- **Auto-tuning (AN5D, STENCILGEN, Brick)**. AN5D auto-tunes the
  block shape and K per architecture. v2 fixes B=32 and exposes K
  as a coarse `--depth` flag. A full sweep with `--depth=4` and
  `--depth=8` plus block-shape variants is the next research step.

---

## 6. Summary table: changes vs. original

| Aspect                  | Original                            | v1 (Modern)                                            | v2 (SOTA)                                              |
|-------------------------|-------------------------------------|--------------------------------------------------------|---------------------------------------------------------|
| Block / tile size       | 16 x 16                             | 32 x 32                                                | 32 x 32                                                 |
| SMEM tiles              | 3 (T, P, T_t)                       | 2 (T double-buffered, P)                               | same as v1                                              |
| SMEM/block              | 3 KB                                | 12 KB                                                  | 12 KB + opt-in carveout=100                             |
| Halo load               | scalar, branch-guarded              | `cuda::memcpy_async` + `__ldg` (boundary)              | + `cuda::aligned_size_t<16>` (16-byte cp.async)         |
| Boundary clamping       | per-thread, per-iteration           | once at load time                                      | same as v1                                              |
| Inner-loop branches     | `IN_RANGE` per iter                 | single `active` predicate                              | same, plus `#pragma unroll` over compile-time K         |
| `__syncthreads()`/iter  | 2                                   | 1                                                      | 1                                                       |
| Pyramid depth K         | runtime, 1-4 typical                | runtime, 1-15                                          | **compile-time, K in {4, 8}** (AN5D)                    |
| Persistent kernel       | no                                  | no                                                     | **optional, `--persistent` + `cg::this_grid().sync()`** |
| Row stride              | `cols` (unaligned)                  | `round_up(cols, 128)`                                  | same                                                    |
| Read-only cache         | not used                            | via `__restrict__`/`__ldg`                             | same                                                    |
| Build flags             | inherited / sm_52                   | `-arch=sm_80`, `-O3 -use_fast_math`                    | same + `-rdc=true -lcudadevrt`                          |
| Timing                  | none                                | H2D / kernel / D2H (CUDA events) + E2E (chrono)        | same, plus `depth_K` and `persistent` fields            |
| Verification            | gold-file diff only                 | CPU reference + RMSE + max-abs-diff                    | same                                                    |
| CLI                     | 6 positional args                   | same 6 + `--cpu-verify`, `--json`, `--repeat=N`        | + `--depth={4,8}`, `--persistent`                       |
| Output file format      | `<idx>\t<temp>\n` row-major         | byte-identical                                         | byte-identical                                          |
| HBM bytes / output / S  | ~7.0 (B=16, ./run pyramid_height=2) | 3.96 (K=2)                                             | **1.25 (K=8)** -> 5.6x reduction vs. legacy ./run       |
