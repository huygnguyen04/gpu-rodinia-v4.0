/*
 * hotspot_modern.cu - Modernized CUDA implementation of the Rodinia HotSpot
 *                     2D thermal-stencil benchmark for Rodinia v4.0.
 *
 * Drop-in compatible with the original CLI / output file format defined in
 * cuda/hotspot/hotspot_3.1/src/hotspot.cu:
 *
 *     ./hotspot_v1 <grid_size> <pyramid_height> <sim_time>
 *                  <temp_file> <power_file> <output_file>
 *                  [--cpu-verify] [--json] [--repeat=N]
 *
 * Modernization summary (see docs/hotspot/MODERNIZATION_NOTES.md for the full writeup):
 *   - 32x32 block tile (1024 threads/block) with double-buffered shared memory
 *     for the pyramid temporal blocking loop -> 1 __syncthreads/iter instead
 *     of the 2 in the original.
 *   - cuda::memcpy_async (cooperative_groups) per-row halo loads on sm_80+
 *     for the interior fast path; scalar __ldg loads with clamp-to-edge for
 *     boundary blocks.
 *   - Padded row stride (multiple of 128 floats) -> aligned, coalesced
 *     global loads / stores.
 *   - Runtime-parametric pyramid height; same ghost-zone scheme as the
 *     original Rodinia kernel but with cleaner indexing and no inner-loop
 *     IN_RANGE branches.
 *   - Per-stage CUDA-event timing for H2D, kernel total, D2H, plus
 *     std::chrono end-to-end wall clock.
 *   - Optional CPU reference (in cpu_reference.h) with RMSE + max-abs-diff
 *     reporting.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cuda_runtime.h>

#include "cpu_reference.h"
#include "timing.h"

namespace cg = cooperative_groups;

/* ---------------------------- Physical constants -------------------------- */
#define MAX_PD       (3.0e6f)
#define PRECISION    0.001f
#define SPEC_HEAT_SI 1.75e6f
#define K_SI         100.0f
#define FACTOR_CHIP  0.5f

static const float t_chip      = 0.0005f;
static const float chip_height = 0.016f;
static const float chip_width  = 0.016f;
static const float ambient     = 80.0f;
static const int   STR_SIZE    = 256;

/* ------------------------------- Kernel ----------------------------------- */
/*
 * One thread per shared-memory cell (B x B), one block per non-overlapping
 * (B - 2*PY) x (B - 2*PY) output tile. Pyramid temporal blocking runs PY
 * iterations entirely in shared memory.
 */
#ifndef HM_BLOCK
#define HM_BLOCK 32
#endif

template <int B>
__launch_bounds__(B * B, 2) __global__
void hotspot_modern_kernel(const float* __restrict__ power,
                           const float* __restrict__ tIn,
                           float*       __restrict__ tOut,
                           int   rows,
                           int   cols,
                           int   stride,
                           int   PY,
                           float step_div_cap,
                           float Rx_1,
                           float Ry_1,
                           float Rz_1,
                           float amb_temp,
                           int   active_iters)
{
    /* The warp-tile cooperative copy below assumes B == 32 (= warp
       size on all current NVIDIA GPUs) so that each warp owns exactly
       one row of the shared-memory tile. Other B values would need a
       different cooperative-copy strategy. */
    static_assert(B == 32, "v1 currently requires B == 32; rebuild with "
                           "make BLOCK=32.");

    /* sT is double-buffered: read from sT[buf], write to sT[1-buf].
       This halves the __syncthreads() count vs. the original Rodinia
       kernel (which does two syncs per iteration). */
    __shared__ float sT[2][B][B];
    __shared__ float sP[B][B];

    auto block = cg::this_thread_block();

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int small_b   = B - 2 * PY;
    const int g_orig_x  = bx * small_b - PY;
    const int g_orig_y  = by * small_b - PY;

    /* Interior blocks can use cuda::memcpy_async without any clamping. */
    const bool interior = (g_orig_x >= 0) && (g_orig_y >= 0) &&
                          (g_orig_x + B <= cols) && (g_orig_y + B <= rows);

    if (interior) {
        /* Warp-tile collective copy: each warp issues cuda::memcpy_async
           for ITS row. cg::memcpy_async at block scope with a per-ty loop
           would be incorrect because the function requires all threads in
           the group to see identical (dst, src, size) arguments; using
           tiled_partition<32>(block) keeps one row -> one warp, all 32
           threads of which agree. */
        auto warp = cg::tiled_partition<32>(block);
        const int wrow = warp.meta_group_rank();
        const std::size_t row_bytes = static_cast<std::size_t>(B) * sizeof(float);
        cg::memcpy_async(warp,
                         &sT[0][wrow][0],
                         &tIn[(g_orig_y + wrow) * stride + g_orig_x],
                         row_bytes);
        cg::memcpy_async(warp,
                         &sP[wrow][0],
                         &power[(g_orig_y + wrow) * stride + g_orig_x],
                         row_bytes);
        cg::wait(warp);
        block.sync();
    } else {
        /* Boundary slow path: scalar load with clamp-to-edge. */
        const int gx   = g_orig_x + tx;
        const int gy   = g_orig_y + ty;
        const int gx_c = max(0, min(cols - 1, gx));
        const int gy_c = max(0, min(rows - 1, gy));
        const int idx  = gy_c * stride + gx_c;
        sT[0][ty][tx]  = __ldg(&tIn[idx]);
        sP[ty][tx]     = __ldg(&power[idx]);
        block.sync();
    }

    /* Pyramid temporal blocking. Each iter, the active region shrinks by 1
       on every side; values for the outer ring become stale but are never
       read again because subsequent iters only consume cells inside the
       previous iter's active region. */
    int       buf    = 0;
    const int n_iter = active_iters < PY ? active_iters : PY;

    for (int it = 0; it < n_iter; ++it) {
        const int  margin = it + 1;
        const bool active = (tx >= margin) && (tx <= B - 1 - margin) &&
                            (ty >= margin) && (ty <= B - 1 - margin);

        if (active) {
            const float c  = sT[buf][ty    ][tx    ];
            const float n  = sT[buf][ty - 1][tx    ];
            const float s  = sT[buf][ty + 1][tx    ];
            const float w  = sT[buf][ty    ][tx - 1];
            const float e  = sT[buf][ty    ][tx + 1];
            const float p  = sP[ty][tx];
            const float t_new =
                c + step_div_cap *
                        (p + (n + s - 2.0f * c) * Ry_1
                           + (w + e - 2.0f * c) * Rx_1
                           + (amb_temp - c) * Rz_1);
            sT[1 - buf][ty][tx] = t_new;
        }
        block.sync();
        buf = 1 - buf;
    }

    /* Write only the central (B-2*PY) x (B-2*PY) tile. */
    if (tx >= PY && tx < B - PY && ty >= PY && ty < B - PY) {
        const int out_x = bx * small_b + (tx - PY);
        const int out_y = by * small_b + (ty - PY);
        if (out_x < cols && out_y < rows) {
            tOut[out_y * stride + out_x] = sT[buf][ty][tx];
        }
    }
}

/* ----------------------------- I/O helpers -------------------------------- */
/* Same plain-text format as cuda/hotspot/hotspot_3.1/src/hotspot.cu : one float per line, */
/* row-major; output is "<index>\t<temp>\n".                                */
static void readinput(float* vect, int rows, int cols, const char* file) {
    FILE* fp = std::fopen(file, "r");
    if (!fp) { std::fprintf(stderr, "Failed to open %s\n", file); std::exit(1); }
    char str[STR_SIZE];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (!std::fgets(str, STR_SIZE, fp)) {
                std::fprintf(stderr, "Not enough lines in %s at (%d,%d)\n",
                             file, i, j);
                std::exit(1);
            }
            float v;
            if (std::sscanf(str, "%f", &v) != 1) {
                std::fprintf(stderr, "Bad format in %s at (%d,%d)\n",
                             file, i, j);
                std::exit(1);
            }
            vect[i * cols + j] = v;
        }
    }
    std::fclose(fp);
}

static void writeoutput(const float* vect, int rows, int cols,
                        const char* file)
{
    FILE* fp = std::fopen(file, "w");
    if (!fp) {
        std::fprintf(stderr, "Failed to open %s for writing\n", file);
        std::exit(1);
    }
    int idx = 0;
    char buf[STR_SIZE];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            std::snprintf(buf, STR_SIZE, "%d\t%g\n", idx++, vect[i * cols + j]);
            std::fputs(buf, fp);
        }
    }
    std::fclose(fp);
}

/* ----------------------------- Host driver -------------------------------- */
struct CliArgs {
    int         grid_size       = 0;
    int         pyramid_height  = 1;
    int         sim_time        = 0;
    std::string temp_file;
    std::string power_file;
    std::string out_file;
    bool        cpu_verify      = false;
    bool        emit_json       = false;
    int         repeat          = 1;
};

static void usage(const char* exe) {
    std::fprintf(stderr,
        "Usage: %s <grid_size> <pyramid_height> <sim_time> "
        "<temp_file> <power_file> <output_file> "
        "[--cpu-verify] [--json] [--repeat=N]\n", exe);
    std::exit(1);
}

static CliArgs parse_args(int argc, char** argv) {
    if (argc < 7) usage(argv[0]);
    CliArgs a;
    a.grid_size      = std::atoi(argv[1]);
    a.pyramid_height = std::atoi(argv[2]);
    a.sim_time       = std::atoi(argv[3]);
    a.temp_file      = argv[4];
    a.power_file     = argv[5];
    a.out_file       = argv[6];
    if (a.grid_size <= 0 || a.pyramid_height <= 0 || a.sim_time <= 0) usage(argv[0]);
    for (int i = 7; i < argc; ++i) {
        std::string s = argv[i];
        if      (s == "--cpu-verify") a.cpu_verify = true;
        else if (s == "--json")       a.emit_json  = true;
        else if (s.rfind("--repeat=", 0) == 0)
            a.repeat = std::max(1, std::atoi(s.c_str() + 9));
        else { std::fprintf(stderr, "Unknown flag: %s\n", argv[i]); usage(argv[0]); }
    }
    return a;
}

/* Pad row length up to a multiple of `align` floats so global loads start
   on a 128-byte boundary (best for sm_80+ HBM). */
static int round_up(int x, int a) { return ((x + a - 1) / a) * a; }

struct Timings {
    float t_h2d_ms          = 0.0f;
    float t_kernel_total_ms = 0.0f;
    float t_d2h_ms          = 0.0f;
    float t_e2e_ms          = 0.0f;
    int   n_kernel_launches = 0;
    int   n_steps           = 0;
};

static Timings run_once(const CliArgs& a,
                        const float*   h_temp,
                        const float*   h_power,
                        float*         h_out,
                        int            rows,
                        int            cols,
                        int            stride,
                        float          Cap,
                        float          Rx,
                        float          Ry,
                        float          Rz,
                        float          step)
{
    constexpr int B = HM_BLOCK;
    Timings tim;
    WallClock wall;
    wall.start();

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));

    const std::size_t bytes = static_cast<std::size_t>(rows) * stride * sizeof(float);
    float *d_power = nullptr, *d_t0 = nullptr, *d_t1 = nullptr;
    CUDA_OK(cudaMalloc(&d_power, bytes));
    CUDA_OK(cudaMalloc(&d_t0,    bytes));
    CUDA_OK(cudaMalloc(&d_t1,    bytes));

    /* Stage host buffers padded to (rows, stride). */
    std::vector<float> h_pad_t(static_cast<std::size_t>(rows) * stride, 0.0f);
    std::vector<float> h_pad_p(static_cast<std::size_t>(rows) * stride, 0.0f);
    for (int i = 0; i < rows; ++i) {
        std::memcpy(&h_pad_t[i * stride], &h_temp [i * cols], cols * sizeof(float));
        std::memcpy(&h_pad_p[i * stride], &h_power[i * cols], cols * sizeof(float));
    }

    /* H2D timing */
    CudaEventTimer t_h2d(stream);
    t_h2d.start();
    CUDA_OK(cudaMemcpyAsync(d_t0,    h_pad_t.data(), bytes,
                            cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_power, h_pad_p.data(), bytes,
                            cudaMemcpyHostToDevice, stream));
    t_h2d.stop();
    tim.t_h2d_ms = t_h2d.ms();

    /* Pyramid math: clamp pyramid_height so the active output tile is > 0.
       Each kernel call advances the simulation by min(PY, remaining) iters. */
    int PY = a.pyramid_height;
    if (PY > B / 2 - 1) {
        if (!a.emit_json) {
            std::fprintf(stderr,
                "[hotspot_modern] WARN: pyramid_height=%d clamped to %d "
                "(block size B=%d).\n", PY, B / 2 - 1, B);
        }
        PY = B / 2 - 1;
    }
    const int small_b   = B - 2 * PY;
    const int blockCols = (cols + small_b - 1) / small_b;
    const int blockRows = (rows + small_b - 1) / small_b;

    const float step_div_cap = step / Cap;
    const float Rx_1         = 1.0f / Rx;
    const float Ry_1         = 1.0f / Ry;
    const float Rz_1         = 1.0f / Rz;

    dim3 dimBlock(B, B);
    dim3 dimGrid(blockCols, blockRows);

    /* Cache config is hint-only on Ampere/Hopper but does not hurt. */
    cudaFuncSetCacheConfig(hotspot_modern_kernel<HM_BLOCK>,
                           cudaFuncCachePreferShared);

    float* d_src = d_t0;
    float* d_dst = d_t1;

    CudaEventTimer t_k(stream);
    t_k.start();
    int steps = 0;
    int launches = 0;
    while (steps < a.sim_time) {
        const int remaining = a.sim_time - steps;
        const int active = remaining < PY ? remaining : PY;
        hotspot_modern_kernel<HM_BLOCK><<<dimGrid, dimBlock, 0, stream>>>(
            d_power, d_src, d_dst, rows, cols, stride, PY,
            step_div_cap, Rx_1, Ry_1, Rz_1, ambient, active);
        std::swap(d_src, d_dst);
        steps    += active;
        launches += 1;
    }
    t_k.stop();
    tim.t_kernel_total_ms = t_k.ms();
    tim.n_kernel_launches = launches;
    tim.n_steps           = steps;

    /* D2H timing */
    std::vector<float> h_pad_out(static_cast<std::size_t>(rows) * stride);
    CudaEventTimer t_d2h(stream);
    t_d2h.start();
    CUDA_OK(cudaMemcpyAsync(h_pad_out.data(), d_src, bytes,
                            cudaMemcpyDeviceToHost, stream));
    t_d2h.stop();
    tim.t_d2h_ms = t_d2h.ms();

    CUDA_OK(cudaStreamSynchronize(stream));

    /* Strip stride padding back to (rows, cols). */
    for (int i = 0; i < rows; ++i)
        std::memcpy(&h_out[i * cols], &h_pad_out[i * stride], cols * sizeof(float));

    CUDA_OK(cudaFree(d_power));
    CUDA_OK(cudaFree(d_t0));
    CUDA_OK(cudaFree(d_t1));
    CUDA_OK(cudaStreamDestroy(stream));

    wall.stop();
    tim.t_e2e_ms = wall.ms();
    return tim;
}

static void print_timings(const CliArgs& a,
                          const Timings& t,
                          int            rows,
                          int            cols,
                          int            stride,
                          double         rmse,
                          float          max_abs_diff,
                          bool           verified)
{
    const double cells          = static_cast<double>(rows) * cols * t.n_steps;
    const double cps            = cells / (t.t_kernel_total_ms / 1000.0);
    const double gflops         = (cells * 13.0) /
                                  (t.t_kernel_total_ms * 1.0e6);  /* 13 FLOPs/cell */
    /* Effective bandwidth: per output cell we read (T,P)=2 floats and write
       1 float (output). Times sim_time iterations. (Reads from L2/L1 are
       not counted.) */
    const double eff_bytes      = cells * (2 * sizeof(float) + sizeof(float));
    const double eff_bw_gbs     = eff_bytes / (t.t_kernel_total_ms / 1000.0) / 1.0e9;

    if (a.emit_json) {
        std::printf(
            "{"
            "\"impl\":\"modern\","
            "\"grid\":%d,\"pyramid_height\":%d,\"sim_time\":%d,"
            "\"rows\":%d,\"cols\":%d,\"stride\":%d,"
            "\"n_kernel_launches\":%d,\"n_steps\":%d,"
            "\"t_h2d_ms\":%.4f,\"t_kernel_ms_total\":%.4f,"
            "\"t_kernel_ms_per_step\":%.6f,"
            "\"t_d2h_ms\":%.4f,\"t_e2e_ms\":%.4f,"
            "\"cells_per_sec\":%.3e,\"gflops\":%.3f,"
            "\"eff_bw_GB_s\":%.3f,"
            "\"rmse\":%.6e,\"max_abs_diff\":%.6e,\"verified\":%s"
            "}\n",
            a.grid_size, a.pyramid_height, a.sim_time,
            rows, cols, stride,
            t.n_kernel_launches, t.n_steps,
            t.t_h2d_ms, t.t_kernel_total_ms,
            (t.n_steps ? t.t_kernel_total_ms / t.n_steps : 0.0f),
            t.t_d2h_ms, t.t_e2e_ms,
            cps, gflops, eff_bw_gbs,
            rmse, max_abs_diff, verified ? "true" : "false");
    } else {
        std::printf("\n--- HotSpot Modern timings ---\n");
        std::printf("grid=%dx%d  stride=%d  pyramid_height=%d  sim_time=%d\n",
                    rows, cols, stride, a.pyramid_height, a.sim_time);
        std::printf("kernel launches: %d   total iterations: %d\n",
                    t.n_kernel_launches, t.n_steps);
        std::printf("t_h2d_ms             = %.4f\n", t.t_h2d_ms);
        std::printf("t_kernel_ms_total    = %.4f\n", t.t_kernel_total_ms);
        std::printf("t_kernel_ms_per_step = %.6f\n",
                    t.n_steps ? t.t_kernel_total_ms / t.n_steps : 0.0f);
        std::printf("t_d2h_ms             = %.4f\n", t.t_d2h_ms);
        std::printf("t_e2e_ms             = %.4f\n", t.t_e2e_ms);
        std::printf("cells_per_sec        = %.3e\n", cps);
        std::printf("gflops               = %.3f\n", gflops);
        std::printf("eff_bw_GB_s          = %.3f\n", eff_bw_gbs);
        if (verified) {
            std::printf("rmse_vs_cpu          = %.6e\n", rmse);
            std::printf("max_abs_diff_vs_cpu  = %.6e\n", max_abs_diff);
        }
    }
}

int main(int argc, char** argv) {
    CliArgs a = parse_args(argc, argv);

    /* HotSpot uses a square grid (grid_size x grid_size), see original
       cuda/hotspot/hotspot_3.1/src/hotspot.cu line 287. */
    const int rows   = a.grid_size;
    const int cols   = a.grid_size;
    const int stride = round_up(cols, 128);   /* 128-float = 512-byte aligned */

    /* Physical parameters (same as the original; lines 230-236). */
    const float grid_height = chip_height / rows;
    const float grid_width  = chip_width  / cols;
    const float Cap         = FACTOR_CHIP * SPEC_HEAT_SI * t_chip *
                              grid_width * grid_height;
    const float Rx          = grid_width  / (2.0f * K_SI * t_chip * grid_height);
    const float Ry          = grid_height / (2.0f * K_SI * t_chip * grid_width);
    const float Rz          = t_chip / (K_SI * grid_height * grid_width);
    const float max_slope   = MAX_PD / (FACTOR_CHIP * t_chip * SPEC_HEAT_SI);
    const float step        = PRECISION / max_slope;

    /* Read input files (unpadded). */
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    std::vector<float> h_temp (n);
    std::vector<float> h_power(n);
    std::vector<float> h_out  (n);
    readinput(h_temp .data(), rows, cols, a.temp_file .c_str());
    readinput(h_power.data(), rows, cols, a.power_file.c_str());

    if (!a.emit_json) {
        std::printf("[hotspot_modern] block=%dx%d  pyramid_height=%d  "
                    "stride=%d (cols=%d)\n",
                    HM_BLOCK, HM_BLOCK, a.pyramid_height, stride, cols);
    }

    /* Run the GPU pipeline a.repeat times and report the BEST kernel time
       (min) since H2D/D2H/end-to-end vary little; keep the LAST output. */
    Timings best;
    best.t_kernel_total_ms = 1.0e30f;
    for (int r = 0; r < a.repeat; ++r) {
        Timings t = run_once(a, h_temp.data(), h_power.data(), h_out.data(),
                             rows, cols, stride, Cap, Rx, Ry, Rz, step);
        if (t.t_kernel_total_ms < best.t_kernel_total_ms) best = t;
        else {
            /* keep best.t_kernel_total_ms but use the latest h2d/d2h/e2e */
            best.t_h2d_ms = t.t_h2d_ms;
            best.t_d2h_ms = t.t_d2h_ms;
            best.t_e2e_ms = t.t_e2e_ms;
        }
    }

    /* Optional CPU reference + RMSE. */
    double rmse_v        = 0.0;
    float  max_abs_diff_ = 0.0f;
    bool   verified      = false;
    if (a.cpu_verify) {
        std::vector<float> h_ref(n);
        HotspotPhysParams pp{step, Cap, Rx, Ry, Rz, ambient};
        hotspot_cpu_reference(h_power.data(), h_temp.data(), h_ref.data(),
                              rows, cols, a.sim_time, pp);
        rmse_v        = hotspot_rmse(h_out.data(), h_ref.data(), n);
        max_abs_diff_ = hotspot_max_abs_diff(h_out.data(), h_ref.data(), n);
        verified      = true;
    }

    writeoutput(h_out.data(), rows, cols, a.out_file.c_str());

    print_timings(a, best, rows, cols, stride, rmse_v, max_abs_diff_, verified);

    return 0;
}
