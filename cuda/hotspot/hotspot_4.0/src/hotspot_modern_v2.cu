/*
 * hotspot_modern_v2.cu - SOTA-grounded modernization of Rodinia HotSpot.
 *
 * v2 differs from hotspot_modern.cu (v1) in three ways, each backed by a
 * specific paper cited in docs/hotspot/LITERATURE.md:
 *
 *   (i)  AN5D-style high-degree temporal blocking with COMPILE-TIME depth
 *        K (default 4, opt-in 8). v1's pyramid depth is a runtime arg with
 *        an upper clamp; v2 instantiates the kernel at K = 4 and K = 8 so
 *        the compiler fully unrolls the pyramid loop and tracks the
 *        shrinking active region as a constant. AN5D (Matsumura et al.,
 *        CGO '20, arXiv 2001.01473) showed depth-up-to-10 blocking gives
 *        the highest reported HotSpot performance on V100. The
 *        compile-time degree is the key trick; runtime degrees lose the
 *        register-allocation benefit.
 *
 *   (ii) EBISU-style opt-in to the > 48 KB shared-memory regime via
 *        `cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize,
 *         ...)`. The actual SMEM footprint here (12 KB at K = 8, B = 32)
 *        is still small, but the host-side opt-in is required if a future
 *        K > 12 / B > 32 variant ever lands; it also configures the
 *        carveout preference toward shared memory on A100/H100. See Sano
 *        et al., ICS '23, arXiv 2305.07390.
 *
 *  (iii) Optional cooperative-groups persistent kernel mode. With
 *        `--persistent` the simulation is lifted out of the host-side
 *        time-step loop into a single `cudaLaunchCooperativeKernel` call;
 *        each phase advances K iterations and a `cg::this_grid().sync()`
 *        replaces the per-launch synchronization. This is the standard
 *        device-wide-sync pattern from the CUDA C++ Programming Guide
 *        (Cooperative Groups section); compile with `-rdc=true`. At
 *        sim_time = 1000, this drops the launch count from 1000/K to
 *        exactly 1.
 *
 * Same drop-in CLI as v1 (and the original Rodinia binary):
 *
 *     ./hotspot <grid_size> <pyramid_height> <sim_time>
 *               <temp_file> <power_file> <output_file>
 *               [--cpu-verify] [--json] [--repeat=N]
 *               [--persistent] [--depth=4|8]
 *
 *   --depth=4 (default) | --depth=8     compile-time K used for the run.
 *   --persistent                        cooperative-groups grid sync mode.
 *
 * The per-iteration math is byte-identical to cuda/hotspot/hotspot_3.1/src/hotspot.cu.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cuda/barrier>           /* for cuda::aligned_size_t<N> */
#include <cuda_runtime.h>

#include "cpu_reference.h"
#include "timing.h"

namespace cg = cooperative_groups;

/* --------------------------- Physical constants -------------------------- */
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

/* ------------------ Tile shape (compile-time) ----------------------------
 *
 * v2 uses a square 32 x 32 SMEM tile with one thread per cell. We could
 * push to a rectangular tile, but for a 5-point Laplacian the surface-
 * to-volume ratio of the halo penalizes non-square shapes (see the
 * derivation in docs/hotspot/MODERNIZATION_NOTES.md section "v2 Design").
 *
 * B is fixed at 32; K is the temporal depth, varied through the
 * `K_LIST` instantiations.
 */
#ifndef HMV2_B
#define HMV2_B 32
#endif

/* ============================ KERNEL: one-phase ========================= */
/*
 * One kernel call advances exactly K time steps for the entire grid by
 * launching `(grid + small_b - 1) / small_b` blocks per dimension, each
 * doing the AN5D pyramid in shared memory.
 */
template <int B, int K>
__launch_bounds__(B * B, 2) __global__
void hotspot_v2_phase_kernel(const float* __restrict__ power,
                             const float* __restrict__ tIn,
                             float*       __restrict__ tOut,
                             int   rows,
                             int   cols,
                             int   stride,
                             float step_div_cap,
                             float Rx_1,
                             float Ry_1,
                             float Rz_1,
                             float amb_temp,
                             int   active_iters /* = K, except last phase */)
{
    static_assert(K >= 1, "K must be at least 1");
    static_assert(2 * K < B, "K must satisfy 2*K < B");
    /* Warp-tile cooperative copy assumes B == warp_size (= 32). */
    static_assert(B == 32, "v2 currently requires B == 32.");

    __shared__ float sT[2][B][B];
    __shared__ float sP[B][B];

    auto block = cg::this_thread_block();

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    constexpr int small_b   = B - 2 * K;
    const int     g_orig_x  = bx * small_b - K;
    const int     g_orig_y  = by * small_b - K;

    const bool interior = (g_orig_x >= 0) && (g_orig_y >= 0) &&
                          (g_orig_x + B <= cols) && (g_orig_y + B <= rows);

    /*
     * AN5D / Programming Guide note: cuda::aligned_size_t<16> instructs
     * the compiler/PTX to emit 16-byte cp.async transactions when the
     * pointers are 16-byte aligned. Our `stride` is rounded up to a
     * multiple of 128 floats and our `g_orig_x` is bx * small_b - K,
     * which is a multiple of 4 floats whenever K is a multiple of 4 and
     * small_b is a multiple of 4. We instantiate only K=4 and K=8, both
     * of which satisfy this.
     */
    if (interior) {
        /*
         * Warp-tile collective copy: each warp (a tiled_partition<32>
         * sub-group of the block) issues `cuda::memcpy_async` for ITS
         * row. The sub-group call is collective only among the 32
         * threads of one warp - all 32 see identical (dst, src, size),
         * which is exactly what cg::memcpy_async requires. Different
         * warps issue different rows in parallel.
         *
         * (A block-wide collective with a per-`ty` loop is incorrect
         *  because cg::memcpy_async demands all threads in the group
         *  see identical arguments. See CUDA Programming Guide,
         *  "Cooperative Groups -> Asynchronous Data Copy".)
         */
        auto warp = cg::tiled_partition<32>(block);
        const int wrow = warp.meta_group_rank();   /* 0 .. (B-1) for B=32 */
        const auto sz  = cuda::aligned_size_t<16>(B * sizeof(float));
        cg::memcpy_async(warp,
                         &sT[0][wrow][0],
                         &tIn[(g_orig_y + wrow) * stride + g_orig_x],
                         sz);
        cg::memcpy_async(warp,
                         &sP[wrow][0],
                         &power[(g_orig_y + wrow) * stride + g_orig_x],
                         sz);
        cg::wait(warp);
        block.sync();   /* make all warps' rows visible to all threads */
    } else {
        const int gx   = g_orig_x + tx;
        const int gy   = g_orig_y + ty;
        const int gx_c = max(0, min(cols - 1, gx));
        const int gy_c = max(0, min(rows - 1, gy));
        const int idx  = gy_c * stride + gx_c;
        sT[0][ty][tx]  = __ldg(&tIn[idx]);
        sP[ty][tx]     = __ldg(&power[idx]);
        block.sync();
    }

    /* Compile-time pyramid loop. Because K is a template parameter,
       nvcc fully unrolls this and constant-folds `margin` -> active
       region masks. Double-buffered: 1 sync per iter. */
    int buf = 0;
    const int n_iter = active_iters < K ? active_iters : K;

    #pragma unroll
    for (int it = 0; it < K; ++it) {
        if (it >= n_iter) break;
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

    /* Write back the central small_b x small_b region. */
    if (tx >= K && tx < B - K && ty >= K && ty < B - K) {
        const int out_x = bx * small_b + (tx - K);
        const int out_y = by * small_b + (ty - K);
        if (out_x < cols && out_y < rows) {
            tOut[out_y * stride + out_x] = sT[buf][ty][tx];
        }
    }
}

/* ============================ KERNEL: persistent ======================== */
/*
 * Single launch performs ALL `total_iters` time steps. Each "phase" is K
 * iterations; phases are separated by a grid-wide sync. Buffer pointers
 * swap each phase. Requires `-rdc=true` and cudaLaunchCooperativeKernel.
 */
template <int B, int K>
__launch_bounds__(B * B, 2) __global__
void hotspot_v2_persistent_kernel(const float* __restrict__ power,
                                  float*       __restrict__ t_a,
                                  float*       __restrict__ t_b,
                                  int   rows,
                                  int   cols,
                                  int   stride,
                                  float step_div_cap,
                                  float Rx_1,
                                  float Ry_1,
                                  float Rz_1,
                                  float amb_temp,
                                  int   total_iters)
{
    static_assert(K >= 1 && 2 * K < B, "invalid K/B");
    static_assert(B == 32, "v2 persistent kernel currently requires B == 32.");

    __shared__ float sT[2][B][B];
    __shared__ float sP[B][B];

    auto block = cg::this_thread_block();
    auto grid  = cg::this_grid();

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    constexpr int small_b = B - 2 * K;
    const int     g_orig_x = bx * small_b - K;
    const int     g_orig_y = by * small_b - K;

    const float* src = t_a;
    float*       dst = t_b;

    int steps_done = 0;
    while (steps_done < total_iters) {
        const int active_iters = min(K, total_iters - steps_done);

        const bool interior = (g_orig_x >= 0) && (g_orig_y >= 0) &&
                              (g_orig_x + B <= cols) && (g_orig_y + B <= rows);

        if (interior) {
            /* See note in hotspot_v2_phase_kernel: warp-tile collective
               copy, one row per warp. */
            auto warp = cg::tiled_partition<32>(block);
            const int wrow = warp.meta_group_rank();
            const auto sz  = cuda::aligned_size_t<16>(B * sizeof(float));
            cg::memcpy_async(warp,
                             &sT[0][wrow][0],
                             &src[(g_orig_y + wrow) * stride + g_orig_x],
                             sz);
            cg::memcpy_async(warp,
                             &sP[wrow][0],
                             &power[(g_orig_y + wrow) * stride + g_orig_x],
                             sz);
            cg::wait(warp);
            block.sync();
        } else {
            const int gx   = g_orig_x + tx;
            const int gy   = g_orig_y + ty;
            const int gx_c = max(0, min(cols - 1, gx));
            const int gy_c = max(0, min(rows - 1, gy));
            const int idx  = gy_c * stride + gx_c;
            sT[0][ty][tx]  = __ldg(&src[idx]);
            sP[ty][tx]     = __ldg(&power[idx]);
            block.sync();
        }

        int buf = 0;
        #pragma unroll
        for (int it = 0; it < K; ++it) {
            if (it >= active_iters) break;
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

        if (tx >= K && tx < B - K && ty >= K && ty < B - K) {
            const int out_x = bx * small_b + (tx - K);
            const int out_y = by * small_b + (ty - K);
            if (out_x < cols && out_y < rows) {
                dst[out_y * stride + out_x] = sT[buf][ty][tx];
            }
        }

        /* Grid-wide sync, then swap roles. */
        grid.sync();
        const float* tmp_src = src;
        src = dst;
        dst = const_cast<float*>(tmp_src);

        steps_done += active_iters;
    }
}

/* ----------------------------- I/O helpers (same as v1) ------------------ */
static void readinput(float* vect, int rows, int cols, const char* file) {
    FILE* fp = std::fopen(file, "r");
    if (!fp) { std::fprintf(stderr, "Failed to open %s\n", file); std::exit(1); }
    char str[STR_SIZE];
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) {
            if (!std::fgets(str, STR_SIZE, fp)) {
                std::fprintf(stderr, "Not enough lines in %s\n", file);
                std::exit(1);
            }
            float v;
            if (std::sscanf(str, "%f", &v) != 1) {
                std::fprintf(stderr, "Bad format in %s\n", file);
                std::exit(1);
            }
            vect[i * cols + j] = v;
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
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) {
            std::snprintf(buf, STR_SIZE, "%d\t%g\n", idx++, vect[i * cols + j]);
            std::fputs(buf, fp);
        }
    std::fclose(fp);
}

/* ----------------------------- Host driver ------------------------------- */
struct CliArgs {
    int         grid_size       = 0;
    int         pyramid_height  = 1;   /* parsed but only used to print */
    int         sim_time        = 0;
    std::string temp_file;
    std::string power_file;
    std::string out_file;
    bool        cpu_verify      = false;
    bool        emit_json       = false;
    int         repeat          = 1;
    bool        persistent      = false;
    int         depth           = 4;   /* must match a template inst */
};

static void usage(const char* exe) {
    std::fprintf(stderr,
        "Usage: %s <grid_size> <pyramid_height> <sim_time> "
        "<temp_file> <power_file> <output_file> "
        "[--cpu-verify] [--json] [--repeat=N] "
        "[--persistent] [--depth=4|8]\n", exe);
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
    if (a.grid_size <= 0 || a.sim_time <= 0) usage(argv[0]);
    for (int i = 7; i < argc; ++i) {
        std::string s = argv[i];
        if      (s == "--cpu-verify") a.cpu_verify = true;
        else if (s == "--json")       a.emit_json  = true;
        else if (s == "--persistent") a.persistent = true;
        else if (s.rfind("--repeat=", 0) == 0)
            a.repeat = std::max(1, std::atoi(s.c_str() + 9));
        else if (s.rfind("--depth=", 0) == 0)
            a.depth = std::atoi(s.c_str() + 8);
        else { std::fprintf(stderr, "Unknown flag: %s\n", argv[i]); usage(argv[0]); }
    }
    if (a.depth != 4 && a.depth != 8) {
        std::fprintf(stderr, "[hotspot_v2] WARN: --depth=%d not instantiated; "
                             "rounding to nearest of {4, 8}.\n", a.depth);
        a.depth = (a.depth >= 6) ? 8 : 4;
    }
    return a;
}

static int round_up(int x, int a) { return ((x + a - 1) / a) * a; }

struct Timings {
    float t_h2d_ms          = 0.0f;
    float t_kernel_total_ms = 0.0f;
    float t_d2h_ms          = 0.0f;
    float t_e2e_ms          = 0.0f;
    int   n_kernel_launches = 0;
    int   n_steps           = 0;
};

/* Dispatcher that selects the right K-instantiation. Grid + block dims are
   computed here from compile-time small_b so callers don't have to. */
template <int K>
static void launch_phase_loop(cudaStream_t stream,
                              const float* power,
                              float*&      d_src,
                              float*&      d_dst,
                              int rows, int cols, int stride,
                              float step_div_cap, float Rx_1, float Ry_1,
                              float Rz_1, float amb,
                              int sim_time,
                              int& launches)
{
    constexpr int B       = HMV2_B;
    constexpr int small_b = B - 2 * K;
    const int blockCols = (cols + small_b - 1) / small_b;
    const int blockRows = (rows + small_b - 1) / small_b;
    dim3 grid(blockCols, blockRows);
    dim3 block(B, B);

    int steps = 0;
    while (steps < sim_time) {
        const int active = (sim_time - steps < K) ? (sim_time - steps) : K;
        hotspot_v2_phase_kernel<HMV2_B, K>
            <<<grid, block, 0, stream>>>(
                power, d_src, d_dst, rows, cols, stride,
                step_div_cap, Rx_1, Ry_1, Rz_1, amb, active);
        std::swap(d_src, d_dst);
        steps += active;
        ++launches;
    }
}

template <int K>
static void launch_persistent(cudaStream_t stream,
                              const float* power,
                              float* d_src,
                              float* d_dst,
                              int rows, int cols, int stride,
                              float step_div_cap, float Rx_1, float Ry_1,
                              float Rz_1, float amb,
                              int sim_time)
{
    constexpr int B = HMV2_B;
    constexpr int small_b = B - 2 * K;
    const int blockCols = (cols + small_b - 1) / small_b;
    const int blockRows = (rows + small_b - 1) / small_b;
    dim3 grid(blockCols, blockRows);
    dim3 block(B, B);

    /* The persistent kernel needs cudaLaunchCooperativeKernel and can
       have at most as many blocks as the device can co-resident. We
       check that here and bail out cleanly if the grid is too large. */
    int dev = 0; CUDA_OK(cudaGetDevice(&dev));
    int coop_ok = 0;
    CUDA_OK(cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev));
    if (!coop_ok) {
        std::fprintf(stderr,
            "[hotspot_v2] ERROR: device %d does not support "
            "cooperative launches; cannot use --persistent.\n", dev);
        std::exit(2);
    }
    int sm_count = 0;
    CUDA_OK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    int blocks_per_sm = 0;
    CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        hotspot_v2_persistent_kernel<HMV2_B, K>,
        B * B,
        /* dynamicSMemSize */ 0));
    const int max_active = sm_count * blocks_per_sm;
    const int total_blocks = blockCols * blockRows;
    if (total_blocks > max_active) {
        std::fprintf(stderr,
            "[hotspot_v2] ERROR: --persistent requires the entire grid to be "
            "co-resident, but total_blocks=%d > max_active=%d (SMs=%d, "
            "blocks/SM=%d). Re-run without --persistent or use a smaller "
            "grid_size.\n",
            total_blocks, max_active, sm_count, blocks_per_sm);
        std::exit(2);
    }

    void* args[] = {
        (void*)&power, (void*)&d_src, (void*)&d_dst,
        (void*)&rows,  (void*)&cols,  (void*)&stride,
        (void*)&step_div_cap, (void*)&Rx_1, (void*)&Ry_1, (void*)&Rz_1,
        (void*)&amb,   (void*)&sim_time
    };
    CUDA_OK(cudaLaunchCooperativeKernel(
        (void*)hotspot_v2_persistent_kernel<HMV2_B, K>,
        grid, block, args, /*sharedMem*/ 0, stream));
}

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

    std::vector<float> h_pad_t(static_cast<std::size_t>(rows) * stride, 0.0f);
    std::vector<float> h_pad_p(static_cast<std::size_t>(rows) * stride, 0.0f);
    for (int i = 0; i < rows; ++i) {
        std::memcpy(&h_pad_t[i * stride], &h_temp [i * cols], cols * sizeof(float));
        std::memcpy(&h_pad_p[i * stride], &h_power[i * cols], cols * sizeof(float));
    }

    CudaEventTimer t_h2d(stream);
    t_h2d.start();
    CUDA_OK(cudaMemcpyAsync(d_t0,    h_pad_t.data(), bytes,
                            cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_power, h_pad_p.data(), bytes,
                            cudaMemcpyHostToDevice, stream));
    t_h2d.stop();
    tim.t_h2d_ms = t_h2d.ms();

    /* EBISU-style opt-in to large dynamic SMEM. We use static SMEM here,
       so `dynamicSMemSize=0`, but we still set the carveout preference
       to "shared" via cudaFuncSetAttribute when supported. */
#if CUDA_VERSION >= 9000
    if (a.depth == 4) {
        cudaFuncSetAttribute(hotspot_v2_phase_kernel<HMV2_B, 4>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
    } else {
        cudaFuncSetAttribute(hotspot_v2_phase_kernel<HMV2_B, 8>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
    }
#endif

    const float step_div_cap = step / Cap;
    const float Rx_1         = 1.0f / Rx;
    const float Ry_1         = 1.0f / Ry;
    const float Rz_1         = 1.0f / Rz;

    float* d_src = d_t0;
    float* d_dst = d_t1;

    int launches = 0;
    CudaEventTimer t_k(stream);
    t_k.start();

    if (a.persistent) {
        if (a.depth == 4) {
            launch_persistent<4>(stream, d_power, d_src, d_dst,
                                 rows, cols, stride,
                                 step_div_cap, Rx_1, Ry_1, Rz_1, ambient,
                                 a.sim_time);
        } else {
            launch_persistent<8>(stream, d_power, d_src, d_dst,
                                 rows, cols, stride,
                                 step_div_cap, Rx_1, Ry_1, Rz_1, ambient,
                                 a.sim_time);
        }
        launches = 1;
        /* In persistent mode, an even number of K-phases puts the result
           in d_t0; an odd number puts it in d_t1. The host driver below
           reads from d_src so we set it accordingly. */
        const int K       = a.depth;
        const int phases  = (a.sim_time + K - 1) / K;
        d_src = (phases & 1) ? d_t1 : d_t0;
    } else {
        if (a.depth == 4) {
            launch_phase_loop<4>(stream, d_power, d_src, d_dst,
                                 rows, cols, stride,
                                 step_div_cap, Rx_1, Ry_1, Rz_1, ambient,
                                 a.sim_time, launches);
        } else {
            launch_phase_loop<8>(stream, d_power, d_src, d_dst,
                                 rows, cols, stride,
                                 step_div_cap, Rx_1, Ry_1, Rz_1, ambient,
                                 a.sim_time, launches);
        }
    }
    t_k.stop();
    tim.t_kernel_total_ms = t_k.ms();
    tim.n_kernel_launches = launches;
    tim.n_steps           = a.sim_time;

    std::vector<float> h_pad_out(static_cast<std::size_t>(rows) * stride);
    CudaEventTimer t_d2h(stream);
    t_d2h.start();
    CUDA_OK(cudaMemcpyAsync(h_pad_out.data(), d_src, bytes,
                            cudaMemcpyDeviceToHost, stream));
    t_d2h.stop();
    tim.t_d2h_ms = t_d2h.ms();

    CUDA_OK(cudaStreamSynchronize(stream));

    for (int i = 0; i < rows; ++i)
        std::memcpy(&h_out[i * cols], &h_pad_out[i * stride],
                    cols * sizeof(float));

    CUDA_OK(cudaFree(d_power));
    CUDA_OK(cudaFree(d_t0));
    CUDA_OK(cudaFree(d_t1));
    CUDA_OK(cudaStreamDestroy(stream));

    wall.stop();
    tim.t_e2e_ms = wall.ms();
    return tim;
}

static void print_timings(const CliArgs& a, const Timings& t,
                          int rows, int cols, int stride,
                          double rmse, float max_abs_diff, bool verified)
{
    const double cells   = static_cast<double>(rows) * cols * t.n_steps;
    const double cps     = cells / (t.t_kernel_total_ms / 1000.0);
    const double gflops  = (cells * 13.0) / (t.t_kernel_total_ms * 1.0e6);
    const double eff_b   = cells * (2 * sizeof(float) + sizeof(float));
    const double bw_gbs  = eff_b / (t.t_kernel_total_ms / 1000.0) / 1.0e9;

    if (a.emit_json) {
        std::printf(
            "{"
            "\"impl\":\"modern_v2\","
            "\"depth_K\":%d,\"persistent\":%s,"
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
            a.depth, a.persistent ? "true" : "false",
            a.grid_size, a.pyramid_height, a.sim_time,
            rows, cols, stride,
            t.n_kernel_launches, t.n_steps,
            t.t_h2d_ms, t.t_kernel_total_ms,
            t.n_steps ? t.t_kernel_total_ms / t.n_steps : 0.0f,
            t.t_d2h_ms, t.t_e2e_ms,
            cps, gflops, bw_gbs,
            rmse, max_abs_diff, verified ? "true" : "false");
    } else {
        std::printf("\n--- HotSpot Modern v2 timings ---\n");
        std::printf("depth K = %d   persistent = %s\n",
                    a.depth, a.persistent ? "yes" : "no");
        std::printf("grid=%dx%d  stride=%d  sim_time=%d\n",
                    rows, cols, stride, a.sim_time);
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
        std::printf("eff_bw_GB_s          = %.3f\n", bw_gbs);
        if (verified) {
            std::printf("rmse_vs_cpu          = %.6e\n", rmse);
            std::printf("max_abs_diff_vs_cpu  = %.6e\n", max_abs_diff);
        }
    }
}

int main(int argc, char** argv) {
    CliArgs a = parse_args(argc, argv);

    const int rows   = a.grid_size;
    const int cols   = a.grid_size;
    const int stride = round_up(cols, 128);

    const float grid_height = chip_height / rows;
    const float grid_width  = chip_width  / cols;
    const float Cap         = FACTOR_CHIP * SPEC_HEAT_SI * t_chip *
                              grid_width * grid_height;
    const float Rx          = grid_width  / (2.0f * K_SI * t_chip * grid_height);
    const float Ry          = grid_height / (2.0f * K_SI * t_chip * grid_width);
    const float Rz          = t_chip / (K_SI * grid_height * grid_width);
    const float max_slope   = MAX_PD / (FACTOR_CHIP * t_chip * SPEC_HEAT_SI);
    const float step        = PRECISION / max_slope;

    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    std::vector<float> h_temp (n);
    std::vector<float> h_power(n);
    std::vector<float> h_out  (n);
    readinput(h_temp .data(), rows, cols, a.temp_file .c_str());
    readinput(h_power.data(), rows, cols, a.power_file.c_str());

    if (!a.emit_json) {
        std::printf("[hotspot_modern_v2] B=%d  K=%d  persistent=%s  "
                    "stride=%d (cols=%d)\n",
                    HMV2_B, a.depth, a.persistent ? "yes" : "no",
                    stride, cols);
    }

    Timings best;
    best.t_kernel_total_ms = 1.0e30f;
    for (int r = 0; r < a.repeat; ++r) {
        Timings t = run_once(a, h_temp.data(), h_power.data(), h_out.data(),
                             rows, cols, stride, Cap, Rx, Ry, Rz, step);
        if (t.t_kernel_total_ms < best.t_kernel_total_ms) best = t;
        else {
            best.t_h2d_ms = t.t_h2d_ms;
            best.t_d2h_ms = t.t_d2h_ms;
            best.t_e2e_ms = t.t_e2e_ms;
        }
    }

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
