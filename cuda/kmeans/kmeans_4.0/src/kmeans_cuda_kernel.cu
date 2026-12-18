/**
 * Optimized CUDA K-Means Kernels
 *
 * Key optimizations from Krulis & Kratochvil (ICPP 2020):
 *   1. Shared memory caching of cluster centers (assignment step)
 *   2. Register caching: compute R_CLUSTERS distances simultaneously,
 *      loading each feature value ONCE per group (vs once per cluster)
 *   3. GPU-side centroid update using atomicAdd (eliminates CPU reduction)
 *   4. AtomicFine update: one thread per feature value for better occupancy
 *   5. GPU-side mean division kernel
 *   6. Fused assignment+update kernel (reduces global memory traffic)
 *   7. No constant memory limitation (arbitrary # clusters/features)
 *
 * Maintains Rodinia data layout: features stored column-major on device
 * (transposed via invert_mapping), clusters stored row-major.
 */

#ifndef _KMEANS_CUDA_KERNEL_OPT_H_
#define _KMEANS_CUDA_KERNEL_OPT_H_

#include <stdio.h>
#include <cuda.h>

#ifndef FLT_MAX
#define FLT_MAX 3.40282347e+38
#endif

/*
 * Number of cluster distances computed simultaneously per thread
 * using register caching (Paper Section 3.2.4, "Fixed" strategy).
 *
 * Each thread keeps R_CLUSTERS partial distance sums in registers,
 * loading each feature value from global memory ONCE per group.
 * This reduces global/shared memory traffic by a factor of R_CLUSTERS.
 *
 * Paper optimal: 32 (= warp size). Use 16 for safer register pressure.
 * Override at compile time: -DR_CLUSTERS=32
 */
#ifndef R_CLUSTERS
#define R_CLUSTERS 16
#endif

/*
 * Constant-memory buffer for cluster centers (fast path).
 * 8192 floats = 32 KB, leaves 32 KB of constant memory for other symbols.
 * Used by kmeansFusedConstPrivKernel when nclusters * nfeatures fits.
 */
#ifndef CONST_CLUSTERS_MAX_FLOATS
#define CONST_CLUSTERS_MAX_FLOATS 8192
#endif
__constant__ float c_clusters_buf[CONST_CLUSTERS_MAX_FLOATS];


/* =====================================================================
 * invert_mapping()
 * Transpose data from row-major [npoints][nfeatures] to column-major
 * [nfeatures][npoints] for coalesced global memory reads in SoA layout.
 * ===================================================================== */
__global__ void invert_mapping(float *input,
                               float *output,
                               int    npoints,
                               int    nfeatures)
{
    int point_id = threadIdx.x + blockDim.x * blockIdx.x;
    if (point_id < npoints) {
        for (int i = 0; i < nfeatures; i++)
            output[point_id + npoints * i] = input[point_id * nfeatures + i];
    }
}


/* =====================================================================
 * zeroAccumulatorsKernel()
 *
 * Fused per-iteration reset: zeros `new_centers` (k*d floats),
 * `new_centers_len` (k ints), and `delta` (1 int) in a single launch.
 *
 * Saves 2 kernel-launch overheads vs. three separate cudaMemsetAsyncs.
 * ===================================================================== */
__global__ void zeroAccumulatorsKernel(
    float* __restrict__ new_centers,
    int*   __restrict__ new_centers_len,
    int*   __restrict__ delta,
    int nc_floats,
    int nc_ints)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < nc_floats) {
        new_centers[tid] = 0.0f;
        return;
    }
    tid -= nc_floats;
    if (tid < nc_ints) {
        new_centers_len[tid] = 0;
        return;
    }
    if (tid == nc_ints) {
        *delta = 0;
    }
}


/* =====================================================================
 * kmeansFusedKernel()
 *
 * Fused assignment + update kernel with register caching.
 * Based on FusedFixed from Krulis (Section 4).
 *
 * Assignment phase:
 *   - Caches cluster centers in shared memory in tiles
 *   - Within each tile, processes R_CLUSTERS clusters simultaneously
 *   - Keeps R_CLUSTERS partial distance sums in registers
 *   - Loads each feature value ONCE from global memory per group
 *
 * Update phase (AtomicPoint -- natural fit for fused, Section 4):
 *   - Atomically accumulates feature sums for centroid update
 *   - Atomically counts membership changes (delta)
 *
 * Shared memory: [tile_k * nfeatures] floats for cluster center tile
 * ===================================================================== */
template<int R>
__global__ void kmeansFusedKernel(
    const float* __restrict__ features,        /* [nfeatures * npoints] column-major */
    const float* __restrict__ clusters_in,     /* [nclusters * nfeatures] row-major  */
    float*       __restrict__ new_centers,     /* [nclusters * nfeatures] accumulator */
    int*         __restrict__ new_centers_len, /* [nclusters] counts                 */
    int*         __restrict__ membership,      /* [npoints] in/out                   */
    int*         __restrict__ delta_d,         /* [1] atomic counter                 */
    int nfeatures,
    int npoints,
    int nclusters,
    int tile_k)
{
    extern __shared__ float shm_clusters[];

    int point_id = threadIdx.x + blockIdx.x * blockDim.x;

    float min_dist = FLT_MAX;
    int   best_cluster = 0;

    /* ---- Assignment phase with register caching (group width = R) ---- */
    for (int tile_start = 0; tile_start < nclusters; tile_start += tile_k) {
        int tile_end = tile_start + tile_k;
        if (tile_end > nclusters) tile_end = nclusters;
        int tile_size = tile_end - tile_start;

        /* Cooperatively load cluster center tile into shared memory */
        int total_elems = tile_size * nfeatures;
        for (int i = threadIdx.x; i < total_elems; i += blockDim.x) {
            shm_clusters[i] = clusters_in[tile_start * nfeatures + i];
        }
        __syncthreads();

        if (point_id < npoints) {
            /*
             * Register-cached distance computation (Paper Section 3.2.4):
             * Process R clusters at once. The inner loop loads each
             * feature value from global memory ONCE and reuses it across
             * all R partial distance accumulators.
             */
            int full_groups = tile_size / R;

            /* Full groups of R (compiler can fully unroll inner loop) */
            for (int g = 0; g < full_groups; g++) {
                int c = g * R;
                float dists[R];

                #pragma unroll
                for (int r = 0; r < R; r++)
                    dists[r] = 0.0f;

                for (int f = 0; f < nfeatures; f++) {
                    float pt_val = __ldg(&features[point_id + f * npoints]);
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        float diff = pt_val - shm_clusters[(c + r) * nfeatures + f];
                        dists[r] += diff * diff;
                    }
                }

                #pragma unroll
                for (int r = 0; r < R; r++) {
                    if (dists[r] < min_dist) {
                        min_dist = dists[r];
                        best_cluster = tile_start + c + r;
                    }
                }
            }

            /*
             * Tail: remaining clusters (< R). Swap loop nesting so each
             * feature is loaded ONCE per tail group; keep up to R partial
             * sums in registers. Critical for small k.
             */
            int tail_start = full_groups * R;
            int tail_size  = tile_size - tail_start;
            if (tail_size > 0) {
                float tdists[R];
                #pragma unroll
                for (int r = 0; r < R; r++)
                    tdists[r] = 0.0f;

                for (int f = 0; f < nfeatures; f++) {
                    float pt_val = __ldg(&features[point_id + f * npoints]);
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        if (r < tail_size) {
                            float diff = pt_val
                                       - shm_clusters[(tail_start + r) * nfeatures + f];
                            tdists[r] += diff * diff;
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < R; r++) {
                    if (r < tail_size && tdists[r] < min_dist) {
                        min_dist = tdists[r];
                        best_cluster = tile_start + tail_start + r;
                    }
                }
            }
        }
        __syncthreads();
    }

    /* ---- Update phase: atomic accumulation (AtomicPoint) ----
     *
     * Warp-aggregated atomics:
     *   - delta_d: one atomicAdd per warp (count of changed lanes)
     *   - new_centers_len: one atomicAdd per (warp, cluster) group via
     *     __match_any_sync (peers with identical best_cluster).
     *
     * Both require sm_70+ (__match_any_sync). Target is sm_80, so OK.
     * Large wins when k is small -- many lanes share best_cluster.
     */
    int changed = 0;
    if (point_id < npoints) {
        int old_cluster = membership[point_id];
        changed = (old_cluster != best_cluster) ? 1 : 0;
    }

    unsigned active_mask  = __ballot_sync(0xffffffff, point_id < npoints);
    unsigned changed_mask = __ballot_sync(0xffffffff, changed);

    int lane = threadIdx.x & 31;
    if (lane == 0 && changed_mask) {
        atomicAdd(delta_d, __popc(changed_mask));
    }

    if (point_id < npoints) {
        membership[point_id] = best_cluster;

        /* Group lanes by best_cluster within the warp; leader adds count */
        unsigned peers = __match_any_sync(active_mask, best_cluster);
        int leader_bit = __ffs(peers) - 1;
        if (lane == leader_bit) {
            atomicAdd(&new_centers_len[best_cluster], __popc(peers));
        }

        /* Feature accumulator: see kmeansFusedPrivatizedKernel for the
         * shared-memory privatized version that also reduces these atomics. */
        for (int f = 0; f < nfeatures; f++) {
            float val = __ldg(&features[point_id + f * npoints]);
            atomicAdd(&new_centers[best_cluster * nfeatures + f], val);
        }
    }
}


/* =====================================================================
 * kmeansFusedPrivatizedKernel()
 *
 * Variant of kmeansFusedKernel with shared-memory privatized centroid
 * accumulators. Used when all k*d cluster centers AND per-block
 * accumulators fit in shared memory (common for small/medium k*d).
 *
 * Collapses npoints*d global atomics into num_blocks*k*d global atomics.
 * Per-point work uses shared-memory atomicAdd (much faster than global).
 *
 * Shared memory layout (dynamic, contiguous):
 *   [ clusters_in (k*d floats) ][ local_sum (k*d floats) ][ local_cnt (k ints) ]
 *
 * Algorithmic ideas unchanged: same register-cached distance loop.
 * ===================================================================== */
template<int R>
__global__ void kmeansFusedPrivatizedKernel(
    const float* __restrict__ features,
    const float* __restrict__ clusters_in,
    float*       __restrict__ new_centers,
    int*         __restrict__ new_centers_len,
    int*         __restrict__ membership,
    int*         __restrict__ delta_d,
    int nfeatures,
    int npoints,
    int nclusters)
{
    extern __shared__ unsigned char raw_shm[];
    float* shm_clusters = (float*)raw_shm;
    float* shm_sum      = shm_clusters + (size_t)nclusters * nfeatures;
    int*   shm_cnt      = (int*)(shm_sum + (size_t)nclusters * nfeatures);

    int kd  = nclusters * nfeatures;
    int tid = threadIdx.x;
    int bdx = blockDim.x;

    /* Load all k clusters into shm; zero private sum/count */
    for (int i = tid; i < kd; i += bdx) {
        shm_clusters[i] = clusters_in[i];
        shm_sum[i] = 0.0f;
    }
    for (int i = tid; i < nclusters; i += bdx) {
        shm_cnt[i] = 0;
    }
    __syncthreads();

    int point_id = tid + blockIdx.x * bdx;
    float min_dist = FLT_MAX;
    int   best_cluster = 0;

    if (point_id < npoints) {
        int full_groups = nclusters / R;

        /* Full groups of R: inner loop fully unrolled */
        for (int g = 0; g < full_groups; g++) {
            int c = g * R;
            float dists[R];

            #pragma unroll
            for (int r = 0; r < R; r++) dists[r] = 0.0f;

            for (int f = 0; f < nfeatures; f++) {
                float pt_val = __ldg(&features[point_id + f * npoints]);
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    float diff = pt_val - shm_clusters[(c + r) * nfeatures + f];
                    dists[r] += diff * diff;
                }
            }

            #pragma unroll
            for (int r = 0; r < R; r++) {
                if (dists[r] < min_dist) {
                    min_dist = dists[r];
                    best_cluster = c + r;
                }
            }
        }

        /* Tail: swapped-loop form (one feature load per tail group) */
        int tail_start = full_groups * R;
        int tail_size  = nclusters - tail_start;
        if (tail_size > 0) {
            float tdists[R];
            #pragma unroll
            for (int r = 0; r < R; r++) tdists[r] = 0.0f;

            for (int f = 0; f < nfeatures; f++) {
                float pt_val = __ldg(&features[point_id + f * npoints]);
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    if (r < tail_size) {
                        float diff = pt_val
                                   - shm_clusters[(tail_start + r) * nfeatures + f];
                        tdists[r] += diff * diff;
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < R; r++) {
                if (r < tail_size && tdists[r] < min_dist) {
                    min_dist = tdists[r];
                    best_cluster = tail_start + r;
                }
            }
        }
    }

    /* ---- Warp-aggregated delta count ---- */
    int changed = 0;
    if (point_id < npoints) {
        int old_cluster = membership[point_id];
        changed = (old_cluster != best_cluster) ? 1 : 0;
    }
    unsigned active_mask  = __ballot_sync(0xffffffff, point_id < npoints);
    unsigned changed_mask = __ballot_sync(0xffffffff, changed);
    int lane = threadIdx.x & 31;
    if (lane == 0 && changed_mask) {
        atomicAdd(delta_d, __popc(changed_mask));
    }

    /* ---- Accumulate into shared-memory privates ---- */
    if (point_id < npoints) {
        membership[point_id] = best_cluster;

        unsigned peers = __match_any_sync(active_mask, best_cluster);
        int leader_bit = __ffs(peers) - 1;
        if (lane == leader_bit) {
            atomicAdd(&shm_cnt[best_cluster], __popc(peers));
        }

        for (int f = 0; f < nfeatures; f++) {
            float val = __ldg(&features[point_id + f * npoints]);
            atomicAdd(&shm_sum[best_cluster * nfeatures + f], val);
        }
    }

    __syncthreads();

    /* ---- Flush block-local sums and counts to global ---- */
    for (int i = tid; i < kd; i += bdx) {
        float v = shm_sum[i];
        if (v != 0.0f) {
            atomicAdd(&new_centers[i], v);
        }
    }
    for (int i = tid; i < nclusters; i += bdx) {
        int v = shm_cnt[i];
        if (v != 0) {
            atomicAdd(&new_centers_len[i], v);
        }
    }
}


/* =====================================================================
 * kmeansFusedConstPrivKernel()
 *
 * Cluster centers live in __constant__ memory (broadcast reads are free
 * when all lanes access the same index -- exactly the pattern here),
 * while the per-block centroid accumulators stay in shared memory.
 *
 * Compared to kmeansFusedPrivatizedKernel, this variant:
 *   - halves required shared memory (no cluster tile in smem),
 *   - relies on the constant-memory cache instead of smem broadcast.
 *
 * Prerequisite: host has copied clusters to c_clusters_buf before launch
 * and nclusters * nfeatures <= CONST_CLUSTERS_MAX_FLOATS.
 * ===================================================================== */
template<int R>
__global__ void kmeansFusedConstPrivKernel(
    const float* __restrict__ features,
    float*       __restrict__ new_centers,
    int*         __restrict__ new_centers_len,
    int*         __restrict__ membership,
    int*         __restrict__ delta_d,
    int nfeatures,
    int npoints,
    int nclusters)
{
    extern __shared__ unsigned char raw_shm[];
    float* shm_sum = (float*)raw_shm;
    int*   shm_cnt = (int*)(shm_sum + (size_t)nclusters * nfeatures);

    int kd  = nclusters * nfeatures;
    int tid = threadIdx.x;
    int bdx = blockDim.x;

    /* Zero private sum/count */
    for (int i = tid; i < kd; i += bdx) {
        shm_sum[i] = 0.0f;
    }
    for (int i = tid; i < nclusters; i += bdx) {
        shm_cnt[i] = 0;
    }
    __syncthreads();

    int point_id = tid + blockIdx.x * bdx;
    float min_dist = FLT_MAX;
    int   best_cluster = 0;

    if (point_id < npoints) {
        int full_groups = nclusters / R;

        for (int g = 0; g < full_groups; g++) {
            int c = g * R;
            float dists[R];

            #pragma unroll
            for (int r = 0; r < R; r++) dists[r] = 0.0f;

            for (int f = 0; f < nfeatures; f++) {
                float pt_val = __ldg(&features[point_id + f * npoints]);
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    float diff = pt_val - c_clusters_buf[(c + r) * nfeatures + f];
                    dists[r] += diff * diff;
                }
            }

            #pragma unroll
            for (int r = 0; r < R; r++) {
                if (dists[r] < min_dist) {
                    min_dist = dists[r];
                    best_cluster = c + r;
                }
            }
        }

        int tail_start = full_groups * R;
        int tail_size  = nclusters - tail_start;
        if (tail_size > 0) {
            float tdists[R];
            #pragma unroll
            for (int r = 0; r < R; r++) tdists[r] = 0.0f;

            for (int f = 0; f < nfeatures; f++) {
                float pt_val = __ldg(&features[point_id + f * npoints]);
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    if (r < tail_size) {
                        float diff = pt_val
                                   - c_clusters_buf[(tail_start + r) * nfeatures + f];
                        tdists[r] += diff * diff;
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < R; r++) {
                if (r < tail_size && tdists[r] < min_dist) {
                    min_dist = tdists[r];
                    best_cluster = tail_start + r;
                }
            }
        }
    }

    /* Warp-aggregated delta */
    int changed = 0;
    if (point_id < npoints) {
        int old_cluster = membership[point_id];
        changed = (old_cluster != best_cluster) ? 1 : 0;
    }
    unsigned active_mask  = __ballot_sync(0xffffffff, point_id < npoints);
    unsigned changed_mask = __ballot_sync(0xffffffff, changed);
    int lane = threadIdx.x & 31;
    if (lane == 0 && changed_mask) {
        atomicAdd(delta_d, __popc(changed_mask));
    }

    if (point_id < npoints) {
        membership[point_id] = best_cluster;

        unsigned peers = __match_any_sync(active_mask, best_cluster);
        int leader_bit = __ffs(peers) - 1;
        if (lane == leader_bit) {
            atomicAdd(&shm_cnt[best_cluster], __popc(peers));
        }

        for (int f = 0; f < nfeatures; f++) {
            float val = __ldg(&features[point_id + f * npoints]);
            atomicAdd(&shm_sum[best_cluster * nfeatures + f], val);
        }
    }

    __syncthreads();

    for (int i = tid; i < kd; i += bdx) {
        float v = shm_sum[i];
        if (v != 0.0f) {
            atomicAdd(&new_centers[i], v);
        }
    }
    for (int i = tid; i < nclusters; i += bdx) {
        int v = shm_cnt[i];
        if (v != 0) {
            atomicAdd(&new_centers_len[i], v);
        }
    }
}


/* =====================================================================
 * kmeansAssignmentShmKernel()
 *
 * Assignment-only kernel with register caching.
 * Same caching strategy as the fused kernel.
 * Used when SEPARATE_KERNELS is defined (for profiling each step).
 * ===================================================================== */
template<int R>
__global__ void kmeansAssignmentShmKernel(
    const float* __restrict__ features,
    const float* __restrict__ clusters,
    int*         __restrict__ membership,
    int*         __restrict__ delta_d,
    int nfeatures,
    int npoints,
    int nclusters,
    int tile_k)
{
    extern __shared__ float shm_clusters[];

    int point_id = threadIdx.x + blockIdx.x * blockDim.x;

    float min_dist = FLT_MAX;
    int   best_cluster = 0;

    for (int tile_start = 0; tile_start < nclusters; tile_start += tile_k) {
        int tile_end = tile_start + tile_k;
        if (tile_end > nclusters) tile_end = nclusters;
        int tile_size = tile_end - tile_start;

        int total_elems = tile_size * nfeatures;
        for (int i = threadIdx.x; i < total_elems; i += blockDim.x) {
            shm_clusters[i] = clusters[tile_start * nfeatures + i];
        }
        __syncthreads();

        if (point_id < npoints) {
            /* Full groups with register caching (group width = R) */
            int full_groups = tile_size / R;
            for (int g = 0; g < full_groups; g++) {
                int c = g * R;
                float dists[R];

                #pragma unroll
                for (int r = 0; r < R; r++)
                    dists[r] = 0.0f;

                for (int f = 0; f < nfeatures; f++) {
                    float pt_val = __ldg(&features[point_id + f * npoints]);
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        float diff = pt_val - shm_clusters[(c + r) * nfeatures + f];
                        dists[r] += diff * diff;
                    }
                }

                #pragma unroll
                for (int r = 0; r < R; r++) {
                    if (dists[r] < min_dist) {
                        min_dist = dists[r];
                        best_cluster = tile_start + c + r;
                    }
                }
            }

            /*
             * Tail: remaining clusters (< R), swapped-loop form.
             * See kmeansFusedKernel for rationale.
             */
            int tail_start = full_groups * R;
            int tail_size  = tile_size - tail_start;
            if (tail_size > 0) {
                float tdists[R];
                #pragma unroll
                for (int r = 0; r < R; r++)
                    tdists[r] = 0.0f;

                for (int f = 0; f < nfeatures; f++) {
                    float pt_val = __ldg(&features[point_id + f * npoints]);
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        if (r < tail_size) {
                            float diff = pt_val
                                       - shm_clusters[(tail_start + r) * nfeatures + f];
                            tdists[r] += diff * diff;
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < R; r++) {
                    if (r < tail_size && tdists[r] < min_dist) {
                        min_dist = tdists[r];
                        best_cluster = tile_start + tail_start + r;
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Warp-aggregated delta counting (sm_70+) */
    int changed = 0;
    if (point_id < npoints) {
        int old_cluster = membership[point_id];
        changed = (old_cluster != best_cluster) ? 1 : 0;
        membership[point_id] = best_cluster;
    }
    unsigned changed_mask = __ballot_sync(0xffffffff, changed);
    int lane = threadIdx.x & 31;
    if (lane == 0 && changed_mask) {
        atomicAdd(delta_d, __popc(changed_mask));
    }
}


/* =====================================================================
 * kmeansUpdateAtomicFineKernel()
 *
 * GPU-side centroid update using AtomicFine strategy (Section 3.3).
 * Each thread processes ONE feature value of ONE point.
 *
 * Launch with 2D grid: grid(ceil(npoints/blockDim.x), nfeatures)
 *   - blockIdx.y selects the feature dimension
 *   - threadIdx.x + blockIdx.x*blockDim.x selects the point
 *
 * This gives coalesced reads from column-major features (adjacent
 * threads read adjacent points for the same feature dimension).
 * Spawns n*d total work items -> better occupancy than AtomicPoint.
 *
 * Used when SEPARATE_KERNELS is defined.
 * ===================================================================== */
__global__ void kmeansUpdateAtomicFineKernel(
    const float* __restrict__ features,        /* [nfeatures * npoints] column-major */
    const int*   __restrict__ membership,
    float*       __restrict__ new_centers,     /* [nclusters * nfeatures] row-major  */
    int*         __restrict__ new_centers_len,
    int nfeatures,
    int npoints)
{
    int point_id = threadIdx.x + blockIdx.x * blockDim.x;
    int f = blockIdx.y;

    bool active     = (point_id < npoints) && (f < nfeatures);
    int  cluster_id = 0;

    if (active) {
        cluster_id = __ldg(&membership[point_id]);
        float val  = __ldg(&features[point_id + f * npoints]);
        atomicAdd(&new_centers[cluster_id * nfeatures + f], val);
    }

    /*
     * Only one feature plane (f == 0) counts membership.
     * Warp-aggregate the count atomic: lanes sharing a cluster issue
     * one atomicAdd per group, not one per lane.
     * Hoisted ballot so all 32 lanes participate (boundary-safe).
     */
    if (f == 0) {
        unsigned active_mask = __ballot_sync(0xffffffff, active);
        if (active) {
            unsigned peers = __match_any_sync(active_mask, cluster_id);
            int lane = threadIdx.x & 31;
            int leader_bit = __ffs(peers) - 1;
            if (lane == leader_bit) {
                atomicAdd(&new_centers_len[cluster_id], __popc(peers));
            }
        }
    }
}


/* =====================================================================
 * kmeansDivideMeansKernel()
 *
 * Computes new cluster centroids:
 *   clusters[c*d + f] = new_centers[c*d + f] / new_centers_len[c]
 *
 * 2D grid launch: grid(ceil(nfeatures/BLOCK), nclusters)
 *   - blockIdx.y selects the cluster
 *   - threadIdx.x + blockIdx.x*blockDim.x selects the feature dim
 *
 * Benefits vs. 1D layout:
 *   - No integer division to recover cluster id.
 *   - new_centers_len[c] is read once per cluster (shared in a warp),
 *     then used as a reciprocal multiplication for every feature.
 * ===================================================================== */
__global__ void kmeansDivideMeansKernel(
    float*       __restrict__ clusters,
    const float* __restrict__ new_centers,
    const int*   __restrict__ new_centers_len,
    int nfeatures,
    int nclusters)
{
    int f = threadIdx.x + blockIdx.x * blockDim.x;
    int c = blockIdx.y;

    if (f < nfeatures && c < nclusters) {
        int count = new_centers_len[c];
        if (count > 0) {
            /* Reciprocal multiplication (safe under -use_fast_math) */
            float inv_count = 1.0f / (float)count;
            int idx = c * nfeatures + f;
            clusters[idx] = new_centers[idx] * inv_count;
        }
        /* If count == 0 (empty cluster), keep previous centroid value */
    }
}


#endif /* _KMEANS_CUDA_KERNEL_OPT_H_ */
