/**
 * Optimized CUDA K-Means Host Code
 *
 * Key changes from original Rodinia:
 *   - Split allocation: features transposed ONCE, cluster buffers per k-value
 *   - Centroid update (reduction) moved entirely to GPU via atomic operations
 *   - Mean division computed on GPU (no CPU loop)
 *   - Fused kernel option: assignment + update in a single launch
 *   - Register caching: R_CLUSTERS distances computed simultaneously
 *   - AtomicFine update: one thread per feature value (separate kernels path)
 *   - Clusters stay on device between iterations (no redundant H<->D copies)
 *   - Only delta is copied back per iteration; clusters/membership at the end
 *   - Dynamic shared memory for cluster center caching (no constant memory limit)
 *   - Configurable block sizes for different kernel types
 *   - Proper CUDA error checking throughout
 *
 * Maintains full compatibility with Rodinia input format and file structure.
 */

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <cuda.h>

/*
 * Configurable block sizes.
 * Assignment kernels: 256 (register-intensive, Paper Section 3.1)
 * Update/divide kernels: 1024 (simple code, benefits from higher occupancy)
 * Override at compile time: -DBLOCK_SIZE_ASSIGN=512
 */
#ifndef BLOCK_SIZE_ASSIGN
#define BLOCK_SIZE_ASSIGN 256
#endif
#ifndef BLOCK_SIZE_UPDATE
#define BLOCK_SIZE_UPDATE 1024
#endif
#ifndef BLOCK_SIZE_DIVIDE
#define BLOCK_SIZE_DIVIDE 1024
#endif

/*
 * Kernel selection:
 *   Default: fused kernel (assignment + update in one launch)
 *   Define SEPARATE_KERNELS to use separate assignment + AtomicFine update
 *   Separate mode is useful for profiling each step individually.
 */
/* #define SEPARATE_KERNELS */

#include "kmeans_cuda_kernel.cu"

extern "C"
int setup(int argc, char** argv);

/*
 * Pick the group width R for the register-cached assignment kernel.
 * Largest power-of-two less than or equal to min(nclusters, 32).
 * For small k this avoids wasted tail work and reduces register pressure.
 */
static inline int pickRclusters(int nclusters)
{
    int cap = (nclusters < 32) ? nclusters : 32;
    if (cap <= 1)  return 1;
    if (cap <  4)  return 2;
    if (cap <  8)  return 4;
    if (cap < 16)  return 8;
    if (cap < 32)  return 16;
    return 32;
}

/* ---- CUDA error checking macro ---- */
#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)


/* ==================================================================
 * Device arrays
 * ================================================================== */

/* Feature data (allocated once, persists across entire k-sweep) */
static float *feature_d        = NULL;  /* [nfeatures * npoints] column-major */
static int    stored_npoints   = 0;

/* Cluster-related arrays (allocated per cluster count) */
static float *clusters_d       = NULL;  /* [nclusters * nfeatures] row-major   */
static float *new_centers_d    = NULL;  /* [nclusters * nfeatures] accumulator */
static int   *new_centers_len_d = NULL; /* [nclusters] cluster sizes           */
static int   *membership_d     = NULL;  /* [npoints] cluster assignments       */
static int   *delta_d          = NULL;  /* [1] atomic delta counter            */

/* Pinned host buffer for fast delta readback (one-time alloc) */
static int        *delta_host_pinned = NULL;
static cudaStream_t iter_stream       = 0;

/* Cached device properties */
static int   cached_max_shm = 0;
/* Cached device address of the __constant__ cluster buffer (for capturable
 * cudaMemcpyAsync instead of cudaMemcpyToSymbolAsync). */
static void *c_clusters_ptr = NULL;

/*
 * CUDA Graph cache for the iteration body.
 * Captured lazily on the first iteration after allocateClusterBuffers(),
 * and destroyed in deallocateClusterBuffers(). Removes kernel-launch
 * overhead for the repeated convergence loop.
 */
static cudaGraph_t      iter_graph       = 0;
static cudaGraphExec_t  iter_graph_exec  = 0;
static bool             iter_graph_valid = false;
static int              iter_graph_k = -1, iter_graph_d = -1, iter_graph_n = -1;


/* =====================================================================
 * Shared-memory opt-in (Volta+)
 *
 * By default a kernel may only use 48 KB of *dynamic* shared memory per
 * block, even though A100 offers 163 KB and H100 227 KB. Using more needs
 * an explicit per-kernel cudaFuncAttributeMaxDynamicSharedMemorySize.
 * We raise the limit on every templated kernel that takes dynamic shmem
 * and record the smallest resulting limit in cached_max_shm, so the tile
 * size and the privatized/const-path checks below can use the full
 * on-chip capacity. Build with -DKMEANS_SHM_OPTIN=0 to keep the legacy
 * 48 KB limit (e.g. for an A/B occupancy comparison).
 * ===================================================================== */
#ifndef KMEANS_SHM_OPTIN
#define KMEANS_SHM_OPTIN 1
#endif

template <typename KernelT>
static void optInDynamicShm(KernelT kernel, int optin_bytes, int *min_dyn)
{
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    int max_dyn = optin_bytes - (int)attr.sharedSizeBytes;  /* minus static */
    CUDA_CHECK(cudaFuncSetAttribute(kernel,
               cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn));
    if (max_dyn < *min_dyn) *min_dyn = max_dyn;
}

template <int R>
static void optInAllForR(int optin_bytes, int *min_dyn)
{
#ifdef SEPARATE_KERNELS
    optInDynamicShm(kmeansAssignmentShmKernel<R>,  optin_bytes, min_dyn);
#else
    optInDynamicShm(kmeansFusedKernel<R>,          optin_bytes, min_dyn);
    optInDynamicShm(kmeansFusedPrivatizedKernel<R>, optin_bytes, min_dyn);
    optInDynamicShm(kmeansFusedConstPrivKernel<R>, optin_bytes, min_dyn);
#endif
}

static int configureSharedMemory(const cudaDeviceProp &props)
{
    int legacy = (int)props.sharedMemPerBlock;           /* 48 KB */
#if KMEANS_SHM_OPTIN
    int optin  = (int)props.sharedMemPerBlockOptin;      /* 163/227 KB */
    if (optin <= legacy) return legacy;                  /* pre-Volta */
    int min_dyn = optin;
    optInAllForR<1>(optin, &min_dyn);
    optInAllForR<2>(optin, &min_dyn);
    optInAllForR<4>(optin, &min_dyn);
    optInAllForR<8>(optin, &min_dyn);
    optInAllForR<16>(optin, &min_dyn);
    optInAllForR<32>(optin, &min_dyn);
    return min_dyn;
#else
    return legacy;
#endif
}


/* =====================================================================
 * allocateFeatures()
 * Allocate device memory for features and transpose to column-major.
 * Called ONCE before the k-sweep in cluster.c.
 * ===================================================================== */
extern "C"
void allocateFeatures(int npoints, int nfeatures, float **features)
{
    /* Query and cache device properties */
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
    cached_max_shm = configureSharedMemory(props);

    /* Cache the device address of c_clusters_buf so we can use
     * cudaMemcpyAsync (cleanly capturable by CUDA Graph). */
    if (c_clusters_ptr == NULL) {
        CUDA_CHECK(cudaGetSymbolAddress(&c_clusters_ptr, c_clusters_buf));
    }

    stored_npoints = npoints;

    /* Temporary: row-major features on device */
    float *feature_flipped_d = NULL;
    CUDA_CHECK(cudaMalloc((void**)&feature_flipped_d,
                          (size_t)npoints * nfeatures * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(feature_flipped_d, features[0],
                          (size_t)npoints * nfeatures * sizeof(float),
                          cudaMemcpyHostToDevice));

    /* Column-major features on device */
    CUDA_CHECK(cudaMalloc((void**)&feature_d,
                          (size_t)npoints * nfeatures * sizeof(float)));

    /* Transpose kernel */
    int inv_blocks = (npoints + BLOCK_SIZE_ASSIGN - 1) / BLOCK_SIZE_ASSIGN;
    invert_mapping<<<inv_blocks, BLOCK_SIZE_ASSIGN>>>(
        feature_flipped_d, feature_d, npoints, nfeatures);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Free temporary row-major copy (saves device memory) */
    CUDA_CHECK(cudaFree(feature_flipped_d));
}


/* =====================================================================
 * deallocateFeatures()
 * Free feature data from device. Called once after k-sweep.
 * ===================================================================== */
extern "C"
void deallocateFeatures(void)
{
    if (feature_d) { cudaFree(feature_d); feature_d = NULL; }
    stored_npoints = 0;
}


/* =====================================================================
 * allocateClusterBuffers()
 * Allocate cluster-related device memory. Called once per k-value.
 * ===================================================================== */
extern "C"
void allocateClusterBuffers(int npoints, int nfeatures, int nclusters)
{
    CUDA_CHECK(cudaMalloc((void**)&clusters_d,
                          (size_t)nclusters * nfeatures * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&new_centers_d,
                          (size_t)nclusters * nfeatures * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&new_centers_len_d,
                          (size_t)nclusters * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&membership_d,
                          (size_t)npoints * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&delta_d, sizeof(int)));

    /* Pinned host buffer + dedicated stream for fast D->H delta readback.
     * Allocated once per k-value; reused across the convergence loop. */
    if (delta_host_pinned == NULL) {
        CUDA_CHECK(cudaHostAlloc((void**)&delta_host_pinned,
                                 sizeof(int), cudaHostAllocDefault));
    }
    if (iter_stream == 0) {
        CUDA_CHECK(cudaStreamCreate(&iter_stream));
    }
}


/* =====================================================================
 * deallocateClusterBuffers()
 * Free cluster-related device memory.
 * ===================================================================== */
extern "C"
void deallocateClusterBuffers(void)
{
    /* Destroy cached graph first -- it references the device buffers below */
    if (iter_graph_valid) {
        cudaGraphExecDestroy(iter_graph_exec);
        cudaGraphDestroy(iter_graph);
        iter_graph_valid = false;
        iter_graph = 0;
        iter_graph_exec = 0;
        iter_graph_k = iter_graph_d = iter_graph_n = -1;
    }

    if (clusters_d)        { cudaFree(clusters_d);        clusters_d        = NULL; }
    if (new_centers_d)     { cudaFree(new_centers_d);     new_centers_d     = NULL; }
    if (new_centers_len_d) { cudaFree(new_centers_len_d); new_centers_len_d = NULL; }
    if (membership_d)      { cudaFree(membership_d);      membership_d      = NULL; }
    if (delta_d)           { cudaFree(delta_d);           delta_d           = NULL; }

    if (delta_host_pinned) {
        cudaFreeHost(delta_host_pinned);
        delta_host_pinned = NULL;
    }
    if (iter_stream) {
        cudaStreamDestroy(iter_stream);
        iter_stream = 0;
    }
}


/* =====================================================================
 * main()
 * ===================================================================== */
int main(int argc, char** argv)
{
    int device_count;
    cudaGetDeviceCount(&device_count);
    int device_id = 0;
    cudaSetDevice(device_id);

    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, device_id);
    printf("Using GPU %d: %s (SM %d.%d, %d KB shared mem/block, "
           "%d KB usable after opt-in)\n",
           device_id, props.name, props.major, props.minor,
           (int)props.sharedMemPerBlock / 1024,
           configureSharedMemory(props) / 1024);
    printf("Register caching: adaptive R in {1,2,4,8,16,32} "
           "(default compile-time R_CLUSTERS=%d)\n", R_CLUSTERS);
#ifdef SEPARATE_KERNELS
    printf("Kernel mode: SEPARATE (assignment + AtomicFine update)\n");
#else
    printf("Kernel mode: FUSED (assignment + AtomicPoint update)\n");
#endif

    setup(argc, argv);
    return 0;
}


/* =====================================================================
 * uploadClusters()
 * Copy initial cluster centers from host to device and reset membership.
 * Called once before the convergence loop in kmeans_clustering.c.
 * ===================================================================== */
extern "C"
void uploadClusters(float **clusters, int nfeatures, int nclusters)
{
    CUDA_CHECK(cudaMemcpyAsync(clusters_d, clusters[0],
                               (size_t)nclusters * nfeatures * sizeof(float),
                               cudaMemcpyHostToDevice, iter_stream));

    /* Reset membership to -1 for fresh clustering run */
    CUDA_CHECK(cudaMemsetAsync(membership_d, 0xFF,
                               (size_t)stored_npoints * sizeof(int),
                               iter_stream));
    CUDA_CHECK(cudaStreamSynchronize(iter_stream));
}


/* =====================================================================
 * kmeansCudaIteration()
 *
 * Performs one k-means iteration entirely on the GPU:
 *   1. Zeros accumulation buffers and delta counter
 *   2. Launches fused kernel (or separate assignment + update kernels)
 *   3. Launches divide kernel to compute new centroids
 *   4. Copies only delta back to host (clusters stay on device!)
 *
 * Clusters remain on device between iterations -- the divide kernel
 * writes new centroids to clusters_d, which the next iteration reads
 * directly. This eliminates the per-iteration H<->D cluster copies
 * that the original Rodinia performed.
 *
 * Returns: delta (number of membership changes)
 * ===================================================================== */
extern "C"
int kmeansCudaIteration(int nfeatures, int npoints, int nclusters)
{
    /* ---- Pick runtime R (register-caching group width) ---- */
    int rc = pickRclusters(nclusters);

    /* ---- Compute shared memory tile size ---- */
    int bytes_per_cluster = nfeatures * (int)sizeof(float);
    int tile_k = cached_max_shm / bytes_per_cluster;
    if (tile_k > nclusters) tile_k = nclusters;
    if (tile_k < 1) tile_k = 1;

    /* Round down to multiple of R for efficient register caching */
    if (tile_k >= rc) {
        tile_k = (tile_k / rc) * rc;
    }
    int shm_size = tile_k * bytes_per_cluster;

    int num_blocks_assign = (npoints + BLOCK_SIZE_ASSIGN - 1) / BLOCK_SIZE_ASSIGN;

    /*
     * CUDA Graph: capture the full iteration body on the first call
     * for this (k, d, n) configuration, then replay on every subsequent
     * iteration to eliminate kernel-launch overhead from the hot loop.
     */
    bool need_capture = !iter_graph_valid
                    ||  iter_graph_k != nclusters
                    ||  iter_graph_d != nfeatures
                    ||  iter_graph_n != npoints;

    if (need_capture && iter_graph_valid) {
        cudaGraphExecDestroy(iter_graph_exec);
        cudaGraphDestroy(iter_graph);
        iter_graph_valid = false;
        iter_graph = 0;
        iter_graph_exec = 0;
    }

    if (need_capture) {
        CUDA_CHECK(cudaStreamBeginCapture(iter_stream,
                                          cudaStreamCaptureModeGlobal));
    }

    /* ---- Zero out accumulators with a single fused kernel launch ----
     * Replaces three cudaMemsetAsync calls to avoid launch overhead.
     */
    {
        int nc_floats = nclusters * nfeatures;
        int nc_ints   = nclusters;
        int zero_total = nc_floats + nc_ints + 1;
        int zero_block = 256;
        int zero_blocks = (zero_total + zero_block - 1) / zero_block;
        zeroAccumulatorsKernel<<<zero_blocks, zero_block, 0, iter_stream>>>(
            new_centers_d, new_centers_len_d, delta_d,
            nc_floats, nc_ints);
    }

#ifdef SEPARATE_KERNELS
    /* ================================================================
     * Separate path: assignment + AtomicFine update
     * Better for profiling and when d is large.
     * ================================================================ */

    /* Templated assignment-only kernel; R selected at runtime */
    #define DISPATCH_ASSIGN(RVAL) \
        kmeansAssignmentShmKernel<RVAL><<<num_blocks_assign, BLOCK_SIZE_ASSIGN, shm_size, iter_stream>>>( \
            feature_d, clusters_d, membership_d, delta_d, \
            nfeatures, npoints, nclusters, tile_k)

    switch (rc) {
        case 32: DISPATCH_ASSIGN(32); break;
        case 16: DISPATCH_ASSIGN(16); break;
        case 8:  DISPATCH_ASSIGN(8);  break;
        case 4:  DISPATCH_ASSIGN(4);  break;
        case 2:  DISPATCH_ASSIGN(2);  break;
        default: DISPATCH_ASSIGN(1);  break;
    }
    #undef DISPATCH_ASSIGN

    /* Update kernel (AtomicFine: 2D grid, one thread per feature value)
     * Paper Section 3.3: AtomicFine outperforms AtomicPoint in virtually
     * all configurations due to better occupancy and access patterns. */
    int update_blocks_x = (npoints + BLOCK_SIZE_UPDATE - 1) / BLOCK_SIZE_UPDATE;
    dim3 grid_update(update_blocks_x, nfeatures);
    kmeansUpdateAtomicFineKernel<<<grid_update, BLOCK_SIZE_UPDATE, 0, iter_stream>>>(
        feature_d, membership_d, new_centers_d, new_centers_len_d,
        nfeatures, npoints);

#else
    /* ================================================================
     * Fused path: assignment + update in a single kernel launch.
     *
     * Prefer the privatized variant when everything fits in shared
     * memory -- it collapses npoints*d global atomics into
     * num_blocks*k*d, a large win for small/medium k*d (the common case).
     *
     * Otherwise fall back to the tiled AtomicPoint kernel.
     *
     * Both kernels are templated on R (register-cache group width),
     * picked adaptively from the current k.
     * ================================================================ */

    size_t priv_shm_bytes = (size_t)nclusters * nfeatures * sizeof(float) * 2
                          + (size_t)nclusters * sizeof(int);

    /* Constant-memory + privatized-shmem fast path:
     *   - clusters fit in __constant__ (k*d <= CONST_CLUSTERS_MAX_FLOATS)
     *   - private sum+cnt fit in shared memory
     */
    size_t const_shm_bytes = (size_t)nclusters * nfeatures * sizeof(float)
                           + (size_t)nclusters * sizeof(int);
    int kd_elems = nclusters * nfeatures;

    if (kd_elems <= CONST_CLUSTERS_MAX_FLOATS
        && (int)const_shm_bytes <= cached_max_shm
        && nclusters <= npoints) {
        /* Copy clusters into constant memory once per iteration.
         * Use cudaMemcpyAsync on the cached symbol address to ensure
         * the op is cleanly recorded in the captured CUDA graph. */
        CUDA_CHECK(cudaMemcpyAsync(
            c_clusters_ptr, clusters_d,
            (size_t)kd_elems * sizeof(float),
            cudaMemcpyDeviceToDevice, iter_stream));

        #define DISPATCH_CONST(RVAL) \
            kmeansFusedConstPrivKernel<RVAL><<<num_blocks_assign, BLOCK_SIZE_ASSIGN, \
                                               (int)const_shm_bytes, iter_stream>>>( \
                feature_d, new_centers_d, new_centers_len_d, \
                membership_d, delta_d, \
                nfeatures, npoints, nclusters)

        switch (rc) {
            case 32: DISPATCH_CONST(32); break;
            case 16: DISPATCH_CONST(16); break;
            case 8:  DISPATCH_CONST(8);  break;
            case 4:  DISPATCH_CONST(4);  break;
            case 2:  DISPATCH_CONST(2);  break;
            default: DISPATCH_CONST(1);  break;
        }
        #undef DISPATCH_CONST
    } else if ((int)priv_shm_bytes <= cached_max_shm && nclusters <= npoints) {
        #define DISPATCH_PRIV(RVAL) \
            kmeansFusedPrivatizedKernel<RVAL><<<num_blocks_assign, BLOCK_SIZE_ASSIGN, \
                                                (int)priv_shm_bytes, iter_stream>>>( \
                feature_d, clusters_d, new_centers_d, new_centers_len_d, \
                membership_d, delta_d, \
                nfeatures, npoints, nclusters)

        switch (rc) {
            case 32: DISPATCH_PRIV(32); break;
            case 16: DISPATCH_PRIV(16); break;
            case 8:  DISPATCH_PRIV(8);  break;
            case 4:  DISPATCH_PRIV(4);  break;
            case 2:  DISPATCH_PRIV(2);  break;
            default: DISPATCH_PRIV(1);  break;
        }
        #undef DISPATCH_PRIV
    } else {
        #define DISPATCH_FUSED(RVAL) \
            kmeansFusedKernel<RVAL><<<num_blocks_assign, BLOCK_SIZE_ASSIGN, \
                                      shm_size, iter_stream>>>( \
                feature_d, clusters_d, new_centers_d, new_centers_len_d, \
                membership_d, delta_d, \
                nfeatures, npoints, nclusters, tile_k)

        switch (rc) {
            case 32: DISPATCH_FUSED(32); break;
            case 16: DISPATCH_FUSED(16); break;
            case 8:  DISPATCH_FUSED(8);  break;
            case 4:  DISPATCH_FUSED(4);  break;
            case 2:  DISPATCH_FUSED(2);  break;
            default: DISPATCH_FUSED(1);  break;
        }
        #undef DISPATCH_FUSED
    }

#endif

    /* ---- Divide: compute new centroids on GPU (2D grid, no integer div) ---- */
    int div_blocks_x = (nfeatures + BLOCK_SIZE_DIVIDE - 1) / BLOCK_SIZE_DIVIDE;
    dim3 grid_divide(div_blocks_x, nclusters);
    kmeansDivideMeansKernel<<<grid_divide, BLOCK_SIZE_DIVIDE, 0, iter_stream>>>(
        clusters_d, new_centers_d, new_centers_len_d,
        nfeatures, nclusters);

    /* ---- Copy delta back into pinned host memory ---- */
    CUDA_CHECK(cudaMemcpyAsync(delta_host_pinned, delta_d, sizeof(int),
                               cudaMemcpyDeviceToHost, iter_stream));

    /* ---- Finalize graph (first call) or direct launch ---- */
    if (need_capture) {
        CUDA_CHECK(cudaStreamEndCapture(iter_stream, &iter_graph));
        CUDA_CHECK(cudaGraphInstantiate(&iter_graph_exec, iter_graph,
                                        NULL, NULL, 0));
        iter_graph_valid = true;
        iter_graph_k = nclusters;
        iter_graph_d = nfeatures;
        iter_graph_n = npoints;
    }

    /* Replay graph. On the first call this also runs the operations for
     * the first time (capture itself does not execute them). */
    CUDA_CHECK(cudaGraphLaunch(iter_graph_exec, iter_stream));
    CUDA_CHECK(cudaStreamSynchronize(iter_stream));

    return *delta_host_pinned;
}


/* =====================================================================
 * downloadResults()
 * Copy final cluster centers and membership back to host.
 * Called ONCE after convergence (not every iteration).
 * ===================================================================== */
extern "C"
void downloadResults(float **clusters, int *membership,
                     int nfeatures, int npoints, int nclusters)
{
    CUDA_CHECK(cudaMemcpy(clusters[0], clusters_d,
                          (size_t)nclusters * nfeatures * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(membership, membership_d,
                          (size_t)npoints * sizeof(int),
                          cudaMemcpyDeviceToHost));
}
