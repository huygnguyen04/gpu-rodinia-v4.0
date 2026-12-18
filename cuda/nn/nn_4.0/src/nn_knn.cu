/*
 * nn_knn.cu — Modern Exact Dense-Vector GPU k-Nearest Neighbors
 *
 * Rodinia benchmark modernization: replaces the original 2-D lat/lng
 * nearest-neighbor with high-dimensional exact kNN over dense float32
 * vectors.
 *
 * Performance techniques:
 *   1. GEMM-based distance via cuBLAS SGEMM (FP32 by default; pass --tf32
 *      to opt in to TF32 Tensor Cores on Ampere+, at reduced precision)
 *        ||q - x||² = ||q||² + ||x||² − 2·q·xᵀ
 *   2. Fused device-side top-k: bitonic merge reads raw GEMM output and
 *      adds norms on-the-fly — no separate finalization pass.
 *   3. Double-buffered tile pipeline: async H2D on one stream overlaps
 *      with compute on another, using pinned host memory.
 *   4. Vectorized float4 norm kernel for aligned dimensions.
 *   5. No per-kernel synchronization in the default fast path.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

/* ================================================================== */
/*  Compile-time limits                                                */
/* ================================================================== */
#define MAX_K           512
#define DEFAULT_N       100000
#define DEFAULT_M       1000
#define DEFAULT_D       128
#define DEFAULT_K       10
#define DEFAULT_TILE    16384
#define BLOCK_DIM       256

/* ================================================================== */
/*  Error helpers                                                      */
/* ================================================================== */
#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                           \
    if (_e != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA error %s:%d — %s\n",                    \
                __FILE__, __LINE__, cudaGetErrorString(_e));           \
        exit(EXIT_FAILURE);                                            \
    }                                                                  \
} while (0)

#define CUBLAS_CHECK(call) do {                                        \
    cublasStatus_t _s = (call);                                        \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                 \
        fprintf(stderr, "cuBLAS error %s:%d — status %d\n",           \
                __FILE__, __LINE__, (int)_s);                          \
        exit(EXIT_FAILURE);                                            \
    }                                                                  \
} while (0)

/* ================================================================== */
/*  Small helpers                                                      */
/* ================================================================== */
static inline int nextPow2(int v)
{
    v--;
    v |= v >> 1;  v |= v >> 2;
    v |= v >> 4;  v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

/* ================================================================== */
/*  Data I/O                                                           */
/* ================================================================== */

static void generateSynthetic(float *buf, long long count, int dim,
                               unsigned seed)
{
    srand(seed);
    for (long long i = 0; i < count * dim; i++)
        buf[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
}

static int readFvecs(const char *path, float **out, int *dimOut)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 0; }

    int d;
    if (fread(&d, 4, 1, f) != 1) { fclose(f); return 0; }
    *dimOut = d;

    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);

    int vecBytes = (int)sizeof(int) + d * (int)sizeof(float);
    int n = (int)(sz / vecBytes);

    *out = (float *)malloc((size_t)n * d * sizeof(float));
    if (!*out) { fclose(f); return 0; }

    for (int i = 0; i < n; i++) {
        int dd;
        if (fread(&dd, 4, 1, f) != 1) break;
        if (fread(*out + (size_t)i * d, 4, d, f) != (size_t)d) break;
    }
    fclose(f);
    return n;
}

/* ================================================================== */
/*  GPU Kernels                                                        */
/* ================================================================== */

/* Scalar norm: norms[i] = Σ_d vec[i·D + d]²  */
__global__ void kernNorms(const float * __restrict__ vec,
                           float * __restrict__ norms, int n, int D)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    const float *row = vec + (size_t)i * D;
    for (int d = 0; d < D; d++)
        s += row[d] * row[d];
    norms[i] = s;
}

/* Vectorized float4 norm: requires D % 4 == 0. */
__global__ void kernNorms4(const float * __restrict__ vec,
                            float * __restrict__ norms, int n, int D)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 *row4 = (const float4 *)(vec + (size_t)i * D);
    int D4 = D >> 2;
    float s = 0.0f;
    for (int d = 0; d < D4; d++) {
        float4 v = row4[d];
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    norms[i] = s;
}

/* Launch helper: pick float4 path when D is aligned. */
static void launchNorms(const float *vec, float *norms, int n, int D,
                         cudaStream_t s)
{
    int grid = (n + BLOCK_DIM - 1) / BLOCK_DIM;
    if ((D & 3) == 0)
        kernNorms4<<<grid, BLOCK_DIM, 0, s>>>(vec, norms, n, D);
    else
        kernNorms<<<grid, BLOCK_DIM, 0, s>>>(vec, norms, n, D);
}

/* Streaming baseline: one block per query, query cached in shmem. */
__global__ void kernStreamDist(const float * __restrict__ Q,
                                const float * __restrict__ X,
                                float       * __restrict__ dist,
                                int M, int N, int D)
{
    extern __shared__ float sQ[];
    int q = blockIdx.x;
    if (q >= M) return;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        sQ[d] = Q[(size_t)q * D + d];
    __syncthreads();
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float s = 0.0f;
        const float *xr = X + (size_t)j * D;
        for (int d = 0; d < D; d++) { float t = sQ[d] - xr[d]; s += t * t; }
        dist[(size_t)q * N + j] = s;
    }
}

/* Initialize top-k to (FLT_MAX, −1). */
__global__ void kernInitTopK(float *dists, int *idx, int total)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    dists[i] = FLT_MAX;
    idx[i]   = -1;
}

/* ------------------------------------------------------------------
 *  Fused top-k merge with optional on-the-fly norm addition.
 *
 *  Template parameter FUSE_NORMS:
 *    true  → GEMM path:  distance = tileDist + qNorms[q] + xNorms[j]
 *    false → Streaming:  tileDist already contains final distance
 *
 *  This eliminates the separate addNorms kernel and one full
 *  M × tileN global-memory read-write pass.
 *
 *  One block per query.  blockDim.x == mrgSz (power of 2).
 *  Shared memory: mrgSz floats || mrgSz ints.
 * ---------------------------------------------------------------- */
template <bool FUSE_NORMS>
__global__ void kernTopKFused(const float * __restrict__ tileDist,
                               const float * __restrict__ qNorms,
                               const float * __restrict__ xNorms,
                               int M, int tileN, int k,
                               float * __restrict__ tkD,
                               int   * __restrict__ tkI,
                               int colOff, int mrgSz)
{
    extern __shared__ char _sm[];
    float *sD = (float *)_sm;
    int   *sI = (int *)(_sm + mrgSz * sizeof(float));

    int q = blockIdx.x;
    if (q >= M) return;

    /* Per-query norm cached in register (uniform across block). */
    float myQnorm = FUSE_NORMS ? qNorms[q] : 0.0f;

    /* Load existing top-k; pad remainder with FLT_MAX. */
    if ((int)threadIdx.x < k) {
        sD[threadIdx.x] = tkD[(size_t)q * k + threadIdx.x];
        sI[threadIdx.x] = tkI[(size_t)q * k + threadIdx.x];
    } else {
        sD[threadIdx.x] = FLT_MAX;
        sI[threadIdx.x] = -1;
    }
    __syncthreads();

    const float *row = tileDist + (size_t)q * tileN;
    int cpb = mrgSz - k;

    for (int base = 0; base < tileN; base += cpb) {

        /* Fill candidate slots k..mrgSz-1. */
        if ((int)threadIdx.x >= k) {
            int ci = base + ((int)threadIdx.x - k);
            if (ci < tileN) {
                float d = row[ci];
                if (FUSE_NORMS) d += myQnorm + xNorms[ci];
                sD[threadIdx.x] = d;
                sI[threadIdx.x] = colOff + ci;
            } else {
                sD[threadIdx.x] = FLT_MAX;
                sI[threadIdx.x] = -1;
            }
        }
        __syncthreads();

        /* Ascending bitonic sort. */
        for (int sz = 2; sz <= mrgSz; sz <<= 1) {
            for (int st = sz >> 1; st > 0; st >>= 1) {
                int p  = (int)threadIdx.x;
                int pn = p ^ st;
                if (pn > p && pn < mrgSz) {
                    bool asc = ((p & sz) == 0);
                    float dP = sD[p], dN = sD[pn];
                    int   iP = sI[p], iN = sI[pn];
                    bool sw = asc
                        ? (dP > dN || (dP == dN && iP > iN))
                        : (dP < dN || (dP == dN && iP < iN));
                    if (sw) {
                        sD[p]  = dN;  sD[pn] = dP;
                        sI[p]  = iN;  sI[pn] = iP;
                    }
                }
                __syncthreads();
            }
        }
    }

    /* Write final top-k. */
    if ((int)threadIdx.x < k) {
        tkD[(size_t)q * k + threadIdx.x] = sD[threadIdx.x];
        tkI[(size_t)q * k + threadIdx.x] = sI[threadIdx.x];
    }
}

/* ================================================================== */
/*  CPU reference kNN                                                  */
/* ================================================================== */
static void cpuKNN(const float *Q, const float *X,
                    int M, int N, int D, int k,
                    float *outD, int *outI)
{
    for (int q = 0; q < M; q++) {
        std::vector<std::pair<float,int>> heap;
        const float *qr = Q + (size_t)q * D;
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            const float *xr = X + (size_t)j * D;
            for (int d = 0; d < D; d++) { float t = qr[d] - xr[d]; s += t * t; }
            if ((int)heap.size() < k) {
                heap.push_back({s, j});
                std::push_heap(heap.begin(), heap.end());
            } else if (s < heap[0].first) {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = {s, j};
                std::push_heap(heap.begin(), heap.end());
            }
        }
        std::sort_heap(heap.begin(), heap.end());
        for (int i = 0; i < (int)heap.size(); i++) {
            outD[(size_t)q * k + i] = heap[i].first;
            outI[(size_t)q * k + i] = heap[i].second;
        }
    }
}

/* ================================================================== */
/*  Validation                                                         */
/* ================================================================== */

/* Strict rank-wise: compares GPU dist[q,i] vs CPU dist[q,i].
 * Fragile when distances tie (different points end up at the same rank). */
static bool validate(const float *gD, const int *gI,
                      const float *cD, const int * /*cI*/,
                      int M, int k, float tol)
{
    int bad = 0;
    for (int q = 0; q < M; q++)
        for (int i = 0; i < k; i++) {
            float g = gD[(size_t)q * k + i];
            float c = cD[(size_t)q * k + i];
            float rel = (c > 1e-12f) ? fabsf(g - c) / c : fabsf(g - c);
            if (rel > tol) {
                if (bad < 10)
                    fprintf(stderr,
                        "  mismatch q=%d rank=%d  GPU=%.6f (idx %d) "
                        "CPU=%.6f\n", q, i, g, gI[(size_t)q * k + i], c);
                bad++;
            }
        }
    if (bad) printf("VALIDATION FAILED — %d / %d exceed tol %.1e\n",
                    bad, M * k, tol);
    else     printf("VALIDATION PASSED — all %d entries within %.1e\n",
                    M * k, tol);
    return bad == 0;
}

/* Per-index check: for every (q, i) take GPU's reported index gI[q,i],
 * recompute the squared L2 from Q[q] to X[gI[q,i]] on CPU, and compare
 * to the GPU-reported distance gD[q,i]. This is order-independent — it
 * proves the GPU computed correct distances for the points it returned. */
static bool validatePerIndex(const float *Q, const float *X,
                              const int *gI, const float *gD,
                              int M, int N, int D, int k, float tol)
{
    int bad = 0;
    int total = 0;
    float worstRel = 0.0f;
    for (int q = 0; q < M; q++) {
        const float *qr = Q + (size_t)q * D;
        for (int i = 0; i < k; i++) {
            int idx = gI[(size_t)q * k + i];
            total++;
            if (idx < 0 || idx >= N) {
                if (bad < 10)
                    fprintf(stderr,
                        "  invalid GPU idx q=%d rank=%d idx=%d\n",
                        q, i, idx);
                bad++;
                continue;
            }
            const float *xr = X + (size_t)idx * D;
            float s = 0.0f;
            for (int d = 0; d < D; d++) {
                float t = qr[d] - xr[d];
                s += t * t;
            }
            float g = gD[(size_t)q * k + i];
            float rel = (s > 1e-12f) ? fabsf(g - s) / s : fabsf(g - s);
            if (rel > worstRel) worstRel = rel;
            if (rel > tol) {
                if (bad < 10)
                    fprintf(stderr,
                        "  per-idx mismatch q=%d rank=%d idx=%d "
                        "GPU=%.6f CPU=%.6f rel=%.2e\n",
                        q, i, idx, g, s, rel);
                bad++;
            }
        }
    }
    printf("Per-index distance check: worst rel err = %.3e (tol %.1e)\n",
           worstRel, tol);
    if (bad)
        printf("PER-INDEX VALIDATION FAILED — %d / %d exceed tol %.1e\n",
               bad, total, tol);
    else
        printf("PER-INDEX VALIDATION PASSED — all %d entries within %.1e\n",
               total, tol);
    return bad == 0;
}

/* Recall@k: for each query, fraction of CPU top-k indices also present
 * in the GPU top-k (set intersection / k), averaged over queries. */
static void reportRecall(const int *gI, const int *cI, int M, int k)
{
    long long sumInter = 0;
    std::vector<int> g;
    g.reserve(k);
    for (int q = 0; q < M; q++) {
        g.assign(gI + (size_t)q * k, gI + (size_t)q * k + k);
        std::sort(g.begin(), g.end());
        for (int i = 0; i < k; i++) {
            int idx = cI[(size_t)q * k + i];
            if (std::binary_search(g.begin(), g.end(), idx))
                sumInter++;
        }
    }
    double recall = (double)sumInter / ((double)M * k);
    printf("Recall@%d = %.4f  (mean |GPU∩CPU|/k over %d queries)\n",
           k, recall, M);
}

/* ================================================================== */
/*  CLI                                                                */
/* ================================================================== */
struct Config {
    int  N = DEFAULT_N, M = DEFAULT_M, D = DEFAULT_D, k = DEFAULT_K;
    int  tile = DEFAULT_TILE;
    unsigned seed = 42;
    bool gemm = true, check = false, checkPerIdx = false;
    bool quiet = false, timing = false, tf32 = false;
    char dbPath[256], qPath[256];
    Config() { dbPath[0] = qPath[0] = '\0'; }
};

static void printUsage()
{
    printf(
        "Modern Dense-Vector GPU kNN  (Rodinia NN 4.0)\n\n"
        "Usage: nn [options]\n"
        "  -n <N>              Database size             (default %d)\n"
        "  -m <M>              Query count               (default %d)\n"
        "  -d <D>              Dimensionality            (default %d)\n"
        "  -k <K>              Neighbors (max %d)        (default %d)\n"
        "  --db  <file.fvecs>  Database file\n"
        "  --query <file.fvecs> Query file\n"
        "  --method <gemm|streaming>                     (default gemm)\n"
        "  --tile <T>          Tile size                  (default %d)\n"
        "  --validate          Strict rank-wise check vs full CPU kNN\n"
        "  --validate-per-index  Recompute CPU L2 for each GPU output index\n"
        "                        (order-independent; cheap; combine with --validate\n"
        "                         to also report Recall@k)\n"
        "  --timing            Per-kernel timing breakdown (adds sync overhead)\n"
        "  --tf32              Use TF32 Tensor Cores for the GEMM (Ampere+).\n"
        "                      Faster, but ~10-bit mantissa: near-tied ranks can\n"
        "                      differ from the FP32 CPU reference.\n"
        "  --quiet             Suppress per-query output\n"
        "  --seed <S>          RNG seed                   (default 42)\n"
        "  -h, --help\n",
        DEFAULT_N, DEFAULT_M, DEFAULT_D, MAX_K, DEFAULT_K, DEFAULT_TILE);
}

static Config parseArgs(int argc, char **argv)
{
    Config c;
    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "-n") && i+1 < argc) c.N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i+1 < argc) c.M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-d") && i+1 < argc) c.D = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i+1 < argc) c.k = atoi(argv[++i]);
        else if (!strcmp(argv[i],"--db")    && i+1<argc) strncpy(c.dbPath,argv[++i],255);
        else if (!strcmp(argv[i],"--query") && i+1<argc) strncpy(c.qPath,argv[++i],255);
        else if (!strcmp(argv[i],"--method") && i+1<argc) {
            i++; c.gemm = strcmp(argv[i], "streaming") != 0;
        }
        else if (!strcmp(argv[i],"--tile")  && i+1<argc) c.tile = atoi(argv[++i]);
        else if (!strcmp(argv[i],"--validate")) c.check  = true;
        else if (!strcmp(argv[i],"--validate-per-index")) c.checkPerIdx = true;
        else if (!strcmp(argv[i],"--timing"))   c.timing = true;
        else if (!strcmp(argv[i],"--tf32"))     c.tf32   = true;
        else if (!strcmp(argv[i],"--quiet"))    c.quiet  = true;
        else if (!strcmp(argv[i],"--seed")  && i+1<argc) c.seed = (unsigned)atoi(argv[++i]);
        else { printUsage(); exit(0); }
    }
    if (c.k < 1) c.k = 1;
    if (c.k > MAX_K) { fprintf(stderr, "k clamped to %d\n", MAX_K); c.k = MAX_K; }
    return c;
}

/* ================================================================== */
/*  Main                                                               */
/* ================================================================== */
int main(int argc, char **argv)
{
    Config cfg = parseArgs(argc, argv);
    int N = cfg.N, M = cfg.M, D = cfg.D, k = cfg.k;

    /* ---- Load or generate data (into malloc'd buffers first) ----- */
    float *hX_raw = nullptr, *hQ_raw = nullptr;
    bool freeX = false, freeQ = false;

    if (cfg.dbPath[0]) {
        int fd; N = readFvecs(cfg.dbPath, &hX_raw, &fd);
        if (!N) { fprintf(stderr, "Failed to load database\n"); return 1; }
        D = fd; freeX = true;
    } else {
        hX_raw = (float *)malloc((size_t)N * D * sizeof(float));
        generateSynthetic(hX_raw, N, D, cfg.seed);
        freeX = true;
    }
    if (cfg.qPath[0]) {
        int fd; M = readFvecs(cfg.qPath, &hQ_raw, &fd);
        if (!M) { fprintf(stderr, "Failed to load queries\n"); return 1; }
        if (fd != D) { fprintf(stderr, "Dim mismatch\n"); return 1; }
        freeQ = true;
    } else {
        hQ_raw = (float *)malloc((size_t)M * D * sizeof(float));
        generateSynthetic(hQ_raw, M, D, cfg.seed + 1);
        freeQ = true;
    }

    /* ---- Copy into pinned host memory for async DMA --------------- */
    float *hX, *hQ;
    CUDA_CHECK(cudaMallocHost(&hX, (size_t)N * D * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&hQ, (size_t)M * D * sizeof(float)));
    memcpy(hX, hX_raw, (size_t)N * D * sizeof(float));
    memcpy(hQ, hQ_raw, (size_t)M * D * sizeof(float));
    if (freeX) free(hX_raw);
    if (freeQ) free(hQ_raw);

    /* ---- Print config --------------------------------------------- */
    printf("=== Modern Dense-Vector GPU kNN (optimised) ===\n");
    printf("N=%d  M=%d  D=%d  k=%d  method=%s  tile=%d  math=%s\n",
           N, M, D, k, cfg.gemm ? "GEMM" : "streaming", cfg.tile,
           cfg.tf32 ? "TF32" : "FP32");

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  SMs=%d  VRAM=%zu MB\n\n",
           prop.name, prop.multiProcessorCount,
           prop.totalGlobalMem >> 20);

    /* ---- Sizing --------------------------------------------------- */
    int tile  = std::min(cfg.tile, N);
    int mrgSz = nextPow2(std::max(2 * k, 64));
    if (mrgSz > 1024) mrgSz = 1024;
    int smem  = mrgSz * (int)(sizeof(float) + sizeof(int));
    int numTiles = (N + tile - 1) / tile;

    /* ---- Streams & events ----------------------------------------- */
    cudaStream_t sComp, sXfer;
    CUDA_CHECK(cudaStreamCreate(&sComp));
    CUDA_CHECK(cudaStreamCreate(&sXfer));
    cudaEvent_t evUpload[2], evComp[2], evTS, evTE;
    CUDA_CHECK(cudaEventCreate(&evUpload[0]));
    CUDA_CHECK(cudaEventCreate(&evUpload[1]));
    CUDA_CHECK(cudaEventCreate(&evComp[0]));
    CUDA_CHECK(cudaEventCreate(&evComp[1]));
    CUDA_CHECK(cudaEventCreate(&evTS));
    CUDA_CHECK(cudaEventCreate(&evTE));

    /* Per-kernel timing (only when --timing, adds sync overhead). */
    cudaEvent_t evKS, evKE;
    if (cfg.timing) {
        CUDA_CHECK(cudaEventCreate(&evKS));
        CUDA_CHECK(cudaEventCreate(&evKE));
    }
    float tNorm = 0, tDist = 0, tSel = 0, tMs;

    /* ---- Device allocations: double-buffered for X, XN, TD -------- */
    float *dQ, *dQN;
    float *dX[2], *dXN[2], *dTD[2];
    float *dTKD;  int *dTKI;

    CUDA_CHECK(cudaMalloc(&dQ,  (size_t)M * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dQN, (size_t)M * sizeof(float)));
    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaMalloc(&dX[b],  (size_t)tile * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dXN[b], (size_t)tile * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dTD[b], (size_t)M * tile * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&dTKD, (size_t)M * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dTKI, (size_t)M * k * sizeof(int)));

    size_t devMB = ((size_t)M * D * 4
                  + M * 4
                  + 2ULL * tile * D * 4
                  + 2ULL * tile * 4
                  + 2ULL * M * tile * 4
                  + (size_t)M * k * 8) >> 20;
    printf("Device memory: ~%zu MB\n\n", devMB);

    /* ---- Upload queries (once), compute norms, init top-k --------- */
    CUDA_CHECK(cudaMemcpyAsync(dQ, hQ, (size_t)M * D * sizeof(float),
                               cudaMemcpyHostToDevice, sComp));
    launchNorms(dQ, dQN, M, D, sComp);
    {
        int tot = M * k;
        kernInitTopK<<<(tot + BLOCK_DIM - 1) / BLOCK_DIM, BLOCK_DIM, 0, sComp>>>
            (dTKD, dTKI, tot);
    }
    CUDA_CHECK(cudaGetLastError());

    /* ---- cuBLAS --------------------------------------------------- */
    cublasHandle_t cubH;
    CUBLAS_CHECK(cublasCreate(&cubH));
    CUBLAS_CHECK(cublasSetStream(cubH, sComp));
    /* CUBLAS_DEFAULT_MATH keeps SGEMM in full FP32 (no Tensor Cores), which
     * is what the strict rank-wise validation assumes. TF32 Tensor Cores must
     * be requested explicitly with CUBLAS_TF32_TENSOR_OP_MATH (CUDA 11+);
     * cuBLAS falls back to FP32 on pre-Ampere GPUs. */
    CUBLAS_CHECK(cublasSetMathMode(cubH, cfg.tf32 ? CUBLAS_TF32_TENSOR_OP_MATH
                                                  : CUBLAS_DEFAULT_MATH));

    /* ============================================================== */
    /*  Double-buffered tile pipeline                                  */
    /*                                                                 */
    /*  sXfer : async H2D uploads (tile i+1 while tile i computes)     */
    /*  sComp : norms → GEMM → fused topK (serialised per tile)        */
    /* ============================================================== */

    /* Kick off upload of first tile. */
    {
        int cn0 = std::min(tile, N);
        CUDA_CHECK(cudaMemcpyAsync(dX[0], hX,
                   (size_t)cn0 * D * sizeof(float),
                   cudaMemcpyHostToDevice, sXfer));
        CUDA_CHECK(cudaEventRecord(evUpload[0], sXfer));
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(evTS, sComp));

    for (int t = 0; t < numTiles; t++) {
        int buf  = t & 1;
        int off  = t * tile;
        int cn   = std::min(tile, N - off);

        /* Wait until this tile's upload is done. */
        CUDA_CHECK(cudaStreamWaitEvent(sComp, evUpload[buf], 0));

        /* ---- Prefetch next tile on sXfer (overlaps compute) ------ */
        if (t + 1 < numTiles) {
            int nb   = (t + 1) & 1;
            int noff = (t + 1) * tile;
            int ncn  = std::min(tile, N - noff);
            /* Don't overwrite dX[nb] until the previous compute that used
             * it (iteration t-1) has finished reading it. Without this,
             * sXfer races sComp and the GEMM/streaming kernel reads stale
             * data — distances get computed against the wrong tile while
             * indices are labeled with the original tile's offset. */
            if (t >= 1)
                CUDA_CHECK(cudaStreamWaitEvent(sXfer, evComp[nb], 0));
            CUDA_CHECK(cudaMemcpyAsync(dX[nb], hX + (size_t)noff * D,
                       (size_t)ncn * D * sizeof(float),
                       cudaMemcpyHostToDevice, sXfer));
            CUDA_CHECK(cudaEventRecord(evUpload[nb], sXfer));
        }

        if (cfg.gemm) {
            /* -- Tile norms ---------------------------------------- */
            if (cfg.timing) CUDA_CHECK(cudaEventRecord(evKS, sComp));
            launchNorms(dX[buf], dXN[buf], cn, D, sComp);
            if (cfg.timing) {
                CUDA_CHECK(cudaEventRecord(evKE, sComp));
                CUDA_CHECK(cudaEventSynchronize(evKE));
                CUDA_CHECK(cudaEventElapsedTime(&tMs, evKS, evKE));
                tNorm += tMs;
            }

            /* -- GEMM: dTD = −2 · Q · X_tileᵀ --------------------- */
            if (cfg.timing) CUDA_CHECK(cudaEventRecord(evKS, sComp));
            {
                float alpha = -2.0f, beta = 0.0f;
                CUBLAS_CHECK(cublasSgemm(cubH,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    cn, M, D,
                    &alpha, dX[buf], D,
                            dQ,      D,
                    &beta,  dTD[buf], cn));
            }
            if (cfg.timing) {
                CUDA_CHECK(cudaEventRecord(evKE, sComp));
                CUDA_CHECK(cudaEventSynchronize(evKE));
                CUDA_CHECK(cudaEventElapsedTime(&tMs, evKS, evKE));
                tDist += tMs;
            }

            /* -- Fused top-k (adds norms on the fly) --------------- */
            if (cfg.timing) CUDA_CHECK(cudaEventRecord(evKS, sComp));
            kernTopKFused<true><<<M, mrgSz, smem, sComp>>>
                (dTD[buf], dQN, dXN[buf], M, cn, k, dTKD, dTKI, off, mrgSz);
            if (cfg.timing) {
                CUDA_CHECK(cudaEventRecord(evKE, sComp));
                CUDA_CHECK(cudaEventSynchronize(evKE));
                CUDA_CHECK(cudaEventElapsedTime(&tMs, evKS, evKE));
                tSel += tMs;
            }

        } else {
            /* -- Streaming distance -------------------------------- */
            if (cfg.timing) CUDA_CHECK(cudaEventRecord(evKS, sComp));
            kernStreamDist<<<M, BLOCK_DIM, D * (int)sizeof(float), sComp>>>
                (dQ, dX[buf], dTD[buf], M, cn, D);
            if (cfg.timing) {
                CUDA_CHECK(cudaEventRecord(evKE, sComp));
                CUDA_CHECK(cudaEventSynchronize(evKE));
                CUDA_CHECK(cudaEventElapsedTime(&tMs, evKS, evKE));
                tDist += tMs;
            }

            /* -- Top-k (distances are already final) --------------- */
            if (cfg.timing) CUDA_CHECK(cudaEventRecord(evKS, sComp));
            kernTopKFused<false><<<M, mrgSz, smem, sComp>>>
                (dTD[buf], nullptr, nullptr, M, cn, k, dTKD, dTKI, off, mrgSz);
            if (cfg.timing) {
                CUDA_CHECK(cudaEventRecord(evKE, sComp));
                CUDA_CHECK(cudaEventSynchronize(evKE));
                CUDA_CHECK(cudaEventElapsedTime(&tMs, evKS, evKE));
                tSel += tMs;
            }
        }

        /* Mark this tile's compute as finished, so the next prefetch into
         * dX[buf] (two iterations later) waits for it. */
        CUDA_CHECK(cudaEventRecord(evComp[buf], sComp));
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(evTE, sComp));
    CUDA_CHECK(cudaStreamSynchronize(sComp));
    CUDA_CHECK(cudaStreamSynchronize(sXfer));

    float tTotal;
    CUDA_CHECK(cudaEventElapsedTime(&tTotal, evTS, evTE));

    /* ---- Copy results --------------------------------------------- */
    float *hTKD = (float *)malloc((size_t)M * k * sizeof(float));
    int   *hTKI = (int   *)malloc((size_t)M * k * sizeof(int));
    CUDA_CHECK(cudaMemcpy(hTKD, dTKD, (size_t)M * k * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hTKI, dTKI, (size_t)M * k * sizeof(int),
                          cudaMemcpyDeviceToHost));

    /* ---- Report --------------------------------------------------- */
    printf("--- Timing ---\n");
    printf("  Total GPU wall  : %9.3f ms\n", tTotal);
    printf("  Throughput      : %9.0f QPS\n",
           tTotal > 0 ? M / (tTotal * 1e-3) : 0.0);
    if (cfg.timing) {
        printf("  (breakdown with sync overhead)\n");
        printf("    Norms         : %9.3f ms\n", tNorm);
        printf("    Distance      : %9.3f ms\n", tDist);
        printf("    Top-k         : %9.3f ms\n", tSel);
    }

    if (!cfg.quiet) {
        int show = std::min(M, 5);
        printf("\n--- Results (first %d of %d queries) ---\n", show, M);
        for (int q = 0; q < show; q++) {
            printf("Query %d:", q);
            for (int i = 0; i < k; i++)
                printf("  [%d]=%.4f", hTKI[q * k + i], hTKD[q * k + i]);
            printf("\n");
        }
    }

    /* ---- Validation ----------------------------------------------- */
    if (cfg.checkPerIdx) {
        printf("\nPer-index distance check (no full CPU kNN) ...\n");
        validatePerIndex(hQ, hX, hTKI, hTKD, M, N, D, k, 1e-3f);
    }
    if (cfg.check) {
        printf("\nCPU reference (full kNN) ...\n");
        float *cD = (float *)malloc((size_t)M * k * sizeof(float));
        int   *cI = (int   *)malloc((size_t)M * k * sizeof(int));
        cpuKNN(hQ, hX, M, N, D, k, cD, cI);
        validate(hTKD, hTKI, cD, cI, M, k, 1e-3f);
        if (cfg.checkPerIdx)
            reportRecall(hTKI, cI, M, k);
        free(cD); free(cI);
    }

    /* ---- Cleanup -------------------------------------------------- */
    cublasDestroy(cubH);
    cudaFree(dQ); cudaFree(dQN);
    for (int b = 0; b < 2; b++) {
        cudaFree(dX[b]); cudaFree(dXN[b]); cudaFree(dTD[b]);
    }
    cudaFree(dTKD); cudaFree(dTKI);
    cudaStreamDestroy(sComp); cudaStreamDestroy(sXfer);
    cudaEventDestroy(evUpload[0]); cudaEventDestroy(evUpload[1]);
    cudaEventDestroy(evComp[0]);   cudaEventDestroy(evComp[1]);
    cudaEventDestroy(evTS); cudaEventDestroy(evTE);
    if (cfg.timing) { cudaEventDestroy(evKS); cudaEventDestroy(evKE); }
    cudaFreeHost(hX); cudaFreeHost(hQ);
    free(hTKD); free(hTKI);

    return 0;
}
