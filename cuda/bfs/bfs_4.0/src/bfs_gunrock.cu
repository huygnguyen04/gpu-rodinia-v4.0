// Build: make
// Run:   ./bfs <rodinia_csr_graph.txt> [-n searches] [-check]

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <limits>
#include <vector>

#include "bfs_common.h"

#define CUDA_CHECK(x) do { cudaError_t e=(x); if (e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); \
  std::exit(1);} } while(0)

static constexpr int   TPB   = 512;      // threads per block
static constexpr float ALPHA = 15.0f;    // Ligra heuristic params
static constexpr float BETA  = 24.0f;

static constexpr int   DEG_SMALL_MAX = 32;     // degree bucket thresholds
static constexpr int   DEG_MED_MAX   = 1024;

// A frontier up to this size is narrow: bfs_narrow_levels handles it without the host
static constexpr int   NARROW_NODES  = 16384;
static constexpr int   NARROW_EDGES  = 65536;
static constexpr int   SOLO_EDGES    = 256;    // up to here, one block is faster than all of them

// ---------------- Bitset helpers ----------------
__device__ __forceinline__ bool bit_test_and_set(uint32_t* __restrict__ bits, int idx) {
    uint32_t mask = 1u << (idx & 31);
    uint32_t* word = &bits[idx >> 5];
    uint32_t old = atomicOr(word, mask);
    return (old & mask) == 0; // true if previously 0
}
__device__ __forceinline__ bool bit_is_set(const uint32_t* __restrict__ bits, int idx) {
    return (bits[idx >> 5] & (1u << (idx & 31))) != 0;
}

// ---------------- Kernels ----------------

// Put the source into the frontier and mark it visited
__global__ void init_search(int* frontier, uint32_t* visited, int* dist, int source) {
    if (blockIdx.x==0 && threadIdx.x==0) {
        frontier[0] = source;
        visited[source >> 5] = 1u << (source & 31);
        dist[source] = 0;
    }
}

// The size of the next frontier and its number of edges share one 64-bit counter: nodes in
// the lower half, edges in the upper half. Every new node needs an atomic add to get its
// place in the frontier anyway, so the edge count that decides between push and pull needs no
// extra atomic or kernel, only a read of the node's degree. Both halves stay below 2^31 (a node
// is added once), so neither can overflow.
__device__ __forceinline__ unsigned long long add_counts(unsigned long long* next, int nodes, int edges) {
    return atomicAdd(next, ((unsigned long long)edges << 32) | (unsigned int)nodes);
}
__host__ __device__ __forceinline__ int node_count(unsigned long long counts) { return (int)(uint32_t)counts; }
__host__ __device__ __forceinline__ int edge_count(unsigned long long counts) { return (int)(counts >> 32); }

// Place in the next frontier for `nodes` new nodes
__device__ __forceinline__ int reserve(unsigned long long* next, int nodes, int edges) {
    return node_count(add_counts(next, nodes, edges));
}

// Add the new nodes of one warp to the next frontier with a single atomic.
// All 32 lanes must call this; `is_new` tells which ones have a node `u` to add.
// Returns the lanes that added one, as a bit mask.
__device__ __forceinline__ unsigned append_warp(
    bool is_new, int u, int lane, const int* __restrict__ row,
    int* __restrict__ nextF, unsigned long long* __restrict__ next,
    int* __restrict__ dist, int level)
{
    unsigned mask = __ballot_sync(0xFFFFFFFF, is_new);
    if (mask == 0) return 0;

    int edges = is_new ? row[u+1] - row[u] : 0;
    for (int shift = 16; shift > 0; shift >>= 1)
        edges += __shfl_xor_sync(0xFFFFFFFF, edges, shift);

    int base = 0;
    if (lane == 0) base = reserve(next, __popc(mask), edges);
    base = __shfl_sync(0xFFFFFFFF, base, 0);
    if (is_new) {
        nextF[base + __popc(mask & ((1u << lane) - 1))] = u;
        dist[u] = level + 1;
    }
    return mask;
}

// Degree bucketing: split frontier into small/med/large queues
__global__ void bucket_by_degree(const int* __restrict__ frontier, int fsz,
                                 const int* __restrict__ row,
                                 int* __restrict__ smallQ, int* __restrict__ medQ, int* __restrict__ largeQ,
                                 int* __restrict__ smallN, int* __restrict__ medN, int* __restrict__ largeN) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < fsz; i += blockDim.x*gridDim.x) {
        int v = frontier[i];
        int deg = row[v+1] - row[v];
        if (deg < DEG_SMALL_MAX)      smallQ[atomicAdd(smallN,1)] = v;
        else if (deg < DEG_MED_MAX)   medQ  [atomicAdd(medN,  1)] = v;
        else                          largeQ[atomicAdd(largeN,1)] = v;
    }
}

// Push: small bucket (thread-per-vertex)
__global__ void bfs_push_small(
    const int* __restrict__ row, const int* __restrict__ col,
    const int* __restrict__ smallQ, const int* __restrict__ smallN,
    int* __restrict__ nextF, unsigned long long* __restrict__ next,
    uint32_t* __restrict__ visited, int* __restrict__ dist, int level)
{
    int n = *smallN;
    for (int idx = blockIdx.x*blockDim.x + threadIdx.x; idx < n; idx += blockDim.x*gridDim.x) {
        int v = smallQ[idx];
        int beg = row[v], end = row[v+1];
        for (int e = beg; e < end; ++e) {
            int u = col[e];
            if (bit_test_and_set(visited, u)) {
                dist[u] = level + 1;
                nextF[reserve(next, 1, row[u+1] - row[u])] = u;
            }
        }
    }
}

// Push: medium bucket (warp-per-vertex) with **grid-stride over warps**
__global__ void bfs_push_medium(
    const int* __restrict__ row, const int* __restrict__ col,
    const int* __restrict__ medQ, const int* __restrict__ medN,
    int* __restrict__ nextF, unsigned long long* __restrict__ next,
    uint32_t* __restrict__ visited, int* __restrict__ dist, int level)
{
    const int n = *medN;

    // global warp id & total warps
    const int lanes_per_warp = 32;
    const int lane           = threadIdx.x & (lanes_per_warp - 1);
    const int warps_per_block= blockDim.x / lanes_per_warp;
    const int warp_in_block  = threadIdx.x / lanes_per_warp;
    int global_warp          = blockIdx.x * warps_per_block + warp_in_block;
    int total_warps          = gridDim.x * warps_per_block;

    for (int warp_id = global_warp; warp_id < n; warp_id += total_warps) {
        int v   = medQ[warp_id];
        int beg = row[v], end = row[v+1];

        // Loop bound is warp-uniform (all lanes share beg/end) so every lane
        // reaches append_warp with the full mask, even when the
        // degree is not a multiple of 32 (required for correctness on Volta+).
        for (int e0 = beg; e0 < end; e0 += lanes_per_warp) {
            int e = e0 + lane;
            int u = (e < end) ? col[e] : -1;
            bool is_new = (u >= 0) && bit_test_and_set(visited, u);
            append_warp(is_new, u, lane, row, nextF, next, dist, level);
        }
    }
}

// Push: large bucket (CTA-per-vertex) with **grid-stride over CTAs**
__global__ void bfs_push_large(
    const int* __restrict__ row, const int* __restrict__ col,
    const int* __restrict__ largeQ, const int* __restrict__ largeN,
    int* __restrict__ nextF, unsigned long long* __restrict__ next,
    uint32_t* __restrict__ visited, int* __restrict__ dist, int level)
{
    const int n = *largeN;
    const int lane = threadIdx.x & 31;

    for (int bid = blockIdx.x; bid < n; bid += gridDim.x) { // grid-stride over CTAs
        int v   = largeQ[bid];
        int beg = row[v], end = row[v+1];

        // strip-mine edges across all threads in the block
        // Block-uniform trip count: every thread runs the same iterations, so
        // each warp converges on append_warp with the full mask
        // even when the degree is not a multiple of blockDim.x.
        for (int e0 = beg; e0 < end; e0 += blockDim.x) {
            int e = e0 + threadIdx.x;
            int u = (e < end) ? col[e] : -1;
            bool is_new = (u >= 0) && bit_test_and_set(visited, u);
            append_warp(is_new, u, lane, row, nextF, next, dist, level);
        }
    }
}

// Epoch-mark frontier (no bitmap memset)
__global__ void mark_frontier_epoch(const int* __restrict__ frontier, int fsz,
                                    uint32_t* __restrict__ epoch_arr, uint32_t epoch) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < fsz; i += blockDim.x*gridDim.x) {
        epoch_arr[frontier[i]] = epoch;
    }
}

// Pull: scan unvisited v, check if any IN-neighbor is in current frontier (epoch).
// A warp takes 32 nodes in a row, which is exactly one word of the visited bitmap. No other
// warp touches that word, so it needs no atomics, and a word that is full is skipped at once.
__global__ void bfs_pull_kernel(
    const int* __restrict__ row_in, const int* __restrict__ col_in,
    const int* __restrict__ row_out,
    const uint32_t* __restrict__ epoch_arr, uint32_t epoch,
    uint32_t* __restrict__ visited, int* __restrict__ nextF, unsigned long long* __restrict__ next,
    int* __restrict__ dist, int num_nodes, int level)
{
    const int lane = threadIdx.x & 31;
    for (int first = blockIdx.x*blockDim.x + threadIdx.x - lane; first < num_nodes; first += blockDim.x*gridDim.x) {
        const uint32_t word = visited[first >> 5];
        if (word == 0xFFFFFFFFu) continue;

        const int v = first + lane;
        bool found = false;
        if (v < num_nodes && !((word >> lane) & 1u)) {
            for (int e = row_in[v], end = row_in[v+1]; e < end && !found; ++e)
                found = (epoch_arr[col_in[e]] == epoch);
        }
        unsigned added = append_warp(found, v, lane, row_out, nextF, next, dist, level);
        if (lane == 0 && added) visited[first >> 5] = word | added;
    }
}

// The state of bfs_narrow_levels, and what it tells the host when it returns
struct NarrowState {
    unsigned long long next;             // counts of the current frontier, see add_counts()
    unsigned long long edges_added;      // sum of the edges of all frontiers it made
    int levels;                          // levels it ran
    int in_other;                        // the frontier is in `other` instead of `frontier`
};

// A frontier in which every node knows how many edges the nodes before it have. add_counts()
// returns that number together with the node's place, so it costs no extra pass.
struct EdgeQueue { int *nodes, *first_edge; };

__device__ __forceinline__ void append(EdgeQueue q, unsigned long long* next, int u, const int* __restrict__ row) {
    unsigned long long before = add_counts(next, 1, row[u+1] - row[u]);
    q.nodes[node_count(before)] = u;
    q.first_edge[node_count(before)] = edge_count(before);
}

// One thread's part of a level. The threads share the edges evenly: each takes an equal range
// and finds the node it starts at with a binary search.
__device__ __forceinline__ void push_edge_range(
    const int* __restrict__ row, const int* __restrict__ col,
    EdgeQueue cur, unsigned long long counts, EdgeQueue nxt, unsigned long long* next,
    uint32_t* __restrict__ visited, int* __restrict__ dist, int new_dist, int thread, int threads)
{
    const long long edges = edge_count(counts);
    const int from = (int)(edges * thread / threads);
    const int to   = (int)(edges * (thread + 1) / threads);
    if (from >= to) return;

    int i = 0;                                       // last node with first_edge <= from
    for (int hi = node_count(counts); hi - i > 1; ) {
        int mid = (i + hi) / 2;
        if (cur.first_edge[mid] <= from) i = mid; else hi = mid;
    }
    int v = cur.nodes[i], e = row[v] + (from - cur.first_edge[i]), end = row[v+1];
    for (int k = from; k < to; ++k, ++e) {
        while (e == end) { v = cur.nodes[++i]; e = row[v]; end = row[v+1]; }
        int u = col[e];
        // A plain read first: bits are only ever set, and most neighbours are visited already
        if (!bit_is_set(visited, u) && bit_test_and_set(visited, u)) {
            dist[u] = new_dist;
            append(nxt, next, u, row);
        }
    }
}

// Push, many levels in one launch. Graphs such as road networks have thousands of levels with
// few nodes each. Starting kernels and reading counters from the host then takes longer than the
// search itself, so this kernel keeps going until the frontier is empty or no longer narrow.
//
// It needs a cooperative launch: all blocks run at the same time and wait for each other after
// every level. If a level is tiny, block 0 continues alone, without waiting for the others.
__global__ void bfs_narrow_levels(
    const int* __restrict__ row, const int* __restrict__ col,
    int* frontier, int* other, int* first_edge, int* other_first_edge,
    uint32_t* __restrict__ visited, int* __restrict__ dist,
    NarrowState* state, unsigned long long* next, int fsz, int level)
{
    __shared__ unsigned long long solo_next;
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    const int thread  = blockIdx.x * blockDim.x + threadIdx.x;
    const int threads = gridDim.x * blockDim.x;
    const EdgeQueue queue[2] = { { frontier, first_edge }, { other, other_first_edge } };

    // The host's frontier comes without first_edge: add its nodes once more, into `other`.
    // The host has set *next to 0.
    for (int i = thread; i < fsz; i += threads) append(queue[1], next, frontier[i], row);
    grid.sync();

    unsigned long long now = *(volatile unsigned long long*)next, edges_added = 0;
    int levels = 0, q = 1;
    grid.sync();

    while (node_count(now) > 0 && node_count(now) <= NARROW_NODES && edge_count(now) <= NARROW_EDGES) {
        if (edge_count(now) <= SOLO_EDGES) {
            if (blockIdx.x == 0) {
                while (node_count(now) > 0 && edge_count(now) <= SOLO_EDGES) {
                    if (threadIdx.x == 0) solo_next = 0;
                    __syncthreads();
                    push_edge_range(row, col, queue[q], now, queue[q ^ 1], &solo_next,
                                    visited, dist, level + levels + 1, threadIdx.x, blockDim.x);
                    __syncthreads();
                    now = solo_next;
                    __syncthreads();
                    edges_added += edge_count(now); ++levels; q ^= 1;
                }
                if (threadIdx.x == 0) *state = NarrowState{ now, edges_added, levels, q };
            }
            grid.sync();
            const volatile NarrowState* s = state;
            now = s->next; edges_added = s->edges_added; levels = s->levels; q = s->in_other;
        } else {
            if (thread == 0) *next = 0;
            grid.sync();
            push_edge_range(row, col, queue[q], now, queue[q ^ 1], next,
                            visited, dist, level + levels + 1, thread, threads);
            grid.sync();
            now = *(volatile unsigned long long*)next;
            edges_added += edge_count(now); ++levels; q ^= 1;
        }
        grid.sync();     // everyone has read the counts before they change again
    }
    if (thread == 0) *state = NarrowState{ now, edges_added, levels, q };
}

// ---------------- Host-side graph I/O & utilities ----------------
struct CSR {
    int n=0, m=0, src=0;
    int *row_off=nullptr, *col_idx=nullptr;          // OUT-edges CSR (pinned memory)
    int *row_off_T=nullptr, *col_idx_T=nullptr;      // IN-edges CSR transpose (pinned memory)
    
    ~CSR() {
        if (row_off) cudaFreeHost(row_off);
        if (col_idx) cudaFreeHost(col_idx);
        if (row_off_T) cudaFreeHost(row_off_T);
        if (col_idx_T) cudaFreeHost(col_idx_T);
    }
};

static CSR read_rodinia_csr_or_die(const char* path) {
    FILE* fp = fopen(path, "r");
    if (!fp) { 
        std::fprintf(stderr, "Cannot open %s\n", path); 
        std::exit(1); 
    }

    int n;
    if (fscanf(fp, "%d", &n) != 1) {
        std::fprintf(stderr, "Malformed: missing n\n");
        fclose(fp);
        std::exit(1);
    }

    // Temporary storage for reading
    int* temp_starts = (int*)malloc(sizeof(int) * n);
    int* temp_deg = (int*)malloc(sizeof(int) * n);
    if (!temp_starts || !temp_deg) {
        std::fprintf(stderr, "Failed to allocate temp arrays\n");
        fclose(fp);
        std::exit(1);
    }

    for (int i = 0; i < n; ++i) {
        if (fscanf(fp, "%d %d", &temp_starts[i], &temp_deg[i]) != 2) {
            std::fprintf(stderr, "Malformed (start,deg) at node %d\n", i);
            fclose(fp);
            free(temp_starts);
            free(temp_deg);
            std::exit(1);
        }
    }

    int source, m;
    if (fscanf(fp, "%d", &source) != 1) {
        std::fprintf(stderr, "Malformed: missing source\n");
        fclose(fp);
        free(temp_starts);
        free(temp_deg);
        std::exit(1);
    }
    if (fscanf(fp, "%d", &m) != 1) {
        std::fprintf(stderr, "Malformed: missing m\n");
        fclose(fp);
        free(temp_starts);
        free(temp_deg);
        std::exit(1);
    }

    // Read edges
    int* temp_edge_dst = (int*)malloc(sizeof(int) * m);
    if (!temp_edge_dst) {
        std::fprintf(stderr, "Failed to allocate temp edge array\n");
        fclose(fp);
        free(temp_starts);
        free(temp_deg);
        std::exit(1);
    }
    
    int min_dst = std::numeric_limits<int>::max();
    int max_dst = std::numeric_limits<int>::min();
    for (int i = 0; i < m; ++i) {
        int id, cost;
        if (fscanf(fp, "%d %d", &id, &cost) != 2) {
            std::fprintf(stderr, "Malformed edge at %d\n", i);
            fclose(fp);
            free(temp_starts);
            free(temp_deg);
            free(temp_edge_dst);
            std::exit(1);
        }
        temp_edge_dst[i] = id;
        min_dst = std::min(min_dst, id);
        max_dst = std::max(max_dst, id);
    }
    fclose(fp);

    // Detect 1-based indexing
    bool starts_one_based = false;
    for (int i = 0; i < n; ++i) {
        if ((long long)temp_starts[i] + temp_deg[i] > (long long)m) {
            starts_one_based = true;
            break;
        }
    }
    if (starts_one_based) {
        for (int i = 0; i < n; ++i) temp_starts[i]--;
    }

    bool ids_one_based = (min_dst >= 1 && max_dst == n);
    if (ids_one_based) {
        for (int i = 0; i < m; ++i) temp_edge_dst[i]--;
        source--;
    }

    if (source < 0 || source >= n) {
        std::fprintf(stderr, "[error] source %d out of range\n", source);
        free(temp_starts);
        free(temp_deg);
        free(temp_edge_dst);
        std::exit(1);
    }

    // Allocate pinned memory for CSR
    CSR G;
    G.n = n;
    G.src = source;

    cudaError_t err = cudaMallocHost(&G.row_off, sizeof(int) * (n + 1));
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMallocHost failed for row_off: %s\n", cudaGetErrorString(err));
        free(temp_starts);
        free(temp_deg);
        free(temp_edge_dst);
        std::exit(1);
    }

    // Build row offsets
    G.row_off[0] = 0;
    for (int i = 0; i < n; ++i) {
        G.row_off[i + 1] = G.row_off[i] + temp_deg[i];
    }
    G.m = G.row_off[n];

    err = cudaMallocHost(&G.col_idx, sizeof(int) * G.m);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMallocHost failed for col_idx: %s\n", cudaGetErrorString(err));
        cudaFreeHost(G.row_off);
        free(temp_starts);
        free(temp_deg);
        free(temp_edge_dst);
        std::exit(1);
    }

    // Fill column indices
    for (int v = 0; v < n; ++v) {
        int s = temp_starts[v];
        int d = temp_deg[v];
        int ro = G.row_off[v];
        for (int j = 0; j < d && ro + j < G.m; ++j) {
            int idx = s + j;
            if (idx >= 0 && idx < m) {
                int u = temp_edge_dst[idx];
                if (u >= 0 && u < n) {
                    G.col_idx[ro + j] = u;
                }
            }
        }
    }

    // Build transpose CSR for pull phase
    err = cudaMallocHost(&G.row_off_T, sizeof(int) * (n + 1));
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMallocHost failed for row_off_T: %s\n", cudaGetErrorString(err));
        cudaFreeHost(G.row_off);
        cudaFreeHost(G.col_idx);
        free(temp_starts);
        free(temp_deg);
        free(temp_edge_dst);
        std::exit(1);
    }

    memset(G.row_off_T, 0, sizeof(int) * (n + 1));
    for (int e = 0; e < G.m; ++e) {
        int u = G.col_idx[e];
        if (u >= 0 && u < n) G.row_off_T[u + 1]++;
    }
    for (int i = 0; i < n; ++i) {
        G.row_off_T[i + 1] += G.row_off_T[i];
    }

    err = cudaMallocHost(&G.col_idx_T, sizeof(int) * G.row_off_T[n]);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMallocHost failed for col_idx_T: %s\n", cudaGetErrorString(err));
        cudaFreeHost(G.row_off);
        cudaFreeHost(G.col_idx);
        cudaFreeHost(G.row_off_T);
        free(temp_starts);
        free(temp_deg);
        free(temp_edge_dst);
        std::exit(1);
    }

    int* cursor = (int*)malloc(sizeof(int) * n);
    memcpy(cursor, G.row_off_T, sizeof(int) * n);
    for (int v = 0; v < n; ++v) {
        int beg = G.row_off[v];
        int end = G.row_off[v + 1];
        for (int e = beg; e < end; ++e) {
            int u = G.col_idx[e];
            if (u >= 0 && u < n) {
                int pos = cursor[u]++;
                G.col_idx_T[pos] = v;
            }
        }
    }

    free(cursor);
    free(temp_starts);
    free(temp_deg);
    free(temp_edge_dst);
    
    return G;
}

// ---------------- Helpers ----------------
static inline int blocks_for(long long work_items, int tpb, int max_blocks) {
    if (work_items <= 0) return 1;
    long long b = (work_items + tpb - 1) / tpb;
    if (b < 1) b = 1;
    if (b > max_blocks) b = max_blocks;
    return (int)b;
}

// ---------------- One search ----------------
// The graph and the state of a search on the GPU
struct Device {
    int *row_out, *col_out, *row_in, *col_in;
    int *frontier, *next_frontier;
    unsigned long long *next;          // nodes and edges of the next frontier, see reserve()
    int *dist;
    uint32_t *visited;                 // one bit per node
    uint32_t *epoch_arr, epoch;        // nodes marked with the current epoch are in the frontier
    int *smallQ, *medQ, *largeQ;       // the frontier split by degree
    int *smallN, *medN, *largeN;
    NarrowState *narrow;
    int sm_count;
};

// Run one search. Returns the number of levels.
static int bfs(Device& d, const CSR& G, int source) {
    const int MAX_BLOCKS = std::max(1, d.sm_count * 8);
    {
        NVTX_RANGE("Reset");
        CUDA_CHECK(cudaMemset(d.dist, 0xFF, sizeof(int)*G.n));       // -1 = not reached
        CUDA_CHECK(cudaMemset(d.visited, 0, sizeof(uint32_t)*((G.n + 31) / 32)));
        init_search<<<1,1>>>(d.frontier, d.visited, d.dist, source);
    }

    int level = 0, fsz = 1;
    bool in_pull = false;
    unsigned long long frontier_edges = G.row_off[source + 1] - G.row_off[source];
    unsigned long long visited_edges = 0ull;

    while (fsz > 0) {
        NVTX_RANGE("Level");

        // Decide push or pull (Ligra heuristic)
        bool narrow = fsz <= NARROW_NODES && frontier_edges <= NARROW_EDGES;
        bool want_pull = (!in_pull) && !narrow && (frontier_edges > (unsigned long long)((G.m - visited_edges) / ALPHA));
        bool want_push = ( in_pull) && (narrow || fsz < (int)(G.n / BETA));
        if (want_pull) in_pull = true;
        else if (want_push) in_pull = false;

        if (narrow) {
            NVTX_RANGE("Narrow levels");
            // The degree buckets are not in use here, so two of them hold the edge positions
            CUDA_CHECK(cudaMemset(d.next, 0, sizeof(unsigned long long)));
            void* args[] = { &d.row_out, &d.col_out, &d.frontier, &d.next_frontier, &d.smallQ, &d.medQ,
                             &d.visited, &d.dist, &d.narrow, &d.next, &fsz, &level };
            CUDA_CHECK(cudaLaunchCooperativeKernel((void*)bfs_narrow_levels, dim3(d.sm_count), dim3(TPB), args, 0, 0));
            NarrowState r;
            CUDA_CHECK(cudaMemcpy(&r, d.narrow, sizeof(r), cudaMemcpyDeviceToHost));
            fsz = node_count(r.next);
            frontier_edges = edge_count(r.next);
            visited_edges += r.edges_added;
            level += r.levels;
            if (r.in_other) std::swap(d.frontier, d.next_frontier);
            continue;
        }

        CUDA_CHECK(cudaMemset(d.next, 0, sizeof(unsigned long long)));

        if (in_pull) {
            NVTX_RANGE("Pull");
            if (++d.epoch == 0u) { // rare wrap-around
                CUDA_CHECK(cudaMemset(d.epoch_arr, 0, sizeof(uint32_t)*G.n));
                d.epoch = 1;
            }
            {
                int blocks = blocks_for(fsz, TPB, MAX_BLOCKS);
                mark_frontier_epoch<<<blocks, TPB>>>(d.frontier, fsz, d.epoch_arr, d.epoch);
            }
            {
                int blocks = blocks_for(G.n, TPB, MAX_BLOCKS);
                bfs_pull_kernel<<<blocks, TPB>>>(
                    d.row_in, d.col_in, d.row_out,
                    d.epoch_arr, d.epoch,
                    d.visited,
                    d.next_frontier, d.next,
                    d.dist, G.n, level
                );
            }
        } else {
            NVTX_RANGE("Push");
            // Bucket by degree
            CUDA_CHECK(cudaMemset(d.smallN, 0, sizeof(int)));
            CUDA_CHECK(cudaMemset(d.medN,   0, sizeof(int)));
            CUDA_CHECK(cudaMemset(d.largeN, 0, sizeof(int)));
            {
                int blocks = blocks_for(fsz, TPB, MAX_BLOCKS);
                bucket_by_degree<<<blocks, TPB>>>(d.frontier, fsz, d.row_out,
                                                  d.smallQ, d.medQ, d.largeQ,
                                                  d.smallN, d.medN, d.largeN);
            }

            // Read bucket sizes
            int h_smallN=0, h_medN=0, h_largeN=0;
            CUDA_CHECK(cudaMemcpy(&h_smallN, d.smallN, sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_medN,   d.medN,   sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_largeN, d.largeN, sizeof(int), cudaMemcpyDeviceToHost));

            // Small bucket
            if (h_smallN > 0) {
                int blocks = blocks_for(h_smallN, TPB, MAX_BLOCKS);
                bfs_push_small<<<blocks, TPB>>>(
                    d.row_out, d.col_out, d.smallQ, d.smallN,
                    d.next_frontier, d.next, d.visited, d.dist, level
                );
            }

            // Medium bucket
            if (h_medN > 0) {
                int blocks = std::min(MAX_BLOCKS, std::max(1, d.sm_count*6));
                bfs_push_medium<<<blocks, TPB>>>(
                    d.row_out, d.col_out, d.medQ, d.medN,
                    d.next_frontier, d.next, d.visited, d.dist, level
                );
            }

            // Large bucket
            if (h_largeN > 0) {
                int blocks = std::min(MAX_BLOCKS, std::max(1, d.sm_count*6));
                bfs_push_large<<<blocks, TPB>>>(
                    d.row_out, d.col_out, d.largeQ, d.largeN,
                    d.next_frontier, d.next, d.visited, d.dist, level
                );
            }
        }

        // Nodes and edges of the next frontier
        unsigned long long next = 0ull;
        CUDA_CHECK(cudaMemcpy(&next, d.next, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        fsz = node_count(next);
        frontier_edges = edge_count(next);
        visited_edges += frontier_edges;

        std::swap(d.frontier, d.next_frontier);
        ++level;
    }
    return level;
}

// ---------------- Main ----------------
int main(int argc, char** argv) {
    BfsOptions options = parse_bfs_options(argc, argv);

    std::printf("Reading %s\n", options.graph);
    CSR G = read_rodinia_csr_or_die(options.graph);
    const int transpose_edges = G.row_off_T[G.n];
    std::printf("Graph: %d nodes, %d stored edges\n", G.n, G.m);

    auto neighbours = [&](int v) {
        return Neighbours{G.col_idx + G.row_off[v], G.col_idx + G.row_off[v + 1]};
    };

    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    Device d{};
    d.sm_count = prop.multiProcessorCount;
    CUDA_CHECK(cudaMalloc(&d.row_out, sizeof(int)*(G.n+1)));
    CUDA_CHECK(cudaMalloc(&d.col_out, sizeof(int)*G.m));
    CUDA_CHECK(cudaMalloc(&d.row_in,  sizeof(int)*(G.n+1)));
    CUDA_CHECK(cudaMalloc(&d.col_in,  sizeof(int)*transpose_edges));
    CUDA_CHECK(cudaMalloc(&d.frontier,      sizeof(int)*G.n));
    CUDA_CHECK(cudaMalloc(&d.next_frontier, sizeof(int)*G.n));
    CUDA_CHECK(cudaMalloc(&d.next,      sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d.dist,      sizeof(int)*G.n));
    CUDA_CHECK(cudaMalloc(&d.visited,   sizeof(uint32_t)*((G.n + 31) / 32)));
    CUDA_CHECK(cudaMalloc(&d.epoch_arr, sizeof(uint32_t)*G.n));
    CUDA_CHECK(cudaMalloc(&d.smallQ, sizeof(int)*G.n));
    CUDA_CHECK(cudaMalloc(&d.medQ,   sizeof(int)*G.n));
    CUDA_CHECK(cudaMalloc(&d.largeQ, sizeof(int)*G.n));
    CUDA_CHECK(cudaMalloc(&d.smallN, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d.medN,   sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d.largeN, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d.narrow, sizeof(NarrowState)));
    CUDA_CHECK(cudaMemset(d.epoch_arr, 0, sizeof(uint32_t)*G.n));
    int* h_dist = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_dist, sizeof(int)*G.n));

    // Copy the graph and its transpose. Both are in pinned memory.
    CUDA_CHECK(cudaDeviceSynchronize());
    double start = now_ms();
    {
        NVTX_RANGE("Copy graph to GPU");
        CUDA_CHECK(cudaMemcpy(d.row_out, G.row_off,   sizeof(int)*(G.n+1), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.col_out, G.col_idx,   sizeof(int)*G.m, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.row_in,  G.row_off_T, sizeof(int)*(G.n+1), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.col_in,  G.col_idx_T, sizeof(int)*transpose_edges, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    double graph_copy_ms = now_ms() - start;

    std::vector<int> sources = pick_sources(G.n, neighbours, G.src, options.searches);
    if (sources.size() > 1) {
        NVTX_RANGE("Warm-up");   // not timed: CUDA loads the kernels when they first run
        bfs(d, G, sources[0]);
    }

    BfsReport report;
    bool correct = true;
    for (size_t i = 0; i < sources.size(); ++i) {
        start = now_ms();
        int levels;
        {
            NVTX_RANGE("Search");
            levels = bfs(d, G, sources[i]);
        }
        double searched = now_ms();
        {
            NVTX_RANGE("Copy result to host");
            CUDA_CHECK(cudaMemcpy(h_dist, d.dist, sizeof(int)*G.n, cudaMemcpyDeviceToHost));
        }
        double copied = now_ms();

        report.add(G.n, neighbours, sources[i], h_dist, levels, searched - start, copied - searched);
        if (options.check) correct = check_distances(G.n, neighbours, sources[i], h_dist) && correct;
        if (i == 0) write_distances("result_gunrock.txt", h_dist, G.n);
    }
    report.print(graph_copy_ms, sizeof(int) * (2.0*(G.n+1) + G.m + (double)transpose_edges));
    if (options.check) std::printf("Check:                %s\n", correct ? "all distances are correct" : "FAILED");

    cudaFree(d.row_out); cudaFree(d.col_out); cudaFree(d.row_in); cudaFree(d.col_in);
    cudaFree(d.frontier); cudaFree(d.next_frontier); cudaFree(d.next);
    cudaFree(d.dist); cudaFree(d.visited); cudaFree(d.epoch_arr);
    cudaFree(d.smallQ); cudaFree(d.medQ); cudaFree(d.largeQ);
    cudaFree(d.smallN); cudaFree(d.medN); cudaFree(d.largeN);
    cudaFree(d.narrow);
    cudaFreeHost(h_dist);
    return correct ? 0 : 1;
}
