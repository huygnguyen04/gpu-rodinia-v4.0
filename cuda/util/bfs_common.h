// Shared by BFS 3.1 and BFS 4.0, so that both are measured in the same way:
// command line, start nodes, timer, result check and printed summary.
#ifndef BFS_COMMON_H
#define BFS_COMMON_H

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// ---------------- Named ranges for the Nsight Systems timeline (make nvtx) ----------------
#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
struct NvtxRange {
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
};
#define NVTX_JOIN2(a, b) a##b
#define NVTX_JOIN(a, b) NVTX_JOIN2(a, b)
#define NVTX_RANGE(name) NvtxRange NVTX_JOIN(nvtx_range_, __LINE__)(name)
#else
#define NVTX_RANGE(name) ((void)0)
#endif

// ---------------- Command line ----------------
struct BfsOptions {
    const char* graph = nullptr;
    int  searches = 64;      // Graph500 and GAP both use 64 start nodes
    bool check = false;
};

static inline BfsOptions parse_bfs_options(int argc, char** argv) {
    BfsOptions o;
    bool ok = true;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) o.searches = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-check"))        o.check = true;
        else if (argv[i][0] != '-' && !o.graph)     o.graph = argv[i];
        else ok = false;
    }
    if (!ok || !o.graph || o.searches < 1) {
        fprintf(stderr, "Usage: %s <graph_file> [-n searches] [-check]\n"
                        "  -n 64    number of searches, each from another start node (default: 64)\n"
                        "  -check   compare every result with a serial search on the CPU\n", argv[0]);
        exit(1);
    }
    return o;
}

// ---------------- Graph access ----------------
// The neighbours of one node. The functions below take `neighbours(v)`, which returns this,
// so they work with the graph structures of both versions.
struct Neighbours {
    const int *first, *last;
    const int* begin() const { return first; }
    const int* end()   const { return last; }
    long long size()   const { return last - first; }
};

// The start node of the graph file, then random nodes that have at least one edge.
// The seed is fixed: every run and both versions use the same nodes.
template <class Graph>
static std::vector<int> pick_sources(int nodes, const Graph& neighbours, int first, int count) {
    std::vector<int> sources(1, first);
    std::mt19937_64 rng(1);
    for (long long tries = 0; (int)sources.size() < count && tries < 1000LL * count; ++tries) {
        int v = (int)(rng() % (unsigned long long)nodes);
        if (neighbours(v).size() > 0) sources.push_back(v);
    }
    return sources;
}

// Compare distances with a serial search
template <class Graph>
static bool check_distances(int nodes, const Graph& neighbours, int source, const int* dist) {
    std::vector<int> expected(nodes, -1), queue(1, source);
    queue.reserve(nodes);
    expected[source] = 0;
    for (size_t head = 0; head < queue.size(); ++head) {
        int v = queue[head];
        for (int u : neighbours(v))
            if (expected[u] < 0) { expected[u] = expected[v] + 1; queue.push_back(u); }
    }
    for (int v = 0; v < nodes; ++v)
        if (dist[v] != expected[v]) {
            fprintf(stderr, "WRONG: source %d, node %d has distance %d, expected %d\n",
                    source, v, dist[v], expected[v]);
            return false;
        }
    return true;
}

// ---------------- Timing and summary ----------------
static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

class BfsReport {
    std::vector<double> search_ms;
    double copy_ms = 0, ms_per_edge = 0;
    int with_edges = 0;

public:
    // One search. Its edges are all stored edges of the nodes it reached.
    template <class Graph>
    void add(int nodes, const Graph& neighbours, int source, const int* dist,
             int levels, double ms, double result_copy_ms) {
        long long reached = 0, edges = 0;
        for (int v = 0; v < nodes; ++v)
            if (dist[v] >= 0) { ++reached; edges += neighbours(v).size(); }
        search_ms.push_back(ms);
        copy_ms += result_copy_ms;
        if (edges > 0) { ms_per_edge += ms / edges; ++with_edges; }
        printf("Search %2d: source %d, %d levels, %lld nodes, %lld edges, %.3f ms\n",
               (int)search_ms.size(), source, levels, reached, edges, ms);
    }

    void print(double graph_copy_ms, double graph_bytes) const {
        double total = 0;
        for (double t : search_ms) total += t;
        const size_t n = search_ms.size();
        printf("\nCopy graph to GPU:    %.3f ms (%.1f MB, %.1f GB/s)\n",
               graph_copy_ms, graph_bytes / 1e6, graph_bytes / 1e6 / graph_copy_ms);
        printf("Search:               %.3f ms (mean of %d, fastest %.3f, slowest %.3f)\n",
               total / n, (int)n, *std::min_element(search_ms.begin(), search_ms.end()),
               *std::max_element(search_ms.begin(), search_ms.end()));
        printf("Copy result to host:  %.3f ms per search\n", copy_ms / n);
        if (with_edges)      // edges per ms / 1e6 = billion edges per second
            printf("Speed:                %.3f GTEPS (harmonic mean, stored edges)\n",
                   with_edges / ms_per_edge / 1e6);
    }
};

// Write the distances, in the format of the original Rodinia program
static inline void write_distances(const char* path, const int* dist, int nodes) {
    FILE* fp = fopen(path, "w");
    if (!fp) { fprintf(stderr, "Cannot write to %s\n", path); exit(1); }
    for (int v = 0; v < nodes; ++v) fprintf(fp, "%d) cost:%d\n", v, dist[v]);
    fclose(fp);
    printf("Distances of search 1 are in %s\n", path);
}

#endif
