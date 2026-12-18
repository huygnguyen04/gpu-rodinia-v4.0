/*
 * timing.h - Lightweight timing helpers for hotspot_modern.
 *
 * Provides:
 *   - CudaEventTimer  : RAII pair of cudaEvents + ms() to query elapsed time.
 *   - WallClock       : std::chrono::steady_clock based timer for end-to-end.
 *   - CUDA_OK(...)    : minimal error-checking macro.
 *
 * Header-only so the main translation unit (.cu) stays simple.
 */
#ifndef HOTSPOT_MODERN_TIMING_H
#define HOTSPOT_MODERN_TIMING_H

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_OK(call)                                                          \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr,                                               \
                         "[CUDA ERROR] %s:%d: %s -> %s\n",                     \
                         __FILE__, __LINE__, #call,                            \
                         cudaGetErrorString(_err));                            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

class CudaEventTimer {
public:
    explicit CudaEventTimer(cudaStream_t stream = 0) : stream_(stream) {
        CUDA_OK(cudaEventCreate(&start_));
        CUDA_OK(cudaEventCreate(&stop_));
    }
    ~CudaEventTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    CudaEventTimer(const CudaEventTimer&)            = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void start()  { CUDA_OK(cudaEventRecord(start_, stream_)); }
    void stop()   { CUDA_OK(cudaEventRecord(stop_,  stream_)); }

    /* Returns elapsed ms; synchronizes on stop event. */
    float ms() {
        CUDA_OK(cudaEventSynchronize(stop_));
        float t = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&t, start_, stop_));
        return t;
    }

    /*
     * Accumulating variant: call start()/stop() repeatedly inside a loop and
     * use accumulate_ms() to add each interval into total_ms_. Useful for
     * summing kernel time across multiple launches.
     */
    void accumulate() { total_ms_ += ms(); }
    float total_ms() const { return total_ms_; }
    void  reset()          { total_ms_ = 0.0f; }

private:
    cudaEvent_t  start_{};
    cudaEvent_t  stop_{};
    cudaStream_t stream_{};
    float        total_ms_ = 0.0f;
};

class WallClock {
public:
    using clock = std::chrono::steady_clock;
    void  start() { t0_ = clock::now(); }
    void  stop()  { t1_ = clock::now(); }
    float ms() const {
        return std::chrono::duration<float, std::milli>(t1_ - t0_).count();
    }
private:
    clock::time_point t0_{};
    clock::time_point t1_{};
};

#endif // HOTSPOT_MODERN_TIMING_H
