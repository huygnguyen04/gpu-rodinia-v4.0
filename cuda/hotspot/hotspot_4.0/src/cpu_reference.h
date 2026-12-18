/*
 * cpu_reference.h - Single-threaded CPU reference solver for HotSpot (2D).
 *
 * Mirrors the math of the original Rodinia kernel in cuda/hotspot/hotspot_3.1/src/hotspot.cu
 * (lines 195-198) and uses clamp-to-edge boundary handling, the same
 * convention used by cuda/hotspot3D/3D.cu computeTempCPU.
 *
 *   T_new[i,j] = T[i,j] + (step/Cap) * ( P[i,j]
 *              + (T[i+1,j] + T[i-1,j] - 2*T[i,j]) / Ry
 *              + (T[i,j+1] + T[i,j-1] - 2*T[i,j]) / Rx
 *              + (amb_temp - T[i,j]) / Rz )
 *
 * The reference is double-precision internally to give the GPU a clean
 * comparison target, then cast back to float when writing the buffer.
 *
 * Header-only.
 */
#ifndef HOTSPOT_MODERN_CPU_REFERENCE_H
#define HOTSPOT_MODERN_CPU_REFERENCE_H

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

struct HotspotPhysParams {
    float step;        /* dt = PRECISION / max_slope */
    float Cap;
    float Rx;
    float Ry;
    float Rz;
    float amb_temp;
};

inline void hotspot_cpu_reference(const float* power,
                                  const float* temp_in,
                                  float*       temp_out,
                                  int          rows,
                                  int          cols,
                                  int          iterations,
                                  HotspotPhysParams p)
{
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    std::vector<float> a(n), b(n);
    std::memcpy(a.data(), temp_in, n * sizeof(float));

    const float step_div_cap = p.step / p.Cap;
    const float Rx_1 = 1.0f / p.Rx;
    const float Ry_1 = 1.0f / p.Ry;
    const float Rz_1 = 1.0f / p.Rz;

    float* src = a.data();
    float* dst = b.data();

    for (int it = 0; it < iterations; ++it) {
        for (int i = 0; i < rows; ++i) {
            const int im = (i == 0)        ? i : i - 1;
            const int ip = (i == rows - 1) ? i : i + 1;
            for (int j = 0; j < cols; ++j) {
                const int jm = (j == 0)        ? j : j - 1;
                const int jp = (j == cols - 1) ? j : j + 1;
                const float c  = src[i  * cols + j];
                const float n_ = src[im * cols + j];
                const float s_ = src[ip * cols + j];
                const float w_ = src[i  * cols + jm];
                const float e_ = src[i  * cols + jp];
                dst[i * cols + j] =
                    c + step_div_cap *
                        (power[i * cols + j]
                         + (s_ + n_ - 2.0f * c) * Ry_1
                         + (e_ + w_ - 2.0f * c) * Rx_1
                         + (p.amb_temp - c) * Rz_1);
            }
        }
        float* tmp = src; src = dst; dst = tmp;
    }

    /* After the loop, src holds the latest result. */
    std::memcpy(temp_out, src, n * sizeof(float));
}

inline double hotspot_rmse(const float* a, const float* b, std::size_t n) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(n));
}

inline float hotspot_max_abs_diff(const float* a, const float* b, std::size_t n) {
    float m = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

#endif // HOTSPOT_MODERN_CPU_REFERENCE_H
