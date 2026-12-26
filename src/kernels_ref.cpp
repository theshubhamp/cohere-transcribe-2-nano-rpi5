#include "kernels.h"

#include <algorithm>
#include <cmath>

namespace ct2n {
namespace ref {

void quantize_k128(const float *x, int M, int K, int8_t *q, float *scales) {
    const int n_groups = K / kActGroup;
    for (int m = 0; m < M; ++m) {
        const float *xr = x + static_cast<size_t>(m) * K;
        int8_t *qr = q + static_cast<size_t>(m) * K;
        float *sr = scales + static_cast<size_t>(m) * n_groups;
        for (int g = 0; g < n_groups; ++g) {
            const float *xg = xr + g * kActGroup;
            int8_t *qg = qr + g * kActGroup;
            float amax = 0.0f;
            for (int j = 0; j < kActGroup; ++j) {
                float v = std::fabs(xg[j]);
                if (v > amax) amax = v;
            }
            float s = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            sr[g] = s;
            for (int j = 0; j < kActGroup; ++j) {
                int v = static_cast<int>(std::nearbyintf(xg[j] * inv));
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qg[j] = static_cast<int8_t>(v);
            }
        }
    }
}

void rmsnorm_f32(const float *x, const float *w, float *out, int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float *xr = x + static_cast<size_t>(m) * D;
        float *orow = out + static_cast<size_t>(m) * D;
        double ss = 0.0;
        for (int j = 0; j < D; ++j) ss += static_cast<double>(xr[j]) * xr[j];
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
        for (int j = 0; j < D; ++j) orow[j] = xr[j] * inv * w[j];
    }
}

void gemm_q8_8x4(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    float *c, int M, int ldc,
    bool accumulate
) {
    const int N = W.N;
    const int K = W.K;
    const int n_groups = K / kActGroup;
    const int n_panels = (N + 7) / 8;
    const int k_chunks = K / 4;

    for (int m = 0; m < M; ++m) {
        const int8_t *ar = a_q + static_cast<size_t>(m) * K;
        const float *as = a_s + static_cast<size_t>(m) * n_groups;
        float *cr = c + static_cast<size_t>(m) * ldc;

        for (int p = 0; p < n_panels; ++p) {
            const int8_t *wp = W.q + static_cast<size_t>(p) * k_chunks * 32;
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (int g = 0; g < n_groups; ++g) {
                int32_t iacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                const int k4_start = g * (kActGroup / 4);
                const int k4_end = k4_start + (kActGroup / 4);
                for (int k4 = k4_start; k4 < k4_end; ++k4) {
                    const int8_t *ak = ar + k4 * 4;
                    const int8_t *wk = wp + k4 * 32;
                    for (int r = 0; r < 8; ++r) {
                        const int8_t *wr = wk + r * 4;
                        iacc[r] += static_cast<int32_t>(ak[0]) * wr[0] +
                                   static_cast<int32_t>(ak[1]) * wr[1] +
                                   static_cast<int32_t>(ak[2]) * wr[2] +
                                   static_cast<int32_t>(ak[3]) * wr[3];
                    }
                }
                const float sg = as[g];
                for (int r = 0; r < 8; ++r) {
                    acc[r] += static_cast<float>(iacc[r]) * sg;
                }
            }

            const int n0 = p * 8;
            for (int r = 0; r < 8; ++r) {
                int n = n0 + r;
                if (n >= N) break;
                float val = acc[r] * W.scales[n];
                if (W.bias) val += W.bias[n];
                if (accumulate) {
                    cr[n] += val;
                } else {
                    cr[n] = val;
                }
            }
        }
    }
}

void dequant_row_q8_8x4(const WeightQ8 &W, int row, float *out) {
    const int K = W.K;
    const int k_chunks = K / 4;
    const int p = row / 8;
    const int r = row % 8;
    const int8_t *wp = W.q + static_cast<size_t>(p) * k_chunks * 32 + r * 4;
    const float sc = W.scales[row];
    for (int k4 = 0; k4 < k_chunks; ++k4) {
        const int8_t *src = wp + k4 * 32;
        out[k4 * 4 + 0] = static_cast<float>(src[0]) * sc;
        out[k4 * 4 + 1] = static_cast<float>(src[1]) * sc;
        out[k4 * 4 + 2] = static_cast<float>(src[2]) * sc;
        out[k4 * 4 + 3] = static_cast<float>(src[3]) * sc;
    }
}

} // namespace ref
} // namespace ct2n
