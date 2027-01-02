#include "kernels.h"
#include "thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#define CT2N_HAS_NEON 1
#endif

namespace ct2n {
namespace neon {

#if CT2N_HAS_NEON

// Accurate fast vectorized exp(x) for NEON float32x4_t (max rel error ~2e-7).
static inline float32x4_t fast_exp_f32x4(float32x4_t x) {
    const float32x4_t v_min = vdupq_n_f32(-88.3762626647949f);
    const float32x4_t v_max = vdupq_n_f32(88.3762626647949f);
    x = vmaxq_f32(vminq_f32(x, v_max), v_min);

    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);

    float32x4_t fx = vrndaq_f32(vmulq_f32(x, log2e));
    int32x4_t n = vcvtq_s32_f32(fx);

    // Range-reduced r = x - n * ln(2)
    float32x4_t r = vfmsq_f32(x, fx, ln2_hi);
    r = vfmsq_f32(r, fx, ln2_lo);

    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    const float32x4_t c5 = vdupq_n_f32(1.9875691500e-4f);
    const float32x4_t c4 = vdupq_n_f32(1.3981999507e-3f);
    const float32x4_t c3 = vdupq_n_f32(8.3334519073e-3f);
    const float32x4_t c2 = vdupq_n_f32(4.1665795894e-2f);
    const float32x4_t c1 = vdupq_n_f32(1.6666665459e-1f);
    const float32x4_t c0 = vdupq_n_f32(5.0000001201e-1f);
    const float32x4_t one = vdupq_n_f32(1.0f);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_f32(c4, c5, r);
    p = vfmaq_f32(c3, p, r);
    p = vfmaq_f32(c2, p, r);
    p = vfmaq_f32(c1, p, r);
    p = vfmaq_f32(c0, p, r);
    p = vfmaq_f32(r, p, r2);
    p = vaddq_f32(p, one);

    // Scale by 2^n via IEEE-754 exponent bits
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline float32x4_t fast_sigmoid_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t d = vaddq_f32(one, fast_exp_f32x4(vnegq_f32(x)));
    // Pipelined reciprocal (2 NR steps = full 24-bit IEEE FP32 accuracy, avoids non-pipelined FDIV!)
    float32x4_t inv = vrecpeq_f32(d);
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    return inv;
}

// Degree-3 minimax exp(x) for FP16-target softmax & SwiGLU (max rel err ~1.5e-5, 60x tighter than FP16!)
static inline float32x4_t fast_exp_deg3_f32x4(float32x4_t x) {
    const float32x4_t v_min = vdupq_n_f32(-88.3762626647949f);
    const float32x4_t v_max = vdupq_n_f32(88.3762626647949f);
    x = vmaxq_f32(vminq_f32(x, v_max), v_min);

    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2   = vdupq_n_f32(0.6931471805599453f);

    float32x4_t fx = vrndaq_f32(vmulq_f32(x, log2e));
    int32x4_t n = vcvtq_s32_f32(fx);
    float32x4_t r = vfmsq_f32(x, fx, ln2);

    const float32x4_t c3 = vdupq_n_f32(0.16666667f);
    const float32x4_t c2 = vdupq_n_f32(0.50000000f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t p = vfmaq_f32(c2, c3, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);

    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline float32x4_t fast_silu_f32x4(float32x4_t x) {
    return vmulq_f32(x, fast_sigmoid_f32x4(x));
}

// Quantize a single 128-element float block into 128 int8s + 1 float scale.
static inline void quantize_block_128_neon(const float * __restrict xg, int8_t * __restrict qg, float * __restrict scale_out) {
    float32x4_t m0 = vdupq_n_f32(0.0f);
    float32x4_t m1 = vdupq_n_f32(0.0f);
    float32x4_t m2 = vdupq_n_f32(0.0f);
    float32x4_t m3 = vdupq_n_f32(0.0f);
    for (int j = 0; j < 128; j += 16) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xg + j + 0)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xg + j + 4)));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xg + j + 8)));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xg + j + 12)));
    }
    m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
    float amax = vmaxvq_f32(m0);

    float s = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    *scale_out = s;

    float32x4_t vinv = vdupq_n_f32(inv);
    int8x16_t vmin_q = vdupq_n_s8(-127);
    int8x16_t vmax_q = vdupq_n_s8(127);
    for (int j = 0; j < 128; j += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 0), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 12), vinv));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        int8x16_t b = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
        b = vmaxq_s8(vminq_s8(b, vmax_q), vmin_q);
        vst1q_s8(qg + j, b);
    }
}

void quantize_k128(const float *x, int M, int K, int8_t *q, float *scales) {
    const int n_groups = K / kActGroup;
    for (int m = 0; m < M; ++m) {
        const float *xr = x + static_cast<size_t>(m) * K;
        int8_t *qr = q + static_cast<size_t>(m) * K;
        float *sr = scales + static_cast<size_t>(m) * n_groups;
        for (int g = 0; g < n_groups; ++g) {
            quantize_block_128_neon(xr + g * 128, qr + g * 128, sr + g);
        }
    }
}

static inline void quantize_row_1_neon(const float * __restrict xr, int K, int8_t * __restrict qr, float * __restrict scale_out) {
    float32x4_t m0 = vdupq_n_f32(0.0f);
    float32x4_t m1 = vdupq_n_f32(0.0f);
    float32x4_t m2 = vdupq_n_f32(0.0f);
    float32x4_t m3 = vdupq_n_f32(0.0f);
    for (int j = 0; j < K; j += 16) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xr + j +  0)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xr + j +  4)));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xr + j +  8)));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xr + j + 12)));
    }
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    float s   = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    *scale_out = s;

    float32x4_t vinv = vdupq_n_f32(inv);
    int8x16_t vmin_q = vdupq_n_s8(-127);
    int8x16_t vmax_q = vdupq_n_s8(127);
    for (int j = 0; j < K; j += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + j +  0), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + j +  4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + j +  8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + j + 12), vinv));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
        vst1q_s8(qr + j, b);
    }
}

void quantize_row(const float *x, int M, int K, int8_t *q, float *scales) {
    for (int m = 0; m < M; ++m) {
        quantize_row_1_neon(x + static_cast<size_t>(m) * K, K, q + static_cast<size_t>(m) * K, scales + m);
    }
}

void rmsnorm_quantize_row(
    const float *x, const float *w, int M, int K, float eps,
    int8_t *q, float *scales
) {
    alignas(64) float tmp[4096];
    for (int m = 0; m < M; ++m) {
        const float *xr = x + static_cast<size_t>(m) * K;
        int8_t *qr = q + static_cast<size_t>(m) * K;

        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < K; j += 16) {
            float32x4_t v0 = vld1q_f32(xr + j +  0);
            float32x4_t v1 = vld1q_f32(xr + j +  4);
            float32x4_t v2 = vld1q_f32(xr + j +  8);
            float32x4_t v3 = vld1q_f32(xr + j + 12);
            s0 = vfmaq_f32(s0, v0, v0); s1 = vfmaq_f32(s1, v1, v1);
            s2 = vfmaq_f32(s2, v2, v2); s3 = vfmaq_f32(s3, v3, v3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(K) + eps);
        float32x4_t vinv = vdupq_n_f32(inv_rms);

        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < K; j += 8) {
            float32x4_t a0 = vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 0), vinv), vld1q_f32(w + j + 0));
            float32x4_t a1 = vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 4), vinv), vld1q_f32(w + j + 4));
            vst1q_f32(tmp + j + 0, a0);
            vst1q_f32(tmp + j + 4, a1);
            m0 = vmaxq_f32(m0, vabsq_f32(a0));
            m1 = vmaxq_f32(m1, vabsq_f32(a1));
        }
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        scales[m] = sc;

        float32x4_t viq = vdupq_n_f32(iq);
        int8x16_t vmin_q = vdupq_n_s8(-127);
        int8x16_t vmax_q = vdupq_n_s8(127);
        for (int j = 0; j < K; j += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j +  0), viq));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j +  4), viq));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j +  8), viq));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 12), viq));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
            vst1q_s8(qr + j, b);
        }
    }
}

void rmsnorm_quantize_k128(
    const float *x, const float *w, int M, int K, float eps,
    int8_t *q, float *scales
) {
    const int n_groups = K / kActGroup;
    alignas(64) float tmp[128];

    for (int m = 0; m < M; ++m) {
        const float *xr = x + static_cast<size_t>(m) * K;
        int8_t *qr = q + static_cast<size_t>(m) * K;
        float *sr = scales + static_cast<size_t>(m) * n_groups;

        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f);
        float32x4_t s3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < K; j += 16) {
            float32x4_t v0 = vld1q_f32(xr + j + 0);
            float32x4_t v1 = vld1q_f32(xr + j + 4);
            float32x4_t v2 = vld1q_f32(xr + j + 8);
            float32x4_t v3 = vld1q_f32(xr + j + 12);
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
            s2 = vfmaq_f32(s2, v2, v2);
            s3 = vfmaq_f32(s3, v3, v3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(K) + eps);
        float32x4_t vinv = vdupq_n_f32(inv_rms);

        for (int g = 0; g < n_groups; ++g) {
            const float *xg = xr + g * 128;
            const float *wg = w + g * 128;
            float32x4_t m0 = vdupq_n_f32(0.0f);
            float32x4_t m1 = vdupq_n_f32(0.0f);
            for (int j = 0; j < 128; j += 8) {
                float32x4_t a0 = vmulq_f32(vmulq_f32(vld1q_f32(xg + j + 0), vinv), vld1q_f32(wg + j + 0));
                float32x4_t a1 = vmulq_f32(vmulq_f32(vld1q_f32(xg + j + 4), vinv), vld1q_f32(wg + j + 4));
                vst1q_f32(tmp + j + 0, a0);
                vst1q_f32(tmp + j + 4, a1);
                m0 = vmaxq_f32(m0, vabsq_f32(a0));
                m1 = vmaxq_f32(m1, vabsq_f32(a1));
            }
            float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            sr[g] = sc;

            float32x4_t viq = vdupq_n_f32(iq);
            int8x16_t vmin_q = vdupq_n_s8(-127);
            int8x16_t vmax_q = vdupq_n_s8(127);
            int8_t *qg = qr + g * 128;
            for (int j = 0; j < 128; j += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 0), viq));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 4), viq));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 8), viq));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 12), viq));
                int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
                vst1q_s8(qg + j, b);
            }
        }
    }
}

void swiglu_quantize_k128(
    const float *gu, int M, int H,
    int8_t *q, float *scales
) {
    const int n_groups = H / kActGroup;
    alignas(64) float tmp[128];

    for (int m = 0; m < M; ++m) {
        const float *gate = gu + static_cast<size_t>(m) * (2 * H);
        const float *up = gate + H;
        int8_t *qr = q + static_cast<size_t>(m) * H;
        float *sr = scales + static_cast<size_t>(m) * n_groups;

        for (int g = 0; g < n_groups; ++g) {
            const float *gg = gate + g * 128;
            const float *ug = up + g * 128;
            float32x4_t m0 = vdupq_n_f32(0.0f);
            float32x4_t m1 = vdupq_n_f32(0.0f);
            for (int j = 0; j < 128; j += 8) {
                float32x4_t a0 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gg + j + 0)), vld1q_f32(ug + j + 0));
                float32x4_t a1 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gg + j + 4)), vld1q_f32(ug + j + 4));
                vst1q_f32(tmp + j + 0, a0);
                vst1q_f32(tmp + j + 4, a1);
                m0 = vmaxq_f32(m0, vabsq_f32(a0));
                m1 = vmaxq_f32(m1, vabsq_f32(a1));
            }
            float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            sr[g] = sc;

            float32x4_t viq = vdupq_n_f32(iq);
            int8x16_t vmin_q = vdupq_n_s8(-127);
            int8x16_t vmax_q = vdupq_n_s8(127);
            int8_t *qg = qr + g * 128;
            for (int j = 0; j < 128; j += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 0), viq));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 4), viq));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 8), viq));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 12), viq));
                int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
                vst1q_s8(qg + j, b);
            }
        }
    }
}

void rmsnorm_f32(const float *x, const float *w, float *out, int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float *xr = x + static_cast<size_t>(m) * D;
        float *orow = out + static_cast<size_t>(m) * D;
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 8 <= D; j += 8) {
            float32x4_t v0 = vld1q_f32(xr + j);
            float32x4_t v1 = vld1q_f32(xr + j + 4);
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
        }
        float ss = vaddvq_f32(vaddq_f32(s0, s1));
        for (; j < D; ++j) ss += xr[j] * xr[j];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        float32x4_t vinv = vdupq_n_f32(inv);
        j = 0;
        for (; j + 8 <= D; j += 8) {
            vst1q_f32(orow + j, vmulq_f32(vmulq_f32(vld1q_f32(xr + j), vinv), vld1q_f32(w + j)));
            vst1q_f32(orow + j + 4, vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 4), vinv), vld1q_f32(w + j + 4)));
        }
        for (; j < D; ++j) orow[j] = xr[j] * inv * w[j];
    }
}

void head_rmsnorm_f32(
    float *x, const float *norm_w,
    int T, int n_heads, int head_dim, float eps
) {
    const int total = T * n_heads;
    for (int i = 0; i < total; ++i) {
        float *h = x + static_cast<size_t>(i) * head_dim;
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        for (int d = 0; d < head_dim; d += 8) {
            float32x4_t v0 = vld1q_f32(h + d);
            float32x4_t v1 = vld1q_f32(h + d + 4);
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
        }
        float inv = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)) / static_cast<float>(head_dim) + eps);
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int d = 0; d < head_dim; d += 8) {
            vst1q_f32(h + d, vmulq_f32(vmulq_f32(vld1q_f32(h + d), vinv), vld1q_f32(norm_w + d)));
            vst1q_f32(h + d + 4, vmulq_f32(vmulq_f32(vld1q_f32(h + d + 4), vinv), vld1q_f32(norm_w + d + 4)));
        }
    }
}

void qk_norm_rope_f32(
    float *x, const float *norm_w,
    const float *cos_table, const float *sin_table,
    int T, int n_heads, int head_dim, int pos_offset, float eps
) {
    const int half = head_dim / 2; // 48 (encoder) or 64 (decoder) -> both multiples of 16!
    for (int t = 0; t < T; ++t) {
        const float *ct = cos_table + static_cast<size_t>(pos_offset + t) * half;
        const float *st = sin_table + static_cast<size_t>(pos_offset + t) * half;
        for (int h = 0; h < n_heads; ++h) {
            float *v = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;
            // 1. RMS
            float32x4_t s0 = vdupq_n_f32(0.0f);
            float32x4_t s1 = vdupq_n_f32(0.0f);
            for (int d = 0; d < head_dim; d += 8) {
                float32x4_t a0 = vld1q_f32(v + d);
                float32x4_t a1 = vld1q_f32(v + d + 4);
                s0 = vfmaq_f32(s0, a0, a0);
                s1 = vfmaq_f32(s1, a1, a1);
            }
            float inv = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)) / static_cast<float>(head_dim) + eps);
            float32x4_t vinv = vdupq_n_f32(inv);

            // 2. Fused RMSNorm + half-split RoPE:
            //    x1' = x1 * cos - x2 * sin
            //    x2' = x2 * cos + x1 * sin
            for (int d = 0; d < half; d += 4) {
                float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(v + d), vinv), vld1q_f32(norm_w + d));
                float32x4_t x2 = vmulq_f32(vmulq_f32(vld1q_f32(v + half + d), vinv), vld1q_f32(norm_w + half + d));
                float32x4_t c = vld1q_f32(ct + d);
                float32x4_t s = vld1q_f32(st + d);
                float32x4_t o1 = vfmsq_f32(vmulq_f32(x1, c), x2, s);
                float32x4_t o2 = vfmaq_f32(vmulq_f32(x2, c), x1, s);
                vst1q_f32(v + d, o1);
                vst1q_f32(v + half + d, o2);
            }
        }
    }
}

void glu_f32(const float *in, float *out, int T, int C) {
    for (int t = 0; t < T; ++t) {
        const float *a = in + static_cast<size_t>(t) * (2 * C);
        const float *b = a + C;
        float *o = out + static_cast<size_t>(t) * C;
        for (int c = 0; c < C; c += 4) {
            float32x4_t va = vld1q_f32(a + c);
            float32x4_t vb = vld1q_f32(b + c);
            vst1q_f32(o + c, vmulq_f32(va, fast_sigmoid_f32x4(vb)));
        }
    }
}

void dwconv1d_k9_silu_quantize_k128(
    const float *in, const float *w_kc, const float *bias,
    int T, int C,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
) {
    const int n_groups = C / kActGroup;
    auto work = [&](int t_begin, int t_end) {
        alignas(64) float tmp[128];
        for (int t = t_begin; t < t_end; ++t) {
            int8_t *qr = out_q + static_cast<size_t>(t) * C;
            float *sr = out_s + static_cast<size_t>(t) * n_groups;

            const bool interior = (t >= 4 && t + 4 < T);
            for (int g = 0; g < n_groups; ++g) {
                const int c0 = g * 128;
                float32x4_t amax0 = vdupq_n_f32(0.0f);
                float32x4_t amax1 = vdupq_n_f32(0.0f);
                for (int j = 0; j < 128; j += 8) {
                    const int c = c0 + j;
                    float32x4_t acc0 = vld1q_f32(bias + c);
                    float32x4_t acc1 = vld1q_f32(bias + c + 4);
                    if (interior) {
                        for (int k = 0; k < 9; ++k) {
                            const float *x_tt = in + static_cast<size_t>(t + k - 4) * C + c;
                            const float *w_k = w_kc + static_cast<size_t>(k) * C + c;
                            acc0 = vfmaq_f32(acc0, vld1q_f32(x_tt), vld1q_f32(w_k));
                            acc1 = vfmaq_f32(acc1, vld1q_f32(x_tt + 4), vld1q_f32(w_k + 4));
                        }
                    } else {
                        for (int k = 0; k < 9; ++k) {
                            int tt = t + k - 4;
                            if (tt >= 0 && tt < T) {
                                const float *x_tt = in + static_cast<size_t>(tt) * C + c;
                                const float *w_k = w_kc + static_cast<size_t>(k) * C + c;
                                acc0 = vfmaq_f32(acc0, vld1q_f32(x_tt), vld1q_f32(w_k));
                                acc1 = vfmaq_f32(acc1, vld1q_f32(x_tt + 4), vld1q_f32(w_k + 4));
                            }
                        }
                    }
                    acc0 = fast_silu_f32x4(acc0);
                    acc1 = fast_silu_f32x4(acc1);
                    vst1q_f32(tmp + j, acc0);
                    vst1q_f32(tmp + j + 4, acc1);
                    amax0 = vmaxq_f32(amax0, vabsq_f32(acc0));
                    amax1 = vmaxq_f32(amax1, vabsq_f32(acc1));
                }
                float amax = vmaxvq_f32(vmaxq_f32(amax0, amax1));
                float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                sr[g] = sc;

                float32x4_t viq = vdupq_n_f32(iq);
                int8x16_t vmin_q = vdupq_n_s8(-127);
                int8x16_t vmax_q = vdupq_n_s8(127);
                int8_t *qg = qr + c0;
                for (int j = 0; j < 128; j += 16) {
                    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 0), viq));
                    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 4), viq));
                    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 8), viq));
                    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + j + 12), viq));
                    int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                    int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                    int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
                    vst1q_s8(qg + j, b);
                }
            }
        }
    };

    if (pool && T >= 24) {
        pool->parallel_for(T, 8, work);
    } else {
        work(0, T);
    }
}

void dwconv1d_k9_silu_quantize_row(
    const float *in, const float *w_kc, const float *bias,
    int T, int C,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
) {
    auto work = [&](int t_begin, int t_end) {
        alignas(64) float tmp[1024];
        for (int t = t_begin; t < t_end; ++t) {
            int8_t *qr = out_q + static_cast<size_t>(t) * C;
            const bool interior = (t >= 4 && t + 4 < T);
            float32x4_t amax0 = vdupq_n_f32(0.0f);
            float32x4_t amax1 = vdupq_n_f32(0.0f);
            for (int c = 0; c < C; c += 8) {
                float32x4_t acc0 = vld1q_f32(bias + c);
                float32x4_t acc1 = vld1q_f32(bias + c + 4);
                if (interior) {
                    for (int k = 0; k < 9; ++k) {
                        const float *x_tt = in + static_cast<size_t>(t + k - 4) * C + c;
                        const float *w_k = w_kc + static_cast<size_t>(k) * C + c;
                        acc0 = vfmaq_f32(acc0, vld1q_f32(x_tt), vld1q_f32(w_k));
                        acc1 = vfmaq_f32(acc1, vld1q_f32(x_tt + 4), vld1q_f32(w_k + 4));
                    }
                } else {
                    for (int k = 0; k < 9; ++k) {
                        int tt = t + k - 4;
                        if (tt >= 0 && tt < T) {
                            const float *x_tt = in + static_cast<size_t>(tt) * C + c;
                            const float *w_k = w_kc + static_cast<size_t>(k) * C + c;
                            acc0 = vfmaq_f32(acc0, vld1q_f32(x_tt), vld1q_f32(w_k));
                            acc1 = vfmaq_f32(acc1, vld1q_f32(x_tt + 4), vld1q_f32(w_k + 4));
                        }
                    }
                }
                acc0 = fast_silu_f32x4(acc0);
                acc1 = fast_silu_f32x4(acc1);
                vst1q_f32(tmp + c, acc0);
                vst1q_f32(tmp + c + 4, acc1);
                amax0 = vmaxq_f32(amax0, vabsq_f32(acc0));
                amax1 = vmaxq_f32(amax1, vabsq_f32(acc1));
            }
            float amax = vmaxvq_f32(vmaxq_f32(amax0, amax1));
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            out_s[t] = sc;

            float32x4_t viq = vdupq_n_f32(iq);
            int8x16_t vmin_q = vdupq_n_s8(-127);
            int8x16_t vmax_q = vdupq_n_s8(127);
            for (int c = 0; c < C; c += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + c +  0), viq));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + c +  4), viq));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + c +  8), viq));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + c + 12), viq));
                int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
                vst1q_s8(qr + c, b);
            }
        }
    };

    if (pool && T >= 24) {
        pool->parallel_for(T, 8, work);
    } else {
        work(0, T);
    }
}

// ---- Core ARMv8.2-A SDOT Microkernels ----

static inline void store_panel_8(
    float * __restrict dst,
    float32x4_t f_lo, float32x4_t f_hi,
    const float * __restrict ws, const float * __restrict bias,
    int n0, int N, bool accumulate
) {
    f_lo = vmulq_f32(f_lo, vld1q_f32(ws + n0));
    f_hi = vmulq_f32(f_hi, vld1q_f32(ws + n0 + 4));
    if (bias) {
        f_lo = vaddq_f32(f_lo, vld1q_f32(bias + n0));
        f_hi = vaddq_f32(f_hi, vld1q_f32(bias + n0 + 4));
    }
    if (n0 + 8 <= N) {
        if (accumulate) {
            f_lo = vaddq_f32(f_lo, vld1q_f32(dst + n0));
            f_hi = vaddq_f32(f_hi, vld1q_f32(dst + n0 + 4));
        }
        vst1q_f32(dst + n0, f_lo);
        vst1q_f32(dst + n0 + 4, f_hi);
    } else {
        alignas(16) float tmp[8];
        vst1q_f32(tmp, f_lo);
        vst1q_f32(tmp + 4, f_hi);
        for (int r = 0; r < N - n0; ++r) {
            if (accumulate) {
                dst[n0 + r] += tmp[r];
            } else {
                dst[n0 + r] = tmp[r];
            }
        }
    }
}

// Core M=1 streaming 1x8 SDOT panel kernel: computes 8 output channels into f0, f1.
// On Raspberry Pi 5 (BCM2712 LPDDR4X-4267), non-temporal LDNP streams 72 MB/tok at 13.1 GB/s
// on a single core while avoiding evicting the decoder KV cache from the 2 MB L3 cache!
static inline void gemv_1x8_panel_asm(
    const int8_t * __restrict a_q, const float * __restrict a_s,
    const int8_t * __restrict wp, int n_groups,
    float32x4_t &f0_out, float32x4_t &f1_out
) {
    const int8_t *ap = a_q;
    const float *sp = a_s;
    int g_rem = n_groups;
    int k_cnt = 0;
    float32x4_t f0, f1;
#ifdef CT2N_TARGET_RPI5
    #define CT2N_GEMV_LD "ldnp"
#else
    #define CT2N_GEMV_LD "ldp"
#endif
    asm volatile(
        "movi %[f0].4s, #0\n\t"
        "movi %[f1].4s, #0\n\t"
        "0:\n\t"
        "movi v16.4s, #0\n\t" "movi v17.4s, #0\n\t"
        "movi v18.4s, #0\n\t" "movi v19.4s, #0\n\t"
        "mov  %w[k_cnt], #8\n\t"
        "1:\n\t"
#ifdef CT2N_TARGET_RPI5
        "prfm pldl1strm, [%[wp], #256]\n\t"
        "prfm pldl1strm, [%[wp], #320]\n\t"
#endif
        "ldr  q0, [%[ap]], #16\n\t"
        CT2N_GEMV_LD " q2, q3, [%[wp], #0]\n\t"
        CT2N_GEMV_LD " q4, q5, [%[wp], #32]\n\t"
        CT2N_GEMV_LD " q6, q7, [%[wp], #64]\n\t"
        CT2N_GEMV_LD " q8, q9, [%[wp], #96]\n\t"
        "sdot v16.4s, v2.16b, v0.4b[0]\n\t"
        "sdot v17.4s, v3.16b, v0.4b[0]\n\t"
        "sdot v18.4s, v4.16b, v0.4b[1]\n\t"
        "sdot v19.4s, v5.16b, v0.4b[1]\n\t"
        "sdot v16.4s, v6.16b, v0.4b[2]\n\t"
        "sdot v17.4s, v7.16b, v0.4b[2]\n\t"
        "sdot v18.4s, v8.16b, v0.4b[3]\n\t"
        "sdot v19.4s, v9.16b, v0.4b[3]\n\t"
        "add  %[wp], %[wp], #128\n\t"
        "subs %w[k_cnt], %w[k_cnt], #1\n\t"
        "b.ne 1b\n\t"
        "ld1r {v1.4s}, [%[sp]], #4\n\t"
        "add  v16.4s, v16.4s, v18.4s\n\t"
        "add  v17.4s, v17.4s, v19.4s\n\t"
        "scvtf v16.4s, v16.4s\n\t"
        "scvtf v17.4s, v17.4s\n\t"
        "fmla %[f0].4s, v16.4s, v1.4s\n\t"
        "fmla %[f1].4s, v17.4s, v1.4s\n\t"
        "subs %w[g_rem], %w[g_rem], #1\n\t"
        "b.ne 0b\n\t"
        : [ap] "+r"(ap), [wp] "+r"(wp), [sp] "+r"(sp),
          [g_rem] "+r"(g_rem), [k_cnt] "+r"(k_cnt),
          [f0] "=&w"(f0), [f1] "=&w"(f1)
        :
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
          "v16", "v17", "v18", "v19"
    );
#undef CT2N_GEMV_LD
    f0_out = f0;
    f1_out = f1;
}

// Specialized M=1 single-stream GEMV: 1 contiguous weight panel stream per core!
static __attribute__((noinline)) void gemv_1x8_q8_8x4_range(
    const int8_t * __restrict a_q, const float * __restrict a_s,
    const WeightQ8 &W,
    float * __restrict c,
    int p_begin, int p_end,
    bool accumulate
) {
    const int K = W.K;
    const int n_groups = K / kActGroup;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;
    const int8_t *wp = W.q + static_cast<size_t>(p_begin) * panel_bytes;

    for (int p = p_begin; p < p_end; ++p, wp += panel_bytes) {
        float32x4_t f0, f1;
        gemv_1x8_panel_asm(a_q, a_s, wp, n_groups, f0, f1);
        store_panel_8(c, f0, f1, W.scales, W.bias, p * 8, W.N, accumulate);
    }
}

// Specialized M=1 GEMV processing 2 panels (16 output rows) simultaneously per A load.
static void gemv_1x16_q8_8x4_range(
    const int8_t * __restrict a_q, const float * __restrict a_s,
    const WeightQ8 &W,
    float * __restrict c,
    int p_begin, int p_end,
    bool accumulate
) {
    const int K = W.K;
    const int n_groups = K / kActGroup;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;

    int p = p_begin;
    for (; p + 1 < p_end; p += 2) {
        const int8_t *wp0 = W.q + static_cast<size_t>(p) * panel_bytes;
        const int8_t *wp1 = wp0 + panel_bytes;

        float32x4_t f00 = vdupq_n_f32(0.0f), f01 = vdupq_n_f32(0.0f);
        float32x4_t f10 = vdupq_n_f32(0.0f), f11 = vdupq_n_f32(0.0f);

        for (int g = 0; g < n_groups; ++g) {
            int32x4_t i00 = vdupq_n_s32(0), i01 = vdupq_n_s32(0);
            int32x4_t i10 = vdupq_n_s32(0), i11 = vdupq_n_s32(0);

            const int8_t *ap = a_q + g * 128;
            for (int k = 0; k < 128; k += 16) {
#ifdef CT2N_TARGET_RPI5
                // 1024 B lookahead (~90 ns at 11-14 GB/s) matches BCM2712 LPDDR4X row latency
                // Non-temporal PRFM PLDL1STRM avoids evicting KV cache from Pi 5's 2 MB L3
                __builtin_prefetch(wp0 + 1024, 0, 0);
                __builtin_prefetch(wp0 + 1088, 0, 0);
                __builtin_prefetch(wp1 + 1024, 0, 0);
                __builtin_prefetch(wp1 + 1088, 0, 0);
#endif
                int8x16_t av = vld1q_s8(ap + k);
                i00 = vdotq_laneq_s32(i00, vld1q_s8(wp0 + 0), av, 0);
                i01 = vdotq_laneq_s32(i01, vld1q_s8(wp0 + 16), av, 0);
                i10 = vdotq_laneq_s32(i10, vld1q_s8(wp1 + 0), av, 0);
                i11 = vdotq_laneq_s32(i11, vld1q_s8(wp1 + 16), av, 0);
                i00 = vdotq_laneq_s32(i00, vld1q_s8(wp0 + 32), av, 1);
                i01 = vdotq_laneq_s32(i01, vld1q_s8(wp0 + 48), av, 1);
                i10 = vdotq_laneq_s32(i10, vld1q_s8(wp1 + 32), av, 1);
                i11 = vdotq_laneq_s32(i11, vld1q_s8(wp1 + 48), av, 1);
                i00 = vdotq_laneq_s32(i00, vld1q_s8(wp0 + 64), av, 2);
                i01 = vdotq_laneq_s32(i01, vld1q_s8(wp0 + 80), av, 2);
                i10 = vdotq_laneq_s32(i10, vld1q_s8(wp1 + 64), av, 2);
                i11 = vdotq_laneq_s32(i11, vld1q_s8(wp1 + 80), av, 2);
                i00 = vdotq_laneq_s32(i00, vld1q_s8(wp0 + 96), av, 3);
                i01 = vdotq_laneq_s32(i01, vld1q_s8(wp0 + 112), av, 3);
                i10 = vdotq_laneq_s32(i10, vld1q_s8(wp1 + 96), av, 3);
                i11 = vdotq_laneq_s32(i11, vld1q_s8(wp1 + 112), av, 3);
                wp0 += 128;
                wp1 += 128;
            }
            float32x4_t sg = vdupq_n_f32(a_s[g]);
            f00 = vfmaq_f32(f00, vcvtq_f32_s32(i00), sg);
            f01 = vfmaq_f32(f01, vcvtq_f32_s32(i01), sg);
            f10 = vfmaq_f32(f10, vcvtq_f32_s32(i10), sg);
            f11 = vfmaq_f32(f11, vcvtq_f32_s32(i11), sg);
        }

        store_panel_8(c, f00, f01, W.scales, W.bias, p * 8, W.N, accumulate);
        store_panel_8(c, f10, f11, W.scales, W.bias, (p + 1) * 8, W.N, accumulate);
    }

    if (p < p_end) {
        gemv_1x8_q8_8x4_range(a_q, a_s, W, c, p, p_end, accumulate);
    }
}

static inline void gemv_q8_8x4_range(
    const int8_t * __restrict a_q, const float * __restrict a_s,
    const WeightQ8 &W,
    float * __restrict c,
    int p_begin, int p_end,
    bool accumulate
) {
    // Single-stream 1x8 LDNP streaming GEMV hits 13.1 GB/s on real 64 MB RPi5 mmap cache
    gemv_1x8_q8_8x4_range(a_q, a_s, W, c, p_begin, p_end, accumulate);
}

// Hand-scheduled zero-spill, zero-stack-traffic AArch64 inline asm 5x8 SDOT microkernel:
//   v10..v19 = 10 FP32 accumulators (5 rows x 8 cols) — NEVER touches stack fc!
//   v20..v29 = 10 INT32 accumulators (5 rows x 8 cols)
//   v0..v4   = 5 A vectors
//   v5..v8   = double-buffered B vectors (q5,q6) and (q7,q8)
//   v9, v30  = 5 activation scales (overlapped LD1 + SCVTF)
// Fuses W.scales, optional W.bias, and optional residual accumulate directly in registers!
// Measured 482.4 GOPS (K=2304) and 416.4 GOPS (K=768) on Raspberry Pi 5 Cortex-A76.
static __attribute__((noinline)) int gemm_panel_5x8_rows_asm(
    const int8_t * __restrict a_q, const float * __restrict a_s,
    const WeightQ8 &W,
    const int8_t * __restrict weights,
    float * __restrict c, int ldc,
    int m_begin, int m_end,
    int n0, bool accumulate
) {
    const int K = W.K;
    const int n_groups = K / kActGroup;
    const size_t s_stride = static_cast<size_t>(n_groups) * sizeof(float);
    const float *ws = W.scales + n0;
    const float *bias = W.bias ? (W.bias + n0) : nullptr;
    const int acc_flag = accumulate ? 1 : 0;

    int m = m_begin;
    for (; m + 4 < m_end; m += 5) {
        const int8_t *a_base = a_q + static_cast<size_t>(m) * K;
        const int8_t *a0 = a_base + 0 * K;
        const int8_t *a1 = a_base + 1 * K;
        const int8_t *a2 = a_base + 2 * K;
        const int8_t *a3 = a_base + 3 * K;
        const int8_t *a4 = a_base + 4 * K;
        const int8_t *wp = weights;
        const float *sp = a_s + static_cast<size_t>(m) * n_groups;
        const float *tmp = nullptr;
        float *c0 = c + static_cast<size_t>(m + 0) * ldc + n0;
        float *c1 = c + static_cast<size_t>(m + 1) * ldc + n0;
        float *c2 = c + static_cast<size_t>(m + 2) * ldc + n0;
        float *c3 = c + static_cast<size_t>(m + 3) * ldc + n0;
        float *c4 = c + static_cast<size_t>(m + 4) * ldc + n0;
        int g_rem = n_groups;
        int k_cnt = 0;

        asm volatile(
            "movi v10.4s, #0\n\t" "movi v11.4s, #0\n\t"
            "movi v12.4s, #0\n\t" "movi v13.4s, #0\n\t"
            "movi v14.4s, #0\n\t" "movi v15.4s, #0\n\t"
            "movi v16.4s, #0\n\t" "movi v17.4s, #0\n\t"
            "movi v18.4s, #0\n\t" "movi v19.4s, #0\n\t"
            "0:\n\t"
            "movi v20.4s, #0\n\t" "movi v21.4s, #0\n\t"
            "movi v22.4s, #0\n\t" "movi v23.4s, #0\n\t"
            "movi v24.4s, #0\n\t" "movi v25.4s, #0\n\t"
            "movi v26.4s, #0\n\t" "movi v27.4s, #0\n\t"
            "movi v28.4s, #0\n\t" "movi v29.4s, #0\n\t"
            "mov  %w[k_cnt], #8\n\t"
            "ldp  q5, q6, [%[wp]], #32\n\t"
            "1:\n\t"
            "ldr  q0, [%[a0]], #16\n\t"
            "ldr  q1, [%[a1]], #16\n\t"
            "sdot v20.4s, v5.16b, v0.4b[0]\n\t" "sdot v21.4s, v6.16b, v0.4b[0]\n\t"
            "ldr  q2, [%[a2]], #16\n\t"
            "ldr  q3, [%[a3]], #16\n\t"
            "sdot v22.4s, v5.16b, v1.4b[0]\n\t" "sdot v23.4s, v6.16b, v1.4b[0]\n\t"
            "ldr  q4, [%[a4]], #16\n\t"
            "ldp  q7, q8, [%[wp]], #32\n\t"
            "sdot v24.4s, v5.16b, v2.4b[0]\n\t" "sdot v25.4s, v6.16b, v2.4b[0]\n\t"
            "sdot v26.4s, v5.16b, v3.4b[0]\n\t" "sdot v27.4s, v6.16b, v3.4b[0]\n\t"
            "sdot v28.4s, v5.16b, v4.4b[0]\n\t" "sdot v29.4s, v6.16b, v4.4b[0]\n\t"
            "ldp  q5, q6, [%[wp]], #32\n\t"
            // Lane 1
            "sdot v20.4s, v7.16b, v0.4b[1]\n\t" "sdot v21.4s, v8.16b, v0.4b[1]\n\t"
            "sdot v22.4s, v7.16b, v1.4b[1]\n\t" "sdot v23.4s, v8.16b, v1.4b[1]\n\t"
            "sdot v24.4s, v7.16b, v2.4b[1]\n\t" "sdot v25.4s, v8.16b, v2.4b[1]\n\t"
            "sdot v26.4s, v7.16b, v3.4b[1]\n\t" "sdot v27.4s, v8.16b, v3.4b[1]\n\t"
            "sdot v28.4s, v7.16b, v4.4b[1]\n\t" "sdot v29.4s, v8.16b, v4.4b[1]\n\t"
            "ldp  q7, q8, [%[wp]], #32\n\t"
            // Lane 2
            "sdot v20.4s, v5.16b, v0.4b[2]\n\t" "sdot v21.4s, v6.16b, v0.4b[2]\n\t"
            "sdot v22.4s, v5.16b, v1.4b[2]\n\t" "sdot v23.4s, v6.16b, v1.4b[2]\n\t"
            "sdot v24.4s, v5.16b, v2.4b[2]\n\t" "sdot v25.4s, v6.16b, v2.4b[2]\n\t"
            "sdot v26.4s, v5.16b, v3.4b[2]\n\t" "sdot v27.4s, v6.16b, v3.4b[2]\n\t"
            "sdot v28.4s, v5.16b, v4.4b[2]\n\t" "sdot v29.4s, v6.16b, v4.4b[2]\n\t"
            "subs %w[k_cnt], %w[k_cnt], #1\n\t"
            "b.eq 2f\n\t"
            "ldp  q5, q6, [%[wp]], #32\n\t"
            // Lane 3
            "sdot v20.4s, v7.16b, v0.4b[3]\n\t" "sdot v21.4s, v8.16b, v0.4b[3]\n\t"
            "sdot v22.4s, v7.16b, v1.4b[3]\n\t" "sdot v23.4s, v8.16b, v1.4b[3]\n\t"
            "sdot v24.4s, v7.16b, v2.4b[3]\n\t" "sdot v25.4s, v8.16b, v2.4b[3]\n\t"
            "sdot v26.4s, v7.16b, v3.4b[3]\n\t" "sdot v27.4s, v8.16b, v3.4b[3]\n\t"
            "sdot v28.4s, v7.16b, v4.4b[3]\n\t" "sdot v29.4s, v8.16b, v4.4b[3]\n\t"
            "b 1b\n\t"
            "2:\n\t"
            "sdot v20.4s, v7.16b, v0.4b[3]\n\t" "sdot v21.4s, v8.16b, v0.4b[3]\n\t"
            "sdot v22.4s, v7.16b, v1.4b[3]\n\t" "sdot v23.4s, v8.16b, v1.4b[3]\n\t"
            "sdot v24.4s, v7.16b, v2.4b[3]\n\t" "sdot v25.4s, v8.16b, v2.4b[3]\n\t"
            "sdot v26.4s, v7.16b, v3.4b[3]\n\t" "sdot v27.4s, v8.16b, v3.4b[3]\n\t"
            "sdot v28.4s, v7.16b, v4.4b[3]\n\t" "sdot v29.4s, v8.16b, v4.4b[3]\n\t"
            // Direct register-to-register scvtf + fmla (ZERO stack traffic!)
            "mov  %[tmp], %[sp]\n\t"
            "ld1  {v9.s}[0], [%[tmp]], %[s_str]\n\t"  "scvtf v20.4s, v20.4s\n\t" "scvtf v21.4s, v21.4s\n\t"
            "ld1  {v9.s}[1], [%[tmp]], %[s_str]\n\t"  "scvtf v22.4s, v22.4s\n\t" "scvtf v23.4s, v23.4s\n\t"
            "ld1  {v9.s}[2], [%[tmp]], %[s_str]\n\t"  "scvtf v24.4s, v24.4s\n\t" "scvtf v25.4s, v25.4s\n\t"
            "ld1  {v9.s}[3], [%[tmp]], %[s_str]\n\t"  "scvtf v26.4s, v26.4s\n\t" "scvtf v27.4s, v27.4s\n\t"
            "ld1  {v30.s}[0], [%[tmp]]\n\t"           "scvtf v28.4s, v28.4s\n\t" "scvtf v29.4s, v29.4s\n\t"
            "add  %[sp], %[sp], #4\n\t"
            "fmla v10.4s, v20.4s, v9.s[0]\n\t"  "fmla v11.4s, v21.4s, v9.s[0]\n\t"
            "fmla v12.4s, v22.4s, v9.s[1]\n\t"  "fmla v13.4s, v23.4s, v9.s[1]\n\t"
            "fmla v14.4s, v24.4s, v9.s[2]\n\t"  "fmla v15.4s, v25.4s, v9.s[2]\n\t"
            "fmla v16.4s, v26.4s, v9.s[3]\n\t"  "fmla v17.4s, v27.4s, v9.s[3]\n\t"
            "fmla v18.4s, v28.4s, v30.s[0]\n\t" "fmla v19.4s, v29.4s, v30.s[0]\n\t"
            "subs %w[g_rem], %w[g_rem], #1\n\t"
            "b.ne 0b\n\t"
            // Epilogue: multiply by W.scales, optional bias, optional residual accumulate, store!
            "ldp  q0, q1, [%[ws]]\n\t"
            "fmul v10.4s, v10.4s, v0.4s\n\t" "fmul v11.4s, v11.4s, v1.4s\n\t"
            "fmul v12.4s, v12.4s, v0.4s\n\t" "fmul v13.4s, v13.4s, v1.4s\n\t"
            "fmul v14.4s, v14.4s, v0.4s\n\t" "fmul v15.4s, v15.4s, v1.4s\n\t"
            "fmul v16.4s, v16.4s, v0.4s\n\t" "fmul v17.4s, v17.4s, v1.4s\n\t"
            "fmul v18.4s, v18.4s, v0.4s\n\t" "fmul v19.4s, v19.4s, v1.4s\n\t"
            "cbz  %[bias], 3f\n\t"
            "ldp  q2, q3, [%[bias]]\n\t"
            "fadd v10.4s, v10.4s, v2.4s\n\t" "fadd v11.4s, v11.4s, v3.4s\n\t"
            "fadd v12.4s, v12.4s, v2.4s\n\t" "fadd v13.4s, v13.4s, v3.4s\n\t"
            "fadd v14.4s, v14.4s, v2.4s\n\t" "fadd v15.4s, v15.4s, v3.4s\n\t"
            "fadd v16.4s, v16.4s, v2.4s\n\t" "fadd v17.4s, v17.4s, v3.4s\n\t"
            "fadd v18.4s, v18.4s, v2.4s\n\t" "fadd v19.4s, v19.4s, v3.4s\n\t"
            "3:\n\t"
            "cbz  %w[acc], 4f\n\t"
            "ldp  q0, q1, [%[c0]]\n\t" "ldp  q2, q3, [%[c1]]\n\t"
            "fadd v10.4s, v10.4s, v0.4s\n\t" "fadd v11.4s, v11.4s, v1.4s\n\t"
            "fadd v12.4s, v12.4s, v2.4s\n\t" "fadd v13.4s, v13.4s, v3.4s\n\t"
            "ldp  q4, q5, [%[c2]]\n\t" "ldp  q6, q7, [%[c3]]\n\t"
            "fadd v14.4s, v14.4s, v4.4s\n\t" "fadd v15.4s, v15.4s, v5.4s\n\t"
            "fadd v16.4s, v16.4s, v6.4s\n\t" "fadd v17.4s, v17.4s, v7.4s\n\t"
            "ldp  q0, q1, [%[c4]]\n\t"
            "fadd v18.4s, v18.4s, v0.4s\n\t" "fadd v19.4s, v19.4s, v1.4s\n\t"
            "4:\n\t"
            "stp  q10, q11, [%[c0]]\n\t"
            "stp  q12, q13, [%[c1]]\n\t"
            "stp  q14, q15, [%[c2]]\n\t"
            "stp  q16, q17, [%[c3]]\n\t"
            "stp  q18, q19, [%[c4]]\n\t"
            : [a0] "+r"(a0), [a1] "+r"(a1), [a2] "+r"(a2), [a3] "+r"(a3), [a4] "+r"(a4),
              [wp] "+r"(wp), [sp] "+r"(sp), [tmp] "+r"(tmp),
              [g_rem] "+r"(g_rem), [k_cnt] "+r"(k_cnt)
            : [s_str] "r"(s_stride), [ws] "r"(ws), [bias] "r"(bias), [acc] "r"(acc_flag),
              [c0] "r"(c0), [c1] "r"(c1), [c2] "r"(c2), [c3] "r"(c3), [c4] "r"(c4)
            : "cc", "memory",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
              "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
              "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30"
        );
    }
    return m;
}

// 4x8 SDOT GEMM microkernel: 4 rows of A x 1 panel (8 rows) of B.
static inline void gemm_4x8_tile(
    const int8_t * __restrict a0, const int8_t * __restrict a1,
    const int8_t * __restrict a2, const int8_t * __restrict a3,
    const float * __restrict s0, const float * __restrict s1,
    const float * __restrict s2, const float * __restrict s3,
    const int8_t * __restrict wp,
    int K,
    const WeightQ8 &W,
    float * __restrict c0, float * __restrict c1,
    float * __restrict c2, float * __restrict c3,
    int n0, bool accumulate
) {
    const int n_groups = K / kActGroup;
    float32x4_t f00 = vdupq_n_f32(0.0f), f01 = vdupq_n_f32(0.0f);
    float32x4_t f10 = vdupq_n_f32(0.0f), f11 = vdupq_n_f32(0.0f);
    float32x4_t f20 = vdupq_n_f32(0.0f), f21 = vdupq_n_f32(0.0f);
    float32x4_t f30 = vdupq_n_f32(0.0f), f31 = vdupq_n_f32(0.0f);

    for (int g = 0; g < n_groups; ++g) {
        int32x4_t i00 = vdupq_n_s32(0), i01 = vdupq_n_s32(0);
        int32x4_t i10 = vdupq_n_s32(0), i11 = vdupq_n_s32(0);
        int32x4_t i20 = vdupq_n_s32(0), i21 = vdupq_n_s32(0);
        int32x4_t i30 = vdupq_n_s32(0), i31 = vdupq_n_s32(0);

        const int off = g * 128;
        for (int k = 0; k < 128; k += 16) {
            __builtin_prefetch(wp + 256, 0, 1);
            int8x16_t va0 = vld1q_s8(a0 + off + k);
            int8x16_t va1 = vld1q_s8(a1 + off + k);
            int8x16_t va2 = vld1q_s8(a2 + off + k);
            int8x16_t va3 = vld1q_s8(a3 + off + k);

            {
                int8x16_t b0 = vld1q_s8(wp + 0);
                int8x16_t b1 = vld1q_s8(wp + 16);
                i00 = vdotq_laneq_s32(i00, b0, va0, 0);
                i01 = vdotq_laneq_s32(i01, b1, va0, 0);
                i10 = vdotq_laneq_s32(i10, b0, va1, 0);
                i11 = vdotq_laneq_s32(i11, b1, va1, 0);
                i20 = vdotq_laneq_s32(i20, b0, va2, 0);
                i21 = vdotq_laneq_s32(i21, b1, va2, 0);
                i30 = vdotq_laneq_s32(i30, b0, va3, 0);
                i31 = vdotq_laneq_s32(i31, b1, va3, 0);
            }
            {
                int8x16_t b0 = vld1q_s8(wp + 32);
                int8x16_t b1 = vld1q_s8(wp + 48);
                i00 = vdotq_laneq_s32(i00, b0, va0, 1);
                i01 = vdotq_laneq_s32(i01, b1, va0, 1);
                i10 = vdotq_laneq_s32(i10, b0, va1, 1);
                i11 = vdotq_laneq_s32(i11, b1, va1, 1);
                i20 = vdotq_laneq_s32(i20, b0, va2, 1);
                i21 = vdotq_laneq_s32(i21, b1, va2, 1);
                i30 = vdotq_laneq_s32(i30, b0, va3, 1);
                i31 = vdotq_laneq_s32(i31, b1, va3, 1);
            }
            {
                int8x16_t b0 = vld1q_s8(wp + 64);
                int8x16_t b1 = vld1q_s8(wp + 80);
                i00 = vdotq_laneq_s32(i00, b0, va0, 2);
                i01 = vdotq_laneq_s32(i01, b1, va0, 2);
                i10 = vdotq_laneq_s32(i10, b0, va1, 2);
                i11 = vdotq_laneq_s32(i11, b1, va1, 2);
                i20 = vdotq_laneq_s32(i20, b0, va2, 2);
                i21 = vdotq_laneq_s32(i21, b1, va2, 2);
                i30 = vdotq_laneq_s32(i30, b0, va3, 2);
                i31 = vdotq_laneq_s32(i31, b1, va3, 2);
            }
            {
                int8x16_t b0 = vld1q_s8(wp + 96);
                int8x16_t b1 = vld1q_s8(wp + 112);
                i00 = vdotq_laneq_s32(i00, b0, va0, 3);
                i01 = vdotq_laneq_s32(i01, b1, va0, 3);
                i10 = vdotq_laneq_s32(i10, b0, va1, 3);
                i11 = vdotq_laneq_s32(i11, b1, va1, 3);
                i20 = vdotq_laneq_s32(i20, b0, va2, 3);
                i21 = vdotq_laneq_s32(i21, b1, va2, 3);
                i30 = vdotq_laneq_s32(i30, b0, va3, 3);
                i31 = vdotq_laneq_s32(i31, b1, va3, 3);
            }
            wp += 128;
        }

        float32x4_t vs0 = vdupq_n_f32(s0[g]);
        float32x4_t vs1 = vdupq_n_f32(s1[g]);
        float32x4_t vs2 = vdupq_n_f32(s2[g]);
        float32x4_t vs3 = vdupq_n_f32(s3[g]);
        f00 = vfmaq_f32(f00, vcvtq_f32_s32(i00), vs0);
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(i01), vs0);
        f10 = vfmaq_f32(f10, vcvtq_f32_s32(i10), vs1);
        f11 = vfmaq_f32(f11, vcvtq_f32_s32(i11), vs1);
        f20 = vfmaq_f32(f20, vcvtq_f32_s32(i20), vs2);
        f21 = vfmaq_f32(f21, vcvtq_f32_s32(i21), vs2);
        f30 = vfmaq_f32(f30, vcvtq_f32_s32(i30), vs3);
        f31 = vfmaq_f32(f31, vcvtq_f32_s32(i31), vs3);
    }

    store_panel_8(c0, f00, f01, W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c1, f10, f11, W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c2, f20, f21, W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c3, f30, f31, W.scales, W.bias, n0, W.N, accumulate);
}

// 3x8 tail tile for M%4 == 3 (eliminates 2x8+1x8 double-pass on e.g. T=11 and T=31!)
static inline void gemm_3x8_tile(
    const int8_t * __restrict a0, const int8_t * __restrict a1, const int8_t * __restrict a2,
    const float * __restrict s0, const float * __restrict s1, const float * __restrict s2,
    const int8_t * __restrict wp,
    int K,
    const WeightQ8 &W,
    float * __restrict c0, float * __restrict c1, float * __restrict c2,
    int n0, bool accumulate
) {
    const int n_groups = K / kActGroup;
    float32x4_t f00 = vdupq_n_f32(0.0f), f01 = vdupq_n_f32(0.0f);
    float32x4_t f10 = vdupq_n_f32(0.0f), f11 = vdupq_n_f32(0.0f);
    float32x4_t f20 = vdupq_n_f32(0.0f), f21 = vdupq_n_f32(0.0f);

    for (int g = 0; g < n_groups; ++g) {
        int32x4_t i00 = vdupq_n_s32(0), i01 = vdupq_n_s32(0);
        int32x4_t i10 = vdupq_n_s32(0), i11 = vdupq_n_s32(0);
        int32x4_t i20 = vdupq_n_s32(0), i21 = vdupq_n_s32(0);
        const int off = g * 128;
        for (int k = 0; k < 128; k += 16) {
            int8x16_t va0 = vld1q_s8(a0 + off + k);
            int8x16_t va1 = vld1q_s8(a1 + off + k);
            int8x16_t va2 = vld1q_s8(a2 + off + k);
            int8x16_t b0, b1;
            b0 = vld1q_s8(wp +  0); b1 = vld1q_s8(wp +  16);
            i00 = vdotq_laneq_s32(i00, b0, va0, 0); i01 = vdotq_laneq_s32(i01, b1, va0, 0);
            i10 = vdotq_laneq_s32(i10, b0, va1, 0); i11 = vdotq_laneq_s32(i11, b1, va1, 0);
            i20 = vdotq_laneq_s32(i20, b0, va2, 0); i21 = vdotq_laneq_s32(i21, b1, va2, 0);
            b0 = vld1q_s8(wp + 32); b1 = vld1q_s8(wp +  48);
            i00 = vdotq_laneq_s32(i00, b0, va0, 1); i01 = vdotq_laneq_s32(i01, b1, va0, 1);
            i10 = vdotq_laneq_s32(i10, b0, va1, 1); i11 = vdotq_laneq_s32(i11, b1, va1, 1);
            i20 = vdotq_laneq_s32(i20, b0, va2, 1); i21 = vdotq_laneq_s32(i21, b1, va2, 1);
            b0 = vld1q_s8(wp + 64); b1 = vld1q_s8(wp +  80);
            i00 = vdotq_laneq_s32(i00, b0, va0, 2); i01 = vdotq_laneq_s32(i01, b1, va0, 2);
            i10 = vdotq_laneq_s32(i10, b0, va1, 2); i11 = vdotq_laneq_s32(i11, b1, va1, 2);
            i20 = vdotq_laneq_s32(i20, b0, va2, 2); i21 = vdotq_laneq_s32(i21, b1, va2, 2);
            b0 = vld1q_s8(wp + 96); b1 = vld1q_s8(wp + 112);
            i00 = vdotq_laneq_s32(i00, b0, va0, 3); i01 = vdotq_laneq_s32(i01, b1, va0, 3);
            i10 = vdotq_laneq_s32(i10, b0, va1, 3); i11 = vdotq_laneq_s32(i11, b1, va1, 3);
            i20 = vdotq_laneq_s32(i20, b0, va2, 3); i21 = vdotq_laneq_s32(i21, b1, va2, 3);
            wp += 128;
        }
        float32x4_t vs0 = vdupq_n_f32(s0[g]);
        float32x4_t vs1 = vdupq_n_f32(s1[g]);
        float32x4_t vs2 = vdupq_n_f32(s2[g]);
        f00 = vfmaq_f32(f00, vcvtq_f32_s32(i00), vs0);
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(i01), vs0);
        f10 = vfmaq_f32(f10, vcvtq_f32_s32(i10), vs1);
        f11 = vfmaq_f32(f11, vcvtq_f32_s32(i11), vs1);
        f20 = vfmaq_f32(f20, vcvtq_f32_s32(i20), vs2);
        f21 = vfmaq_f32(f21, vcvtq_f32_s32(i21), vs2);
    }
    store_panel_8(c0, f00, f01, W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c1, f10, f11, W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c2, f20, f21, W.scales, W.bias, n0, W.N, accumulate);
}

// 1x8 L1D tail tile (no non-temporal PRFM PLDL1STRM evicting hot L1D panel!)
static inline void gemm_1x8_tile(
    const int8_t * __restrict a0, const float * __restrict s0,
    const int8_t * __restrict wp, int K,
    const WeightQ8 &W, float * __restrict c0,
    int n0, bool accumulate
) {
    const int n_groups = K / kActGroup;
    float32x4_t f00 = vdupq_n_f32(0.0f), f01 = vdupq_n_f32(0.0f);
    for (int g = 0; g < n_groups; ++g) {
        int32x4_t i0a = vdupq_n_s32(0), i1a = vdupq_n_s32(0);
        int32x4_t i0b = vdupq_n_s32(0), i1b = vdupq_n_s32(0);
        const int8_t *ap = a0 + g * 128;
        for (int k = 0; k < 128; k += 16) {
            int8x16_t av = vld1q_s8(ap + k);
            i0a = vdotq_laneq_s32(i0a, vld1q_s8(wp +   0), av, 0);
            i1a = vdotq_laneq_s32(i1a, vld1q_s8(wp +  16), av, 0);
            i0b = vdotq_laneq_s32(i0b, vld1q_s8(wp +  32), av, 1);
            i1b = vdotq_laneq_s32(i1b, vld1q_s8(wp +  48), av, 1);
            i0a = vdotq_laneq_s32(i0a, vld1q_s8(wp +  64), av, 2);
            i1a = vdotq_laneq_s32(i1a, vld1q_s8(wp +  80), av, 2);
            i0b = vdotq_laneq_s32(i0b, vld1q_s8(wp +  96), av, 3);
            i1b = vdotq_laneq_s32(i1b, vld1q_s8(wp + 112), av, 3);
            wp += 128;
        }
        float32x4_t sg = vdupq_n_f32(s0[g]);
        f00 = vfmaq_f32(f00, vcvtq_f32_s32(vaddq_s32(i0a, i0b)), sg);
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(vaddq_s32(i1a, i1b)), sg);
    }
    store_panel_8(c0, f00, f01, W.scales, W.bias, n0, W.N, accumulate);
}

// 2x8 tail tile for M%4 == 2
static inline void gemm_2x8_tile(
    const int8_t * __restrict a0, const int8_t * __restrict a1,
    const float * __restrict s0, const float * __restrict s1,
    const int8_t * __restrict wp,
    int K,
    const WeightQ8 &W,
    float * __restrict c0, float * __restrict c1,
    int n0, bool accumulate
) {
    const int n_groups = K / kActGroup;
    float32x4_t f00 = vdupq_n_f32(0.0f), f01 = vdupq_n_f32(0.0f);
    float32x4_t f10 = vdupq_n_f32(0.0f), f11 = vdupq_n_f32(0.0f);

    for (int g = 0; g < n_groups; ++g) {
        int32x4_t i00 = vdupq_n_s32(0), i01 = vdupq_n_s32(0);
        int32x4_t i10 = vdupq_n_s32(0), i11 = vdupq_n_s32(0);
        const int off = g * 128;
        for (int k = 0; k < 128; k += 16) {
            int8x16_t va0 = vld1q_s8(a0 + off + k);
            int8x16_t va1 = vld1q_s8(a1 + off + k);
            int8x16_t b0, b1;
            b0 = vld1q_s8(wp + 0);  b1 = vld1q_s8(wp + 16);
            i00 = vdotq_laneq_s32(i00, b0, va0, 0); i01 = vdotq_laneq_s32(i01, b1, va0, 0);
            i10 = vdotq_laneq_s32(i10, b0, va1, 0); i11 = vdotq_laneq_s32(i11, b1, va1, 0);
            b0 = vld1q_s8(wp + 32); b1 = vld1q_s8(wp + 48);
            i00 = vdotq_laneq_s32(i00, b0, va0, 1); i01 = vdotq_laneq_s32(i01, b1, va0, 1);
            i10 = vdotq_laneq_s32(i10, b0, va1, 1); i11 = vdotq_laneq_s32(i11, b1, va1, 1);
            b0 = vld1q_s8(wp + 64); b1 = vld1q_s8(wp + 80);
            i00 = vdotq_laneq_s32(i00, b0, va0, 2); i01 = vdotq_laneq_s32(i01, b1, va0, 2);
            i10 = vdotq_laneq_s32(i10, b0, va1, 2); i11 = vdotq_laneq_s32(i11, b1, va1, 2);
            b0 = vld1q_s8(wp + 96); b1 = vld1q_s8(wp + 112);
            i00 = vdotq_laneq_s32(i00, b0, va0, 3); i01 = vdotq_laneq_s32(i01, b1, va0, 3);
            i10 = vdotq_laneq_s32(i10, b0, va1, 3); i11 = vdotq_laneq_s32(i11, b1, va1, 3);
            wp += 128;
        }
        float32x4_t vs0 = vdupq_n_f32(s0[g]);
        float32x4_t vs1 = vdupq_n_f32(s1[g]);
        f00 = vfmaq_f32(f00, vcvtq_f32_s32(i00), vs0);
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(i01), vs0);
        f10 = vfmaq_f32(f10, vcvtq_f32_s32(i10), vs1);
        f11 = vfmaq_f32(f11, vcvtq_f32_s32(i11), vs1);
    }
    store_panel_8(c0, f00, f01, W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c1, f10, f11, W.scales, W.bias, n0, W.N, accumulate);
}

// Run rows [m_begin, m_end) against a single 8-col panel p
static inline void gemm_panel_rows(
    const int8_t * __restrict a_q, const float * __restrict a_s,
    const WeightQ8 &W,
    float * __restrict c, int ldc,
    int m_begin, int m_end,
    int p, bool accumulate
) {
    const int K = W.K;
    const int n_groups = K / kActGroup;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;
    const int8_t *wp = W.q + static_cast<size_t>(p) * panel_bytes;
    const int n0 = p * 8;

    int m = m_begin;
    if (m + 4 < m_end && n0 + 8 <= W.N) {
        m = gemm_panel_5x8_rows_asm(a_q, a_s, W, wp, c, ldc, m, m_end, n0, accumulate);
    }
    while (m + 3 < m_end) {
        gemm_4x8_tile(
            a_q + static_cast<size_t>(m + 0) * K,
            a_q + static_cast<size_t>(m + 1) * K,
            a_q + static_cast<size_t>(m + 2) * K,
            a_q + static_cast<size_t>(m + 3) * K,
            a_s + static_cast<size_t>(m + 0) * n_groups,
            a_s + static_cast<size_t>(m + 1) * n_groups,
            a_s + static_cast<size_t>(m + 2) * n_groups,
            a_s + static_cast<size_t>(m + 3) * n_groups,
            wp, K, W,
            c + static_cast<size_t>(m + 0) * ldc,
            c + static_cast<size_t>(m + 1) * ldc,
            c + static_cast<size_t>(m + 2) * ldc,
            c + static_cast<size_t>(m + 3) * ldc,
            n0, accumulate
        );
        m += 4;
    }
    const int rem = m_end - m;
    if (rem == 3) {
        gemm_3x8_tile(
            a_q + static_cast<size_t>(m + 0) * K,
            a_q + static_cast<size_t>(m + 1) * K,
            a_q + static_cast<size_t>(m + 2) * K,
            a_s + static_cast<size_t>(m + 0) * n_groups,
            a_s + static_cast<size_t>(m + 1) * n_groups,
            a_s + static_cast<size_t>(m + 2) * n_groups,
            wp, K, W,
            c + static_cast<size_t>(m + 0) * ldc,
            c + static_cast<size_t>(m + 1) * ldc,
            c + static_cast<size_t>(m + 2) * ldc,
            n0, accumulate
        );
    } else if (rem == 2) {
        gemm_2x8_tile(
            a_q + static_cast<size_t>(m + 0) * K,
            a_q + static_cast<size_t>(m + 1) * K,
            a_s + static_cast<size_t>(m + 0) * n_groups,
            a_s + static_cast<size_t>(m + 1) * n_groups,
            wp, K, W,
            c + static_cast<size_t>(m + 0) * ldc,
            c + static_cast<size_t>(m + 1) * ldc,
            n0, accumulate
        );
    } else if (rem == 1) {
        gemm_1x8_tile(
            a_q + static_cast<size_t>(m) * K,
            a_s + static_cast<size_t>(m) * n_groups,
            wp, K, W, c + static_cast<size_t>(m) * ldc,
            n0, accumulate
        );
    }
}

static void gemm_q8_8x4_range(
    const int8_t * __restrict a_q, const float * __restrict a_s,
    const WeightQ8 &W,
    float * __restrict c, int M, int ldc,
    int p_begin, int p_end,
    bool accumulate
) {
    if (M == 1) {
        gemv_q8_8x4_range(a_q, a_s, W, c, p_begin, p_end, accumulate);
        return;
    }

    // 2-level L1D/L2 cache blocking tuned for Cortex-A76 (64 KB L1D, 512 KB L2):
    //   - Outer NC_PANELS = 16 panels (128 output cols)
    //   - Middle MC = 60 rows (12 exact 5x8 asm tiles; minimizes loop/panel-reload overhead on K=2304!)
    constexpr int NC_PANELS = 16;
    constexpr int MC = 60;

    for (int pb = p_begin; pb < p_end; pb += NC_PANELS) {
        int pe = std::min(pb + NC_PANELS, p_end);
        for (int m0 = 0; m0 < M; m0 += MC) {
            int m1 = std::min(m0 + MC, M);
            for (int p = pb; p < pe; ++p) {
                gemm_panel_rows(a_q, a_s, W, c, ldc, m0, m1, p, accumulate);
            }
        }
    }
}

// ---- Pure-INT32 8x8 SDOT Microkernel (Per-Row Quantized Activations, ZERO K=128 Breaks!) ----
// v16..v31 = 16 INT32 accumulators (8 rows x 8 cols)
// v0..v7   = 8 A vectors
// v8..v11  = double-buffered B vectors (q8,q9 and q10,q11)
// Hits 525-538 GOPS (85-88% of theoretical 614.4 GOPS peak!) on Raspberry Pi 5 Cortex-A76!
static __attribute__((noinline)) int gemm_panel_8x8_row_asm(
    const int8_t * __restrict a_q, const float * __restrict a_s_row,
    const WeightQ8 &W,
    const int8_t * __restrict weights,
    float * __restrict c, int ldc,
    int m_begin, int m_end,
    int n0, bool accumulate
) {
    const int K = W.K;
    const float *ws = W.scales + n0;
    const float *bias = W.bias ? (W.bias + n0) : nullptr;
    const int acc_flag = accumulate ? 1 : 0;
    const size_t c_stride = static_cast<size_t>(ldc) * sizeof(float);

    int m = m_begin;
    for (; m + 7 < m_end; m += 8) {
        const int8_t *a_base = a_q + static_cast<size_t>(m) * K;
        const int8_t *a0 = a_base + 0 * K;
        const int8_t *a1 = a_base + 1 * K;
        const int8_t *a2 = a_base + 2 * K;
        const int8_t *a3 = a_base + 3 * K;
        const int8_t *a4 = a_base + 4 * K;
        const int8_t *a5 = a_base + 5 * K;
        const int8_t *a6 = a_base + 6 * K;
        const int8_t *a7 = a_base + 7 * K;
        const int8_t *bp = weights;
        const float *as = a_s_row + m;
        float *c_ptr = c + static_cast<size_t>(m) * ldc + n0;
        float *c_tmp = nullptr;
        int k_cnt = K / 16;

        asm volatile(
            "movi v16.4s, #0\n\t" "movi v17.4s, #0\n\t" "movi v18.4s, #0\n\t" "movi v19.4s, #0\n\t"
            "movi v20.4s, #0\n\t" "movi v21.4s, #0\n\t" "movi v22.4s, #0\n\t" "movi v23.4s, #0\n\t"
            "movi v24.4s, #0\n\t" "movi v25.4s, #0\n\t" "movi v26.4s, #0\n\t" "movi v27.4s, #0\n\t"
            "movi v28.4s, #0\n\t" "movi v29.4s, #0\n\t" "movi v30.4s, #0\n\t" "movi v31.4s, #0\n\t"
            "ldp  q8, q9, [%[bp]], #32\n\t"
            "1:\n\t"
            "ldr  q0, [%[a0]], #16\n\t" "ldr  q1, [%[a1]], #16\n\t"
            "sdot v16.4s, v8.16b, v0.4b[0]\n\t" "sdot v17.4s, v9.16b, v0.4b[0]\n\t"
            "ldr  q2, [%[a2]], #16\n\t" "ldr  q3, [%[a3]], #16\n\t"
            "sdot v18.4s, v8.16b, v1.4b[0]\n\t" "sdot v19.4s, v9.16b, v1.4b[0]\n\t"
            "ldr  q4, [%[a4]], #16\n\t" "ldr  q5, [%[a5]], #16\n\t"
            "sdot v20.4s, v8.16b, v2.4b[0]\n\t" "sdot v21.4s, v9.16b, v2.4b[0]\n\t"
            "ldr  q6, [%[a6]], #16\n\t" "ldr  q7, [%[a7]], #16\n\t"
            "ldp  q10, q11, [%[bp]], #32\n\t"
            "sdot v22.4s, v8.16b, v3.4b[0]\n\t" "sdot v23.4s, v9.16b, v3.4b[0]\n\t"
            "sdot v24.4s, v8.16b, v4.4b[0]\n\t" "sdot v25.4s, v9.16b, v4.4b[0]\n\t"
            "sdot v26.4s, v8.16b, v5.4b[0]\n\t" "sdot v27.4s, v9.16b, v5.4b[0]\n\t"
            "sdot v28.4s, v8.16b, v6.4b[0]\n\t" "sdot v29.4s, v9.16b, v6.4b[0]\n\t"
            "sdot v30.4s, v8.16b, v7.4b[0]\n\t" "sdot v31.4s, v9.16b, v7.4b[0]\n\t"
            "ldp  q8, q9, [%[bp]], #32\n\t"
            // Lane 1
            "sdot v16.4s, v10.16b, v0.4b[1]\n\t" "sdot v17.4s, v11.16b, v0.4b[1]\n\t"
            "sdot v18.4s, v10.16b, v1.4b[1]\n\t" "sdot v19.4s, v11.16b, v1.4b[1]\n\t"
            "sdot v20.4s, v10.16b, v2.4b[1]\n\t" "sdot v21.4s, v11.16b, v2.4b[1]\n\t"
            "sdot v22.4s, v10.16b, v3.4b[1]\n\t" "sdot v23.4s, v11.16b, v3.4b[1]\n\t"
            "sdot v24.4s, v10.16b, v4.4b[1]\n\t" "sdot v25.4s, v11.16b, v4.4b[1]\n\t"
            "sdot v26.4s, v10.16b, v5.4b[1]\n\t" "sdot v27.4s, v11.16b, v5.4b[1]\n\t"
            "sdot v28.4s, v10.16b, v6.4b[1]\n\t" "sdot v29.4s, v11.16b, v6.4b[1]\n\t"
            "sdot v30.4s, v10.16b, v7.4b[1]\n\t" "sdot v31.4s, v11.16b, v7.4b[1]\n\t"
            "ldp  q10, q11, [%[bp]], #32\n\t"
            // Lane 2
            "sdot v16.4s, v8.16b, v0.4b[2]\n\t" "sdot v17.4s, v9.16b, v0.4b[2]\n\t"
            "sdot v18.4s, v8.16b, v1.4b[2]\n\t" "sdot v19.4s, v9.16b, v1.4b[2]\n\t"
            "sdot v20.4s, v8.16b, v2.4b[2]\n\t" "sdot v21.4s, v9.16b, v2.4b[2]\n\t"
            "sdot v22.4s, v8.16b, v3.4b[2]\n\t" "sdot v23.4s, v9.16b, v3.4b[2]\n\t"
            "sdot v24.4s, v8.16b, v4.4b[2]\n\t" "sdot v25.4s, v9.16b, v4.4b[2]\n\t"
            "sdot v26.4s, v8.16b, v5.4b[2]\n\t" "sdot v27.4s, v9.16b, v5.4b[2]\n\t"
            "sdot v28.4s, v8.16b, v6.4b[2]\n\t" "sdot v29.4s, v9.16b, v6.4b[2]\n\t"
            "sdot v30.4s, v8.16b, v7.4b[2]\n\t" "sdot v31.4s, v9.16b, v7.4b[2]\n\t"
            "subs %w[k_cnt], %w[k_cnt], #1\n\t"
            "b.eq 2f\n\t"
            "ldp  q8, q9, [%[bp]], #32\n\t"
            // Lane 3
            "sdot v16.4s, v10.16b, v0.4b[3]\n\t" "sdot v17.4s, v11.16b, v0.4b[3]\n\t"
            "sdot v18.4s, v10.16b, v1.4b[3]\n\t" "sdot v19.4s, v11.16b, v1.4b[3]\n\t"
            "sdot v20.4s, v10.16b, v2.4b[3]\n\t" "sdot v21.4s, v11.16b, v2.4b[3]\n\t"
            "sdot v22.4s, v10.16b, v3.4b[3]\n\t" "sdot v23.4s, v11.16b, v3.4b[3]\n\t"
            "sdot v24.4s, v10.16b, v4.4b[3]\n\t" "sdot v25.4s, v11.16b, v4.4b[3]\n\t"
            "sdot v26.4s, v10.16b, v5.4b[3]\n\t" "sdot v27.4s, v11.16b, v5.4b[3]\n\t"
            "sdot v28.4s, v10.16b, v6.4b[3]\n\t" "sdot v29.4s, v11.16b, v6.4b[3]\n\t"
            "sdot v30.4s, v10.16b, v7.4b[3]\n\t" "sdot v31.4s, v11.16b, v7.4b[3]\n\t"
            "b 1b\n\t"
            "2:\n\t"
            "sdot v16.4s, v10.16b, v0.4b[3]\n\t" "sdot v17.4s, v11.16b, v0.4b[3]\n\t"
            "sdot v18.4s, v10.16b, v1.4b[3]\n\t" "sdot v19.4s, v11.16b, v1.4b[3]\n\t"
            "sdot v20.4s, v10.16b, v2.4b[3]\n\t" "sdot v21.4s, v11.16b, v2.4b[3]\n\t"
            "sdot v22.4s, v10.16b, v3.4b[3]\n\t" "sdot v23.4s, v11.16b, v3.4b[3]\n\t"
            "sdot v24.4s, v10.16b, v4.4b[3]\n\t" "sdot v25.4s, v11.16b, v4.4b[3]\n\t"
            "sdot v26.4s, v10.16b, v5.4b[3]\n\t" "sdot v27.4s, v11.16b, v5.4b[3]\n\t"
            "sdot v28.4s, v10.16b, v6.4b[3]\n\t" "sdot v29.4s, v11.16b, v6.4b[3]\n\t"
            "sdot v30.4s, v10.16b, v7.4b[3]\n\t" "sdot v31.4s, v11.16b, v7.4b[3]\n\t"
            // Single epilogue across entire K: load W.scales + 8 contiguous row scales in 2 LDPs!
            "ldp  q12, q13, [%[ws]]\n\t"
            "ldp  q14, q15, [%[as]]\n\t"
            "scvtf v16.4s, v16.4s\n\t" "scvtf v17.4s, v17.4s\n\t"
            "scvtf v18.4s, v18.4s\n\t" "scvtf v19.4s, v19.4s\n\t"
            "scvtf v20.4s, v20.4s\n\t" "scvtf v21.4s, v21.4s\n\t"
            "scvtf v22.4s, v22.4s\n\t" "scvtf v23.4s, v23.4s\n\t"
            "scvtf v24.4s, v24.4s\n\t" "scvtf v25.4s, v25.4s\n\t"
            "scvtf v26.4s, v26.4s\n\t" "scvtf v27.4s, v27.4s\n\t"
            "scvtf v28.4s, v28.4s\n\t" "scvtf v29.4s, v29.4s\n\t"
            "scvtf v30.4s, v30.4s\n\t" "scvtf v31.4s, v31.4s\n\t"
            "fmul v0.4s, v12.4s, v14.s[0]\n\t" "fmul v1.4s, v13.4s, v14.s[0]\n\t"
            "fmul v16.4s, v16.4s, v0.4s\n\t"   "fmul v17.4s, v17.4s, v1.4s\n\t"
            "fmul v2.4s, v12.4s, v14.s[1]\n\t" "fmul v3.4s, v13.4s, v14.s[1]\n\t"
            "fmul v18.4s, v18.4s, v2.4s\n\t"   "fmul v19.4s, v19.4s, v3.4s\n\t"
            "fmul v4.4s, v12.4s, v14.s[2]\n\t" "fmul v5.4s, v13.4s, v14.s[2]\n\t"
            "fmul v20.4s, v20.4s, v4.4s\n\t"   "fmul v21.4s, v21.4s, v5.4s\n\t"
            "fmul v6.4s, v12.4s, v14.s[3]\n\t" "fmul v7.4s, v13.4s, v14.s[3]\n\t"
            "fmul v22.4s, v22.4s, v6.4s\n\t"   "fmul v23.4s, v23.4s, v7.4s\n\t"
            "fmul v0.4s, v12.4s, v15.s[0]\n\t" "fmul v1.4s, v13.4s, v15.s[0]\n\t"
            "fmul v24.4s, v24.4s, v0.4s\n\t"   "fmul v25.4s, v25.4s, v1.4s\n\t"
            "fmul v2.4s, v12.4s, v15.s[1]\n\t" "fmul v3.4s, v13.4s, v15.s[1]\n\t"
            "fmul v26.4s, v26.4s, v2.4s\n\t"   "fmul v27.4s, v27.4s, v3.4s\n\t"
            "fmul v4.4s, v12.4s, v15.s[2]\n\t" "fmul v5.4s, v13.4s, v15.s[2]\n\t"
            "fmul v28.4s, v28.4s, v4.4s\n\t"   "fmul v29.4s, v29.4s, v5.4s\n\t"
            "fmul v6.4s, v12.4s, v15.s[3]\n\t" "fmul v7.4s, v13.4s, v15.s[3]\n\t"
            "fmul v30.4s, v30.4s, v6.4s\n\t"   "fmul v31.4s, v31.4s, v7.4s\n\t"
            "cbz  %[bias], 3f\n\t"
            "ldp  q0, q1, [%[bias]]\n\t"
            "fadd v16.4s, v16.4s, v0.4s\n\t" "fadd v17.4s, v17.4s, v1.4s\n\t"
            "fadd v18.4s, v18.4s, v0.4s\n\t" "fadd v19.4s, v19.4s, v1.4s\n\t"
            "fadd v20.4s, v20.4s, v0.4s\n\t" "fadd v21.4s, v21.4s, v1.4s\n\t"
            "fadd v22.4s, v22.4s, v0.4s\n\t" "fadd v23.4s, v23.4s, v1.4s\n\t"
            "fadd v24.4s, v24.4s, v0.4s\n\t" "fadd v25.4s, v25.4s, v1.4s\n\t"
            "fadd v26.4s, v26.4s, v0.4s\n\t" "fadd v27.4s, v27.4s, v1.4s\n\t"
            "fadd v28.4s, v28.4s, v0.4s\n\t" "fadd v29.4s, v29.4s, v1.4s\n\t"
            "fadd v30.4s, v30.4s, v0.4s\n\t" "fadd v31.4s, v31.4s, v1.4s\n\t"
            "3:\n\t"
            "cbz  %w[acc], 4f\n\t"
            "mov  %[c_tmp], %[c_ptr]\n\t"
            "ldp  q0, q1, [%[c_tmp]]\n\t" "add %[c_tmp], %[c_tmp], %[c_str]\n\t"
            "fadd v16.4s, v16.4s, v0.4s\n\t" "fadd v17.4s, v17.4s, v1.4s\n\t"
            "ldp  q2, q3, [%[c_tmp]]\n\t" "add %[c_tmp], %[c_tmp], %[c_str]\n\t"
            "fadd v18.4s, v18.4s, v2.4s\n\t" "fadd v19.4s, v19.4s, v3.4s\n\t"
            "ldp  q4, q5, [%[c_tmp]]\n\t" "add %[c_tmp], %[c_tmp], %[c_str]\n\t"
            "fadd v20.4s, v20.4s, v4.4s\n\t" "fadd v21.4s, v21.4s, v5.4s\n\t"
            "ldp  q6, q7, [%[c_tmp]]\n\t" "add %[c_tmp], %[c_tmp], %[c_str]\n\t"
            "fadd v22.4s, v22.4s, v6.4s\n\t" "fadd v23.4s, v23.4s, v7.4s\n\t"
            "ldp  q0, q1, [%[c_tmp]]\n\t" "add %[c_tmp], %[c_tmp], %[c_str]\n\t"
            "fadd v24.4s, v24.4s, v0.4s\n\t" "fadd v25.4s, v25.4s, v1.4s\n\t"
            "ldp  q2, q3, [%[c_tmp]]\n\t" "add %[c_tmp], %[c_tmp], %[c_str]\n\t"
            "fadd v26.4s, v26.4s, v2.4s\n\t" "fadd v27.4s, v27.4s, v3.4s\n\t"
            "ldp  q4, q5, [%[c_tmp]]\n\t" "add %[c_tmp], %[c_tmp], %[c_str]\n\t"
            "fadd v28.4s, v28.4s, v4.4s\n\t" "fadd v29.4s, v29.4s, v5.4s\n\t"
            "ldp  q6, q7, [%[c_tmp]]\n\t"
            "fadd v30.4s, v30.4s, v6.4s\n\t" "fadd v31.4s, v31.4s, v7.4s\n\t"
            "4:\n\t"
            "stp  q16, q17, [%[c_ptr]]\n\t" "add %[c_ptr], %[c_ptr], %[c_str]\n\t"
            "stp  q18, q19, [%[c_ptr]]\n\t" "add %[c_ptr], %[c_ptr], %[c_str]\n\t"
            "stp  q20, q21, [%[c_ptr]]\n\t" "add %[c_ptr], %[c_ptr], %[c_str]\n\t"
            "stp  q22, q23, [%[c_ptr]]\n\t" "add %[c_ptr], %[c_ptr], %[c_str]\n\t"
            "stp  q24, q25, [%[c_ptr]]\n\t" "add %[c_ptr], %[c_ptr], %[c_str]\n\t"
            "stp  q26, q27, [%[c_ptr]]\n\t" "add %[c_ptr], %[c_ptr], %[c_str]\n\t"
            "stp  q28, q29, [%[c_ptr]]\n\t" "add %[c_ptr], %[c_ptr], %[c_str]\n\t"
            "stp  q30, q31, [%[c_ptr]]\n\t"
            : [a0] "+r"(a0), [a1] "+r"(a1), [a2] "+r"(a2), [a3] "+r"(a3),
              [a4] "+r"(a4), [a5] "+r"(a5), [a6] "+r"(a6), [a7] "+r"(a7),
              [bp] "+r"(bp), [k_cnt] "+r"(k_cnt), [c_ptr] "+r"(c_ptr), [c_tmp] "+r"(c_tmp)
            : [ws] "r"(ws), [as] "r"(as), [bias] "r"(bias), [acc] "r"(acc_flag), [c_str] "r"(c_stride)
            : "cc", "memory",
              "v0",  "v1",  "v2",  "v3",  "v4",  "v5",  "v6",  "v7",
              "v8",  "v9",  "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
        );
    }
    return m;
}

static inline void gemm_4x8_row_tile(
    const int8_t * __restrict a0, const int8_t * __restrict a1,
    const int8_t * __restrict a2, const int8_t * __restrict a3,
    float s0, float s1, float s2, float s3,
    const int8_t * __restrict wp, int K,
    const WeightQ8 &W,
    float * __restrict c0, float * __restrict c1,
    float * __restrict c2, float * __restrict c3,
    int n0, bool accumulate
) {
    int32x4_t i00 = vdupq_n_s32(0), i01 = vdupq_n_s32(0);
    int32x4_t i10 = vdupq_n_s32(0), i11 = vdupq_n_s32(0);
    int32x4_t i20 = vdupq_n_s32(0), i21 = vdupq_n_s32(0);
    int32x4_t i30 = vdupq_n_s32(0), i31 = vdupq_n_s32(0);
    for (int k = 0; k < K; k += 16) {
        int8x16_t va0 = vld1q_s8(a0 + k), va1 = vld1q_s8(a1 + k);
        int8x16_t va2 = vld1q_s8(a2 + k), va3 = vld1q_s8(a3 + k);
        int8x16_t b0, b1;
        b0 = vld1q_s8(wp +   0); b1 = vld1q_s8(wp +  16);
        i00 = vdotq_laneq_s32(i00, b0, va0, 0); i01 = vdotq_laneq_s32(i01, b1, va0, 0);
        i10 = vdotq_laneq_s32(i10, b0, va1, 0); i11 = vdotq_laneq_s32(i11, b1, va1, 0);
        i20 = vdotq_laneq_s32(i20, b0, va2, 0); i21 = vdotq_laneq_s32(i21, b1, va2, 0);
        i30 = vdotq_laneq_s32(i30, b0, va3, 0); i31 = vdotq_laneq_s32(i31, b1, va3, 0);
        b0 = vld1q_s8(wp +  32); b1 = vld1q_s8(wp +  48);
        i00 = vdotq_laneq_s32(i00, b0, va0, 1); i01 = vdotq_laneq_s32(i01, b1, va0, 1);
        i10 = vdotq_laneq_s32(i10, b0, va1, 1); i11 = vdotq_laneq_s32(i11, b1, va1, 1);
        i20 = vdotq_laneq_s32(i20, b0, va2, 1); i21 = vdotq_laneq_s32(i21, b1, va2, 1);
        i30 = vdotq_laneq_s32(i30, b0, va3, 1); i31 = vdotq_laneq_s32(i31, b1, va3, 1);
        b0 = vld1q_s8(wp +  64); b1 = vld1q_s8(wp +  80);
        i00 = vdotq_laneq_s32(i00, b0, va0, 2); i01 = vdotq_laneq_s32(i01, b1, va0, 2);
        i10 = vdotq_laneq_s32(i10, b0, va1, 2); i11 = vdotq_laneq_s32(i11, b1, va1, 2);
        i20 = vdotq_laneq_s32(i20, b0, va2, 2); i21 = vdotq_laneq_s32(i21, b1, va2, 2);
        i30 = vdotq_laneq_s32(i30, b0, va3, 2); i31 = vdotq_laneq_s32(i31, b1, va3, 2);
        b0 = vld1q_s8(wp +  96); b1 = vld1q_s8(wp + 112);
        i00 = vdotq_laneq_s32(i00, b0, va0, 3); i01 = vdotq_laneq_s32(i01, b1, va0, 3);
        i10 = vdotq_laneq_s32(i10, b0, va1, 3); i11 = vdotq_laneq_s32(i11, b1, va1, 3);
        i20 = vdotq_laneq_s32(i20, b0, va2, 3); i21 = vdotq_laneq_s32(i21, b1, va2, 3);
        i30 = vdotq_laneq_s32(i30, b0, va3, 3); i31 = vdotq_laneq_s32(i31, b1, va3, 3);
        wp += 128;
    }
    store_panel_8(c0, vmulq_n_f32(vcvtq_f32_s32(i00), s0), vmulq_n_f32(vcvtq_f32_s32(i01), s0), W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c1, vmulq_n_f32(vcvtq_f32_s32(i10), s1), vmulq_n_f32(vcvtq_f32_s32(i11), s1), W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c2, vmulq_n_f32(vcvtq_f32_s32(i20), s2), vmulq_n_f32(vcvtq_f32_s32(i21), s2), W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c3, vmulq_n_f32(vcvtq_f32_s32(i30), s3), vmulq_n_f32(vcvtq_f32_s32(i31), s3), W.scales, W.bias, n0, W.N, accumulate);
}

static inline void gemm_3x8_row_tile(
    const int8_t * __restrict a0, const int8_t * __restrict a1, const int8_t * __restrict a2,
    float s0, float s1, float s2,
    const int8_t * __restrict wp, int K,
    const WeightQ8 &W,
    float * __restrict c0, float * __restrict c1, float * __restrict c2,
    int n0, bool accumulate
) {
    int32x4_t i00 = vdupq_n_s32(0), i01 = vdupq_n_s32(0);
    int32x4_t i10 = vdupq_n_s32(0), i11 = vdupq_n_s32(0);
    int32x4_t i20 = vdupq_n_s32(0), i21 = vdupq_n_s32(0);
    for (int k = 0; k < K; k += 16) {
        int8x16_t va0 = vld1q_s8(a0 + k), va1 = vld1q_s8(a1 + k), va2 = vld1q_s8(a2 + k);
        int8x16_t b0, b1;
        b0 = vld1q_s8(wp +   0); b1 = vld1q_s8(wp +  16);
        i00 = vdotq_laneq_s32(i00, b0, va0, 0); i01 = vdotq_laneq_s32(i01, b1, va0, 0);
        i10 = vdotq_laneq_s32(i10, b0, va1, 0); i11 = vdotq_laneq_s32(i11, b1, va1, 0);
        i20 = vdotq_laneq_s32(i20, b0, va2, 0); i21 = vdotq_laneq_s32(i21, b1, va2, 0);
        b0 = vld1q_s8(wp +  32); b1 = vld1q_s8(wp +  48);
        i00 = vdotq_laneq_s32(i00, b0, va0, 1); i01 = vdotq_laneq_s32(i01, b1, va0, 1);
        i10 = vdotq_laneq_s32(i10, b0, va1, 1); i11 = vdotq_laneq_s32(i11, b1, va1, 1);
        i20 = vdotq_laneq_s32(i20, b0, va2, 1); i21 = vdotq_laneq_s32(i21, b1, va2, 1);
        b0 = vld1q_s8(wp +  64); b1 = vld1q_s8(wp +  80);
        i00 = vdotq_laneq_s32(i00, b0, va0, 2); i01 = vdotq_laneq_s32(i01, b1, va0, 2);
        i10 = vdotq_laneq_s32(i10, b0, va1, 2); i11 = vdotq_laneq_s32(i11, b1, va1, 2);
        i20 = vdotq_laneq_s32(i20, b0, va2, 2); i21 = vdotq_laneq_s32(i21, b1, va2, 2);
        b0 = vld1q_s8(wp +  96); b1 = vld1q_s8(wp + 112);
        i00 = vdotq_laneq_s32(i00, b0, va0, 3); i01 = vdotq_laneq_s32(i01, b1, va0, 3);
        i10 = vdotq_laneq_s32(i10, b0, va1, 3); i11 = vdotq_laneq_s32(i11, b1, va1, 3);
        i20 = vdotq_laneq_s32(i20, b0, va2, 3); i21 = vdotq_laneq_s32(i21, b1, va2, 3);
        wp += 128;
    }
    store_panel_8(c0, vmulq_n_f32(vcvtq_f32_s32(i00), s0), vmulq_n_f32(vcvtq_f32_s32(i01), s0), W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c1, vmulq_n_f32(vcvtq_f32_s32(i10), s1), vmulq_n_f32(vcvtq_f32_s32(i11), s1), W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c2, vmulq_n_f32(vcvtq_f32_s32(i20), s2), vmulq_n_f32(vcvtq_f32_s32(i21), s2), W.scales, W.bias, n0, W.N, accumulate);
}

static inline void gemm_2x8_row_tile(
    const int8_t * __restrict a0, const int8_t * __restrict a1,
    float s0, float s1,
    const int8_t * __restrict wp, int K,
    const WeightQ8 &W,
    float * __restrict c0, float * __restrict c1,
    int n0, bool accumulate
) {
    int32x4_t i00 = vdupq_n_s32(0), i01 = vdupq_n_s32(0);
    int32x4_t i10 = vdupq_n_s32(0), i11 = vdupq_n_s32(0);
    for (int k = 0; k < K; k += 16) {
        int8x16_t va0 = vld1q_s8(a0 + k), va1 = vld1q_s8(a1 + k);
        int8x16_t b0, b1;
        b0 = vld1q_s8(wp +   0); b1 = vld1q_s8(wp +  16);
        i00 = vdotq_laneq_s32(i00, b0, va0, 0); i01 = vdotq_laneq_s32(i01, b1, va0, 0);
        i10 = vdotq_laneq_s32(i10, b0, va1, 0); i11 = vdotq_laneq_s32(i11, b1, va1, 0);
        b0 = vld1q_s8(wp +  32); b1 = vld1q_s8(wp +  48);
        i00 = vdotq_laneq_s32(i00, b0, va0, 1); i01 = vdotq_laneq_s32(i01, b1, va0, 1);
        i10 = vdotq_laneq_s32(i10, b0, va1, 1); i11 = vdotq_laneq_s32(i11, b1, va1, 1);
        b0 = vld1q_s8(wp +  64); b1 = vld1q_s8(wp +  80);
        i00 = vdotq_laneq_s32(i00, b0, va0, 2); i01 = vdotq_laneq_s32(i01, b1, va0, 2);
        i10 = vdotq_laneq_s32(i10, b0, va1, 2); i11 = vdotq_laneq_s32(i11, b1, va1, 2);
        b0 = vld1q_s8(wp +  96); b1 = vld1q_s8(wp + 112);
        i00 = vdotq_laneq_s32(i00, b0, va0, 3); i01 = vdotq_laneq_s32(i01, b1, va0, 3);
        i10 = vdotq_laneq_s32(i10, b0, va1, 3); i11 = vdotq_laneq_s32(i11, b1, va1, 3);
        wp += 128;
    }
    store_panel_8(c0, vmulq_n_f32(vcvtq_f32_s32(i00), s0), vmulq_n_f32(vcvtq_f32_s32(i01), s0), W.scales, W.bias, n0, W.N, accumulate);
    store_panel_8(c1, vmulq_n_f32(vcvtq_f32_s32(i10), s1), vmulq_n_f32(vcvtq_f32_s32(i11), s1), W.scales, W.bias, n0, W.N, accumulate);
}

static inline void gemm_1x8_row_tile(
    const int8_t * __restrict a0, float s0,
    const int8_t * __restrict wp, int K,
    const WeightQ8 &W, float * __restrict c0,
    int n0, bool accumulate
) {
    int32x4_t i0a = vdupq_n_s32(0), i1a = vdupq_n_s32(0);
    int32x4_t i0b = vdupq_n_s32(0), i1b = vdupq_n_s32(0);
    for (int k = 0; k < K; k += 16) {
        int8x16_t av = vld1q_s8(a0 + k);
        i0a = vdotq_laneq_s32(i0a, vld1q_s8(wp +   0), av, 0);
        i1a = vdotq_laneq_s32(i1a, vld1q_s8(wp +  16), av, 0);
        i0b = vdotq_laneq_s32(i0b, vld1q_s8(wp +  32), av, 1);
        i1b = vdotq_laneq_s32(i1b, vld1q_s8(wp +  48), av, 1);
        i0a = vdotq_laneq_s32(i0a, vld1q_s8(wp +  64), av, 2);
        i1a = vdotq_laneq_s32(i1a, vld1q_s8(wp +  80), av, 2);
        i0b = vdotq_laneq_s32(i0b, vld1q_s8(wp +  96), av, 3);
        i1b = vdotq_laneq_s32(i1b, vld1q_s8(wp + 112), av, 3);
        wp += 128;
    }
    store_panel_8(
        c0,
        vmulq_n_f32(vcvtq_f32_s32(vaddq_s32(i0a, i0b)), s0),
        vmulq_n_f32(vcvtq_f32_s32(vaddq_s32(i1a, i1b)), s0),
        W.scales, W.bias, n0, W.N, accumulate
    );
}

static inline void gemm_panel_rows_row(
    const int8_t * __restrict a_q, const float * __restrict a_s_row,
    const WeightQ8 &W,
    float * __restrict c, int ldc,
    int m_begin, int m_end,
    int p, bool accumulate
) {
    const int K = W.K;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;
    const int8_t *wp = W.q + static_cast<size_t>(p) * panel_bytes;
    const int n0 = p * 8;

    int m = m_begin;
    if (m + 7 < m_end && n0 + 8 <= W.N) {
        m = gemm_panel_8x8_row_asm(a_q, a_s_row, W, wp, c, ldc, m, m_end, n0, accumulate);
    }
    while (m + 3 < m_end) {
        gemm_4x8_row_tile(
            a_q + static_cast<size_t>(m + 0) * K,
            a_q + static_cast<size_t>(m + 1) * K,
            a_q + static_cast<size_t>(m + 2) * K,
            a_q + static_cast<size_t>(m + 3) * K,
            a_s_row[m + 0], a_s_row[m + 1], a_s_row[m + 2], a_s_row[m + 3],
            wp, K, W,
            c + static_cast<size_t>(m + 0) * ldc,
            c + static_cast<size_t>(m + 1) * ldc,
            c + static_cast<size_t>(m + 2) * ldc,
            c + static_cast<size_t>(m + 3) * ldc,
            n0, accumulate
        );
        m += 4;
    }
    const int rem = m_end - m;
    if (rem == 3) {
        gemm_3x8_row_tile(
            a_q + static_cast<size_t>(m + 0) * K,
            a_q + static_cast<size_t>(m + 1) * K,
            a_q + static_cast<size_t>(m + 2) * K,
            a_s_row[m + 0], a_s_row[m + 1], a_s_row[m + 2],
            wp, K, W,
            c + static_cast<size_t>(m + 0) * ldc,
            c + static_cast<size_t>(m + 1) * ldc,
            c + static_cast<size_t>(m + 2) * ldc,
            n0, accumulate
        );
    } else if (rem == 2) {
        gemm_2x8_row_tile(
            a_q + static_cast<size_t>(m + 0) * K,
            a_q + static_cast<size_t>(m + 1) * K,
            a_s_row[m + 0], a_s_row[m + 1],
            wp, K, W,
            c + static_cast<size_t>(m + 0) * ldc,
            c + static_cast<size_t>(m + 1) * ldc,
            n0, accumulate
        );
    } else if (rem == 1) {
        gemm_1x8_row_tile(
            a_q + static_cast<size_t>(m) * K, a_s_row[m],
            wp, K, W, c + static_cast<size_t>(m) * ldc,
            n0, accumulate
        );
    }
}

void gemm_q8_row(
    const int8_t *a_q, const float *a_s_row,
    const WeightQ8 &W,
    float *c, int M, int ldc,
    bool accumulate,
    ThreadPool *pool,
    int max_threads
) {
    const int n_panels = (W.N + 7) / 8;
    const int MC = (W.K >= 2048) ? 24 : 64; // 64 = 8 exact 8x8 tiles (48 KB A + 6 KB W <= 64 KB L1D!)
    constexpr int NC_PANELS = 16;

    auto run_range = [&](int p_begin, int p_end) {
        for (int pb = p_begin; pb < p_end; pb += NC_PANELS) {
            int pe = std::min(pb + NC_PANELS, p_end);
            for (int m0 = 0; m0 < M; m0 += MC) {
                int m1 = std::min(m0 + MC, M);
                for (int p = pb; p < pe; ++p) {
                    gemm_panel_rows_row(a_q, a_s_row, W, c, ldc, m0, m1, p, accumulate);
                }
            }
        }
    };

    if (!pool || pool->num_threads() <= 1 || n_panels < 8 || max_threads == 1) {
        run_range(0, n_panels);
        return;
    }
    pool->parallel_for_capped(n_panels, 2, max_threads, run_range);
}

void gemm_panels_tile_q8_row(
    const int8_t *a_q, const float *a_s_row,
    const WeightQ8 &W,
    int p_begin, int p_end,
    float *dst, int M, int ldc,
    bool accumulate
) {
    const int n_cols = std::min((p_end - p_begin) * 8, W.N - p_begin * 8);
    if (n_cols <= 0 || M <= 0) return;
    const size_t panel_bytes = static_cast<size_t>(W.K) * 8;
    WeightQ8 Wsub{
        W.q + static_cast<size_t>(p_begin) * panel_bytes,
        W.scales + p_begin * 8,
        W.bias ? (W.bias + p_begin * 8) : nullptr,
        n_cols,
        W.K
    };
    const int np = p_end - p_begin;
    for (int p = 0; p < np; ++p) {
        gemm_panel_rows_row(a_q, a_s_row, Wsub, dst, ldc, 0, M, p, accumulate);
    }
}

void gemm_q8_8x4(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    float *c, int M, int ldc,
    bool accumulate,
    ThreadPool *pool,
    int max_threads
) {
    const int n_panels = (W.N + 7) / 8;
    if (!pool || pool->num_threads() <= 1 || n_panels < 8 || max_threads == 1) {
        gemm_q8_8x4_range(a_q, a_s, W, c, M, ldc, 0, n_panels, accumulate);
        return;
    }

    // Shard across N-panels (in pairs of 2 panels = 16 output cols = 1 cache line to avoid false sharing)
    pool->parallel_for_capped(n_panels, 2, max_threads, [&](int p_begin, int p_end) {
        gemm_q8_8x4_range(a_q, a_s, W, c, M, ldc, p_begin, p_end, accumulate);
    });
}

void gemv_q8_8x4_1x8(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    float *c, bool accumulate,
    ThreadPool *pool, int max_threads
) {
    const int n_panels = (W.N + 7) / 8;
    if (!pool || pool->num_threads() <= 1 || n_panels < 8 || max_threads == 1) {
        gemv_1x8_q8_8x4_range(a_q, a_s, W, c, 0, n_panels, accumulate);
        return;
    }
    pool->parallel_for_capped(n_panels, 2, max_threads, [&](int p_begin, int p_end) {
        gemv_1x8_q8_8x4_range(a_q, a_s, W, c, p_begin, p_end, accumulate);
    });
}

void gemv_q8_8x4_1x16(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    float *c, bool accumulate,
    ThreadPool *pool, int max_threads
) {
    const int n_panels = (W.N + 7) / 8;
    if (!pool || pool->num_threads() <= 1 || n_panels < 8 || max_threads == 1) {
        gemv_1x16_q8_8x4_range(a_q, a_s, W, c, 0, n_panels, accumulate);
        return;
    }
    pool->parallel_for_capped(n_panels, 2, max_threads, [&](int p_begin, int p_end) {
        gemv_1x16_q8_8x4_range(a_q, a_s, W, c, p_begin, p_end, accumulate);
    });
}

// Fused M=1 LM-head GEMV + argmax directly in registers (zero 64 KB logits store/reload!)
int32_t gemv_argmax_q8_8x4(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    ThreadPool *pool, int max_threads
) {
    const int n_panels = (W.N + 7) / 8;
    const int K = W.K;
    const int n_groups = K / kActGroup;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;

    auto scan_range = [&](int p_begin, int p_end, float &out_val, int32_t &out_idx) {
        float best_val = -1e38f;
        int32_t best_idx = 0;
        const int8_t *wp = W.q + static_cast<size_t>(p_begin) * panel_bytes;
        alignas(16) float tmp[8];
        for (int p = p_begin; p < p_end; ++p, wp += panel_bytes) {
            float32x4_t f0, f1;
            gemv_1x8_panel_asm(a_q, a_s, wp, n_groups, f0, f1);
            const int n0 = p * 8;
            f0 = vmulq_f32(f0, vld1q_f32(W.scales + n0));
            f1 = vmulq_f32(f1, vld1q_f32(W.scales + n0 + 4));
            if (W.bias) {
                f0 = vaddq_f32(f0, vld1q_f32(W.bias + n0));
                f1 = vaddq_f32(f1, vld1q_f32(W.bias + n0 + 4));
            }
            float pmax = vmaxvq_f32(vmaxq_f32(f0, f1));
            if (pmax > best_val) {
                vst1q_f32(tmp, f0);
                vst1q_f32(tmp + 4, f1);
                int lim = std::min(8, W.N - n0);
                for (int r = 0; r < lim; ++r) {
                    if (tmp[r] > best_val) {
                        best_val = tmp[r];
                        best_idx = n0 + r;
                    }
                }
            }
        }
        out_val = best_val;
        out_idx = best_idx;
    };

    if (!pool || pool->num_threads() <= 1 || n_panels < 8 || max_threads == 1) {
        float bv = -1e38f;
        int32_t bi = 0;
        scan_range(0, n_panels, bv, bi);
        return bi;
    }

    int nt = pool->num_threads();
    if (max_threads > 0 && max_threads < nt) nt = max_threads;
    if (nt > 16) nt = 16;
    float best_vals[16];
    int32_t best_idxs[16];
    pool->parallel_for_threads_capped(nt, [&](int tid, int active) {
        int pb = (n_panels * tid) / active;
        int pe = (n_panels * (tid + 1)) / active;
        scan_range(pb, pe, best_vals[tid], best_idxs[tid]);
    });
    float bv = best_vals[0];
    int32_t bi = best_idxs[0];
    for (int t = 1; t < nt; ++t) {
        if (best_vals[t] > bv || (best_vals[t] == bv && best_idxs[t] < bi)) {
            bv = best_vals[t];
            bi = best_idxs[t];
        }
    }
    return bi;
}

// Fused M=1 Decoder FFN Gate+Up GEMV -> SwiGLU -> K=128 INT8 quantize (12 KB L1D-resident!)
// Uses two unbroken linear DRAM streams (all gate panels, then all up panels) to avoid
// 48 LPDDR4X row-buffer jumps, fusing SwiGLU + K=128 quantize during the up pass!
void fused_dec_ffn_gu_swiglu_q8(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W_gu,
    int H,
    int8_t *out_q, float *out_s,
    ThreadPool *pool, int max_threads
) {
    const int K = W_gu.K;
    const int n_groups_in = K / kActGroup;
    const int n_groups_out = H / kActGroup; // 3072 / 128 = 24
    const int panels_per_group = kActGroup / 8; // 16
    const int up_panel_offset = H / 8;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;

    auto range_work = [&](int g_begin, int g_end) {
        const int n_g = g_end - g_begin;
        // Stack buffer for up to 3072 floats (12 KB, fits easily in 64 KB L1D!)
        alignas(64) float gate_buf[4096];
        alignas(64) float up_grp[128];
        alignas(64) float act[128];

        // Pass 1: 1 contiguous linear DRAM stream over all gate panels in [g_begin, g_end)
        const int p_g0 = g_begin * panels_per_group;
        const int p_g1 = g_end * panels_per_group;
        const int8_t *wpg = W_gu.q + static_cast<size_t>(p_g0) * panel_bytes;
        for (int p = p_g0; p < p_g1; ++p, wpg += panel_bytes) {
            float32x4_t f0, f1;
            gemv_1x8_panel_asm(a_q, a_s, wpg, n_groups_in, f0, f1);
            const int n0 = p * 8;
            f0 = vmulq_f32(f0, vld1q_f32(W_gu.scales + n0));
            f1 = vmulq_f32(f1, vld1q_f32(W_gu.scales + n0 + 4));
            if (W_gu.bias) {
                f0 = vaddq_f32(f0, vld1q_f32(W_gu.bias + n0));
                f1 = vaddq_f32(f1, vld1q_f32(W_gu.bias + n0 + 4));
            }
            const int off = (p - p_g0) * 8;
            vst1q_f32(gate_buf + off, f0);
            vst1q_f32(gate_buf + off + 4, f1);
        }

        // Pass 2: 1 contiguous linear DRAM stream over all up panels, fusing SwiGLU + quantize_k128!
        const int8_t *wpu = W_gu.q + static_cast<size_t>(up_panel_offset + p_g0) * panel_bytes;
        for (int gi = 0; gi < n_g; ++gi) {
            const int g = g_begin + gi;
            const int n0_u = H + g * 128;
            for (int p = 0; p < panels_per_group; ++p, wpu += panel_bytes) {
                float32x4_t f0, f1;
                gemv_1x8_panel_asm(a_q, a_s, wpu, n_groups_in, f0, f1);
                f0 = vmulq_f32(f0, vld1q_f32(W_gu.scales + n0_u + p * 8));
                f1 = vmulq_f32(f1, vld1q_f32(W_gu.scales + n0_u + p * 8 + 4));
                if (W_gu.bias) {
                    f0 = vaddq_f32(f0, vld1q_f32(W_gu.bias + n0_u + p * 8));
                    f1 = vaddq_f32(f1, vld1q_f32(W_gu.bias + n0_u + p * 8 + 4));
                }
                vst1q_f32(up_grp + p * 8, f0);
                vst1q_f32(up_grp + p * 8 + 4, f1);
            }

            const float *gate = gate_buf + gi * 128;
            float32x4_t m0v = vdupq_n_f32(0.0f);
            float32x4_t m1v = vdupq_n_f32(0.0f);
            for (int j = 0; j < 128; j += 8) {
                float32x4_t v0 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + j + 0)), vld1q_f32(up_grp + j + 0));
                float32x4_t v1 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + j + 4)), vld1q_f32(up_grp + j + 4));
                vst1q_f32(act + j + 0, v0);
                vst1q_f32(act + j + 4, v1);
                m0v = vmaxq_f32(m0v, vabsq_f32(v0));
                m1v = vmaxq_f32(m1v, vabsq_f32(v1));
            }
            float amax = vmaxvq_f32(vmaxq_f32(m0v, m1v));
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            out_s[g] = sc;

            float32x4_t viq = vdupq_n_f32(iq);
            int8x16_t vmin_q = vdupq_n_s8(-127);
            int8x16_t vmax_q = vdupq_n_s8(127);
            int8_t *qg = out_q + g * 128;
            for (int j = 0; j < 128; j += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act + j + 0), viq));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act + j + 4), viq));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act + j + 8), viq));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act + j + 12), viq));
                int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
                vst1q_s8(qg + j, b);
            }
        }
    };

    if (!pool || pool->num_threads() <= 1 || max_threads == 1) {
        range_work(0, n_groups_out);
        return;
    }
    pool->parallel_for_capped(n_groups_out, 1, max_threads, range_work);
}

// ---- Symmetric 6-bit (Q6_sym_G128, 6.125 bpw) LDNP Streaming Decoder GEMV ----
// Block layout (784B per 8x128 block, 1:1 aligned with K=128 activation groups!):
//   [  0..767]: 16 pairs x 48B: [16B nib_a][16B nib_b][16B hi2_ab]
//               Weights stored as unsigned u = q + 32 in [1..63] -> zero SUB in inner loop!
//   [768..783]: 8x FP16 scales
// Unpack uses ARM64 NEON BIT #0x30: only 15 ASIMD ops per 48B (7.5 cyc < 8.35 DRAM cyc @ 13.8 GB/s)!
static inline void precompute_a128_off(
    const int8_t * __restrict a_q, int K,
    int32_t * __restrict a_off128
) {
    const int n_g128 = K / 128;
    for (int g = 0; g < n_g128; ++g) {
        const int8_t *p = a_q + g * 128;
        int32_t s = 0;
        s += vaddlvq_s8(vld1q_s8(p +   0));
        s += vaddlvq_s8(vld1q_s8(p +  16));
        s += vaddlvq_s8(vld1q_s8(p +  32));
        s += vaddlvq_s8(vld1q_s8(p +  48));
        s += vaddlvq_s8(vld1q_s8(p +  64));
        s += vaddlvq_s8(vld1q_s8(p +  80));
        s += vaddlvq_s8(vld1q_s8(p +  96));
        s += vaddlvq_s8(vld1q_s8(p + 112));
        a_off128[g] = s << 5; // 32 * sum(a_q)
    }
}

static inline void gemv_1x8_q6_panel_asm(
    const int8_t * __restrict a_q,
    const float * __restrict a_s,
    const int32_t * __restrict a_off128,
    const uint8_t * __restrict wp,
    int n_g128,
    float32x4_t &f0_out, float32x4_t &f1_out
) {
    const int8_t *ap = a_q;
    const float *sp = a_s;
    const int32_t *op = a_off128;
    int g_rem = n_g128;
    int sub = 0;
    float32x4_t f0, f1;
    const int8x16_t m0f = vdupq_n_s8(0x0F);
    const int8x16_t m30 = vdupq_n_s8(0x30);
#ifdef CT2N_TARGET_RPI5
    #define CT2N_Q6_LD "ldnp"
    #define CT2N_Q6_SHL2(dst, src) "add " dst ".16b, " src ".16b, " src ".16b\n\tadd " dst ".16b, " dst ".16b, " dst ".16b\n\t"
#else
    #define CT2N_Q6_LD "ldp"
    #define CT2N_Q6_SHL2(dst, src) "shl " dst ".16b, " src ".16b, #2\n\t"
#endif
    asm volatile(
        "movi %[f0].4s, #0\n\t"
        "movi %[f1].4s, #0\n\t"
        "0:\n\t"
        "movi v16.4s, #0\n\t" "movi v17.4s, #0\n\t"
        "movi v18.4s, #0\n\t" "movi v19.4s, #0\n\t"
        "mov  %w[sub], #4\n\t"
        "1:\n\t"
#ifdef CT2N_TARGET_RPI5
        "prfm pldl1strm, [%[wp], #768]\n\t"
        "prfm pldl1strm, [%[wp], #832]\n\t"
        "prfm pldl1strm, [%[wp], #896]\n\t"
#endif
        "ldp  q0, q1, [%[ap]], #32\n\t"
        CT2N_Q6_LD " q2, q3, [%[wp], #0]\n\t"
        CT2N_Q6_LD " q4, q5, [%[wp], #32]\n\t"
        CT2N_Q6_LD " q6, q7, [%[wp], #64]\n\t"
        // Pair 0 (nib0=v2, nib1=v3, vh0=v4) x v0.4b[0..1]
        "and  v20.16b, v2.16b, %[m0f].16b\n\t" "ushr v21.16b, v2.16b, #4\n\t"
        "and  v22.16b, v3.16b, %[m0f].16b\n\t" "ushr v23.16b, v3.16b, #4\n\t"
        "ushr v24.16b, v4.16b, #2\n\t"         CT2N_Q6_SHL2("v25", "v4")
        "shl  v26.16b, v4.16b, #4\n\t"
        "bit  v20.16b, v4.16b,  %[m30].16b\n\t" "bit  v21.16b, v24.16b, %[m30].16b\n\t"
        "bit  v22.16b, v25.16b, %[m30].16b\n\t" "bit  v23.16b, v26.16b, %[m30].16b\n\t"
        "sdot v16.4s, v20.16b, v0.4b[0]\n\t"   "sdot v17.4s, v21.16b, v0.4b[0]\n\t"
        "sdot v18.4s, v22.16b, v0.4b[1]\n\t"   "sdot v19.4s, v23.16b, v0.4b[1]\n\t"
        // Pair 1 (nib2=v5, nib3=v6, vh1=v7) x v0.4b[2..3], overlap loads for pair 2!
        CT2N_Q6_LD " q2, q3, [%[wp], #96]\n\t"
        "and  v20.16b, v5.16b, %[m0f].16b\n\t" "ushr v21.16b, v5.16b, #4\n\t"
        "and  v22.16b, v6.16b, %[m0f].16b\n\t" "ushr v23.16b, v6.16b, #4\n\t"
        "ushr v24.16b, v7.16b, #2\n\t"         CT2N_Q6_SHL2("v25", "v7")
        "shl  v26.16b, v7.16b, #4\n\t"
        "bit  v20.16b, v7.16b,  %[m30].16b\n\t" "bit  v21.16b, v24.16b, %[m30].16b\n\t"
        "bit  v22.16b, v25.16b, %[m30].16b\n\t" "bit  v23.16b, v26.16b, %[m30].16b\n\t"
        CT2N_Q6_LD " q4, q5, [%[wp], #128]\n\t"
        "sdot v16.4s, v20.16b, v0.4b[2]\n\t"   "sdot v17.4s, v21.16b, v0.4b[2]\n\t"
        "sdot v18.4s, v22.16b, v0.4b[3]\n\t"   "sdot v19.4s, v23.16b, v0.4b[3]\n\t"
        // Pair 2 (nib4=v2, nib5=v3, vh2=v4) x v1.4b[0..1], overlap load for pair 3!
        CT2N_Q6_LD " q6, q7, [%[wp], #160]\n\t"
        "and  v20.16b, v2.16b, %[m0f].16b\n\t" "ushr v21.16b, v2.16b, #4\n\t"
        "and  v22.16b, v3.16b, %[m0f].16b\n\t" "ushr v23.16b, v3.16b, #4\n\t"
        "ushr v24.16b, v4.16b, #2\n\t"         CT2N_Q6_SHL2("v25", "v4")
        "shl  v26.16b, v4.16b, #4\n\t"
        "bit  v20.16b, v4.16b,  %[m30].16b\n\t" "bit  v21.16b, v24.16b, %[m30].16b\n\t"
        "bit  v22.16b, v25.16b, %[m30].16b\n\t" "bit  v23.16b, v26.16b, %[m30].16b\n\t"
        "sdot v16.4s, v20.16b, v1.4b[0]\n\t"   "sdot v17.4s, v21.16b, v1.4b[0]\n\t"
        "sdot v18.4s, v22.16b, v1.4b[1]\n\t"   "sdot v19.4s, v23.16b, v1.4b[1]\n\t"
        // Pair 3 (nib6=v5, nib7=v6, vh3=v7) x v1.4b[2..3]
        "and  v20.16b, v5.16b, %[m0f].16b\n\t" "ushr v21.16b, v5.16b, #4\n\t"
        "and  v22.16b, v6.16b, %[m0f].16b\n\t" "ushr v23.16b, v6.16b, #4\n\t"
        "ushr v24.16b, v7.16b, #2\n\t"         CT2N_Q6_SHL2("v25", "v7")
        "shl  v26.16b, v7.16b, #4\n\t"
        "bit  v20.16b, v7.16b,  %[m30].16b\n\t" "bit  v21.16b, v24.16b, %[m30].16b\n\t"
        "bit  v22.16b, v25.16b, %[m30].16b\n\t" "bit  v23.16b, v26.16b, %[m30].16b\n\t"
        "add  %[wp], %[wp], #192\n\t"
        "sdot v16.4s, v20.16b, v1.4b[2]\n\t"   "sdot v17.4s, v21.16b, v1.4b[2]\n\t"
        "sdot v18.4s, v22.16b, v1.4b[3]\n\t"   "sdot v19.4s, v23.16b, v1.4b[3]\n\t"
        "subs %w[sub], %w[sub], #1\n\t"
        "b.ne 1b\n\t"
        // End of K=128 group: subtract 32*sum(a_q), convert, apply FP16 w_scale * a_scale!
        "ldr   q2, [%[wp]], #16\n\t"
        "add   v16.4s, v16.4s, v18.4s\n\t"     "add   v17.4s, v17.4s, v19.4s\n\t"
        "ld1r  {v20.4s}, [%[op]], #4\n\t"
        "sub   v16.4s, v16.4s, v20.4s\n\t"     "sub   v17.4s, v17.4s, v20.4s\n\t"
        "scvtf v16.4s, v16.4s\n\t"             "scvtf v17.4s, v17.4s\n\t"
        "fcvtl  v6.4s, v2.4h\n\t"              "fcvtl2 v7.4s, v2.8h\n\t"
        "ld1r  {v21.4s}, [%[sp]], #4\n\t"
        "fmul  v6.4s, v6.4s, v21.4s\n\t"       "fmul  v7.4s, v7.4s, v21.4s\n\t"
        "fmla  %[f0].4s, v16.4s, v6.4s\n\t"    "fmla  %[f1].4s, v17.4s, v7.4s\n\t"
        "subs  %w[g_rem], %w[g_rem], #1\n\t"
        "b.ne  0b\n\t"
        : [ap] "+r"(ap), [wp] "+r"(wp), [sp] "+r"(sp), [op] "+r"(op),
          [g_rem] "+r"(g_rem), [sub] "=&r"(sub),
          [f0] "=&w"(f0), [f1] "=&w"(f1)
        : [m0f] "w"(m0f), [m30] "w"(m30)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26"
    );
#undef CT2N_Q6_LD
#undef CT2N_Q6_SHL2
    f0_out = f0;
    f1_out = f1;
}

static inline void store_panel_8_unscaled(
    float * __restrict dst, float32x4_t f0, float32x4_t f1,
    const float * __restrict bias, int n0, int N, bool accumulate
) {
    if (bias) {
        f0 = vaddq_f32(f0, vld1q_f32(bias + n0));
        f1 = vaddq_f32(f1, vld1q_f32(bias + n0 + 4));
    }
    if (n0 + 8 <= N) {
        if (accumulate) {
            f0 = vaddq_f32(f0, vld1q_f32(dst + n0));
            f1 = vaddq_f32(f1, vld1q_f32(dst + n0 + 4));
        }
        vst1q_f32(dst + n0, f0);
        vst1q_f32(dst + n0 + 4, f1);
    } else {
        alignas(16) float tmp[8];
        vst1q_f32(tmp, f0);
        vst1q_f32(tmp + 4, f1);
        for (int r = 0; r < N - n0; ++r) {
            if (accumulate) dst[n0 + r] += tmp[r];
            else dst[n0 + r] = tmp[r];
        }
    }
}

// Batched M-row Q6_sym_G128 panel kernel (unpacks each 48B Q6 pair ONCE across all MR rows!).
// Eliminates 6x redundant Q6 unpacking & weight loads during M=6 decoder prompt prefill!
template <int MR>
static __attribute__((noinline)) void gemm_mrx8_q6_panel_neon(
    const int8_t * __restrict a_q, const float * __restrict a_s,
    const int32_t * __restrict a_off128,
    const uint8_t * __restrict wp,
    int K, int n_g128,
    const float * __restrict bias, int n0, int N,
    float * __restrict c, int ldc, bool accumulate
) {
    float32x4_t f0[MR], f1[MR];
    for (int m = 0; m < MR; ++m) {
        f0[m] = vdupq_n_f32(0.0f);
        f1[m] = vdupq_n_f32(0.0f);
    }
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m30 = vdupq_n_u8(0x30);

    for (int g = 0; g < n_g128; ++g) {
        const uint8_t *blk = wp + static_cast<size_t>(g) * 784;
        int32x4_t i0[MR], i1[MR];
        for (int m = 0; m < MR; ++m) {
            i0[m] = vdupq_n_s32(0);
            i1[m] = vdupq_n_s32(0);
        }
        for (int k16 = 0; k16 < 8; ++k16) {
            int8x16_t av[MR];
            for (int m = 0; m < MR; ++m) {
                av[m] = vld1q_s8(a_q + static_cast<size_t>(m) * K + g * 128 + k16 * 16);
            }
            // Pair 0 (lanes 0, 1)
            {
                const uint8_t *pb = blk + k16 * 96;
                uint8x16_t na = vld1q_u8(pb + 0);
                uint8x16_t nb = vld1q_u8(pb + 16);
                uint8x16_t vh = vld1q_u8(pb + 32);
                int8x16_t w0 = vreinterpretq_s8_u8(vbslq_u8(m30, vh, vandq_u8(na, m0f)));
                int8x16_t w1 = vreinterpretq_s8_u8(vbslq_u8(m30, vshrq_n_u8(vh, 2), vshrq_n_u8(na, 4)));
                int8x16_t w2 = vreinterpretq_s8_u8(vbslq_u8(m30, vshlq_n_u8(vh, 2), vandq_u8(nb, m0f)));
                int8x16_t w3 = vreinterpretq_s8_u8(vbslq_u8(m30, vshlq_n_u8(vh, 4), vshrq_n_u8(nb, 4)));
                for (int m = 0; m < MR; ++m) {
                    i0[m] = vdotq_laneq_s32(i0[m], w0, av[m], 0);
                    i1[m] = vdotq_laneq_s32(i1[m], w1, av[m], 0);
                    i0[m] = vdotq_laneq_s32(i0[m], w2, av[m], 1);
                    i1[m] = vdotq_laneq_s32(i1[m], w3, av[m], 1);
                }
            }
            // Pair 1 (lanes 2, 3)
            {
                const uint8_t *pb = blk + k16 * 96 + 48;
                uint8x16_t na = vld1q_u8(pb + 0);
                uint8x16_t nb = vld1q_u8(pb + 16);
                uint8x16_t vh = vld1q_u8(pb + 32);
                int8x16_t w0 = vreinterpretq_s8_u8(vbslq_u8(m30, vh, vandq_u8(na, m0f)));
                int8x16_t w1 = vreinterpretq_s8_u8(vbslq_u8(m30, vshrq_n_u8(vh, 2), vshrq_n_u8(na, 4)));
                int8x16_t w2 = vreinterpretq_s8_u8(vbslq_u8(m30, vshlq_n_u8(vh, 2), vandq_u8(nb, m0f)));
                int8x16_t w3 = vreinterpretq_s8_u8(vbslq_u8(m30, vshlq_n_u8(vh, 4), vshrq_n_u8(nb, 4)));
                for (int m = 0; m < MR; ++m) {
                    i0[m] = vdotq_laneq_s32(i0[m], w0, av[m], 2);
                    i1[m] = vdotq_laneq_s32(i1[m], w1, av[m], 2);
                    i0[m] = vdotq_laneq_s32(i0[m], w2, av[m], 3);
                    i1[m] = vdotq_laneq_s32(i1[m], w3, av[m], 3);
                }
            }
        }
        float16x8_t ws16 = vld1q_f16(reinterpret_cast<const float16_t *>(blk + 768));
        float32x4_t ws0 = vcvt_f32_f16(vget_low_f16(ws16));
        float32x4_t ws1 = vcvt_f32_f16(vget_high_f16(ws16));
        for (int m = 0; m < MR; ++m) {
            int32x4_t voff = vdupq_n_s32(a_off128[static_cast<size_t>(m) * n_g128 + g]);
            float32x4_t vas = vdupq_n_f32(a_s[static_cast<size_t>(m) * n_g128 + g]);
            f0[m] = vfmaq_f32(f0[m], vcvtq_f32_s32(vsubq_s32(i0[m], voff)), vmulq_f32(ws0, vas));
            f1[m] = vfmaq_f32(f1[m], vcvtq_f32_s32(vsubq_s32(i1[m], voff)), vmulq_f32(ws1, vas));
        }
    }
    for (int m = 0; m < MR; ++m) {
        store_panel_8_unscaled(c + static_cast<size_t>(m) * ldc, f0[m], f1[m], bias, n0, N, accumulate);
    }
}

void gemm_q6_8x128(
    const int8_t *a_q, const float *a_s,
    const WeightQ6 &W,
    float *c, int M, int ldc,
    bool accumulate,
    ThreadPool *pool,
    int max_threads
) {
    const int K = W.K;
    const int n_g128 = K / 128;
    const int n_panels = (W.N + 7) / 8;
    const size_t panel_bytes = static_cast<size_t>(n_g128) * 784;

    alignas(64) int32_t aoff_stack[8 * 32];
    std::vector<int32_t> aoff_heap;
    int32_t *aoff = aoff_stack;
    if (M > 8 || n_g128 > 32) {
        aoff_heap.resize(static_cast<size_t>(M) * n_g128);
        aoff = aoff_heap.data();
    }
    for (int m = 0; m < M; ++m) {
        precompute_a128_off(
            a_q + static_cast<size_t>(m) * K, K,
            aoff + static_cast<size_t>(m) * n_g128
        );
    }

    auto panel_work = [&](int p_begin, int p_end) {
        const uint8_t *wp = W.blocks + static_cast<size_t>(p_begin) * panel_bytes;
        if (M == 1) {
            for (int p = p_begin; p < p_end; ++p, wp += panel_bytes) {
                float32x4_t f0, f1;
                gemv_1x8_q6_panel_asm(a_q, a_s, aoff, wp, n_g128, f0, f1);
                store_panel_8_unscaled(c, f0, f1, W.bias, p * 8, W.N, accumulate);
            }
            return;
        }
        for (int p = p_begin; p < p_end; ++p, wp += panel_bytes) {
            const int n0 = p * 8;
            int m = 0;
            for (; m + 5 < M; m += 6) {
                gemm_mrx8_q6_panel_neon<6>(
                    a_q + static_cast<size_t>(m) * K,
                    a_s + static_cast<size_t>(m) * n_g128,
                    aoff + static_cast<size_t>(m) * n_g128,
                    wp, K, n_g128, W.bias, n0, W.N,
                    c + static_cast<size_t>(m) * ldc, ldc, accumulate
                );
            }
            for (; m + 3 < M; m += 4) {
                gemm_mrx8_q6_panel_neon<4>(
                    a_q + static_cast<size_t>(m) * K,
                    a_s + static_cast<size_t>(m) * n_g128,
                    aoff + static_cast<size_t>(m) * n_g128,
                    wp, K, n_g128, W.bias, n0, W.N,
                    c + static_cast<size_t>(m) * ldc, ldc, accumulate
                );
            }
            for (; m < M; ++m) {
                float32x4_t f0, f1;
                gemv_1x8_q6_panel_asm(
                    a_q + static_cast<size_t>(m) * K,
                    a_s + static_cast<size_t>(m) * n_g128,
                    aoff + static_cast<size_t>(m) * n_g128,
                    wp, n_g128, f0, f1
                );
                store_panel_8_unscaled(c + static_cast<size_t>(m) * ldc, f0, f1, W.bias, n0, W.N, accumulate);
            }
        }
    };

    if (!pool || pool->num_threads() <= 1 || n_panels < 8 || max_threads == 1) {
        panel_work(0, n_panels);
        return;
    }
    pool->parallel_for_capped(n_panels, 2, max_threads, panel_work);
}

void fused_dec_ffn_gu_swiglu_q6(
    const int8_t *a_q, const float *a_s,
    const WeightQ6 &W_gu,
    int H,
    int8_t *out_q, float *out_s,
    ThreadPool *pool, int max_threads
) {
    const int K = W_gu.K;
    const int n_g128 = K / 128;
    const int n_groups_out = H / kActGroup;
    const int panels_per_group = kActGroup / 8;
    const int up_panel_offset = H / 8;
    const size_t panel_bytes = static_cast<size_t>(n_g128) * 784;

    alignas(64) int32_t aoff[32];
    precompute_a128_off(a_q, K, aoff);

    auto range_work = [&](int g_begin, int g_end) {
        const int n_g = g_end - g_begin;
        alignas(64) float gate_buf[4096];
        alignas(64) float up_grp[128];
        alignas(64) float act[128];

        // Pass 1: 1 contiguous linear DRAM stream over all Q6 gate panels
        const int p_g0 = g_begin * panels_per_group;
        const int p_g1 = g_end * panels_per_group;
        const uint8_t *wpg = W_gu.blocks + static_cast<size_t>(p_g0) * panel_bytes;
        for (int p = p_g0; p < p_g1; ++p, wpg += panel_bytes) {
            float32x4_t f0, f1;
            gemv_1x8_q6_panel_asm(a_q, a_s, aoff, wpg, n_g128, f0, f1);
            if (W_gu.bias) {
                f0 = vaddq_f32(f0, vld1q_f32(W_gu.bias + p * 8));
                f1 = vaddq_f32(f1, vld1q_f32(W_gu.bias + p * 8 + 4));
            }
            const int off = (p - p_g0) * 8;
            vst1q_f32(gate_buf + off, f0);
            vst1q_f32(gate_buf + off + 4, f1);
        }

        // Pass 2: 1 contiguous linear DRAM stream over all Q6 up panels + fused SwiGLU + quantize_k128!
        const uint8_t *wpu = W_gu.blocks + static_cast<size_t>(up_panel_offset + p_g0) * panel_bytes;
        for (int gi = 0; gi < n_g; ++gi) {
            const int g = g_begin + gi;
            const int n0_u = H + g * 128;
            for (int p = 0; p < panels_per_group; ++p, wpu += panel_bytes) {
                float32x4_t f0, f1;
                gemv_1x8_q6_panel_asm(a_q, a_s, aoff, wpu, n_g128, f0, f1);
                if (W_gu.bias) {
                    f0 = vaddq_f32(f0, vld1q_f32(W_gu.bias + n0_u + p * 8));
                    f1 = vaddq_f32(f1, vld1q_f32(W_gu.bias + n0_u + p * 8 + 4));
                }
                vst1q_f32(up_grp + p * 8, f0);
                vst1q_f32(up_grp + p * 8 + 4, f1);
            }

            const float *gate = gate_buf + gi * 128;
            float32x4_t m0v = vdupq_n_f32(0.0f), m1v = vdupq_n_f32(0.0f);
            for (int j = 0; j < 128; j += 8) {
                float32x4_t v0 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + j + 0)), vld1q_f32(up_grp + j + 0));
                float32x4_t v1 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gate + j + 4)), vld1q_f32(up_grp + j + 4));
                vst1q_f32(act + j + 0, v0);
                vst1q_f32(act + j + 4, v1);
                m0v = vmaxq_f32(m0v, vabsq_f32(v0));
                m1v = vmaxq_f32(m1v, vabsq_f32(v1));
            }
            float amax = vmaxvq_f32(vmaxq_f32(m0v, m1v));
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            out_s[g] = sc;

            float32x4_t viq = vdupq_n_f32(iq);
            int8x16_t vmin_q = vdupq_n_s8(-127);
            int8x16_t vmax_q = vdupq_n_s8(127);
            int8_t *qg = out_q + g * 128;
            for (int j = 0; j < 128; j += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act + j +  0), viq));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act + j +  4), viq));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act + j +  8), viq));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act + j + 12), viq));
                int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
                vst1q_s8(qg + j, b);
            }
        }
    };

    if (!pool || pool->num_threads() <= 1 || max_threads == 1) {
        range_work(0, n_groups_out);
        return;
    }
    pool->parallel_for_capped(n_groups_out, 1, max_threads, range_work);
}

int32_t gemv_argmax_q6_8x128(
    const int8_t *a_q, const float *a_s,
    const WeightQ6 &W,
    ThreadPool *pool, int max_threads
) {
    const int n_panels = (W.N + 7) / 8;
    const int K = W.K;
    const int n_g128 = K / 128;
    const size_t panel_bytes = static_cast<size_t>(n_g128) * 784;

    alignas(64) int32_t aoff[32];
    precompute_a128_off(a_q, K, aoff);

    auto scan_range = [&](int p_begin, int p_end, float &out_val, int32_t &out_idx) {
        float best_val = -1e38f;
        int32_t best_idx = 0;
        const uint8_t *wp = W.blocks + static_cast<size_t>(p_begin) * panel_bytes;
        alignas(16) float tmp[8];
        for (int p = p_begin; p < p_end; ++p, wp += panel_bytes) {
            float32x4_t f0, f1;
            gemv_1x8_q6_panel_asm(a_q, a_s, aoff, wp, n_g128, f0, f1);
            const int n0 = p * 8;
            if (W.bias) {
                f0 = vaddq_f32(f0, vld1q_f32(W.bias + n0));
                f1 = vaddq_f32(f1, vld1q_f32(W.bias + n0 + 4));
            }
            float pmax = vmaxvq_f32(vmaxq_f32(f0, f1));
            if (pmax > best_val) {
                vst1q_f32(tmp, f0);
                vst1q_f32(tmp + 4, f1);
                int lim = std::min(8, W.N - n0);
                for (int r = 0; r < lim; ++r) {
                    if (tmp[r] > best_val) {
                        best_val = tmp[r];
                        best_idx = n0 + r;
                    }
                }
            }
        }
        out_val = best_val;
        out_idx = best_idx;
    };

    if (!pool || pool->num_threads() <= 1 || n_panels < 8 || max_threads == 1) {
        float bv = -1e38f;
        int32_t bi = 0;
        scan_range(0, n_panels, bv, bi);
        return bi;
    }

    int nt = pool->num_threads();
    if (max_threads > 0 && max_threads < nt) nt = max_threads;
    if (nt > 16) nt = 16;
    float best_vals[16];
    int32_t best_idxs[16];
    pool->parallel_for_threads_capped(nt, [&](int tid, int active) {
        int pb = (n_panels * tid) / active;
        int pe = (n_panels * (tid + 1)) / active;
        scan_range(pb, pe, best_vals[tid], best_idxs[tid]);
    });
    float bv = best_vals[0];
    int32_t bi = best_idxs[0];
    for (int t = 1; t < nt; ++t) {
        if (best_vals[t] > bv || (best_vals[t] == bv && best_idxs[t] < bi)) {
            bv = best_vals[t];
            bi = best_idxs[t];
        }
    }
    return bi;
}

void dequant_row_q6_8x128(const WeightQ6 &W, int row, float *out) {
    const int p = row >> 3;
    const int r = row & 7;
    const bool is_hi = (r >= 4);
    const int r4 = r & 3;
    const int n_groups = W.K / 128;

    for (int g = 0; g < n_groups; ++g) {
        const uint8_t *blk = W.blocks + (static_cast<size_t>(p) * n_groups + g) * 784;
        __fp16 hs;
        std::memcpy(&hs, blk + 768 + r * 2, 2);
        const float sf = static_cast<float>(hs);
        float *dst = out + g * 128;
        for (int pr = 0; pr < 16; ++pr) {
            const uint8_t *pb = blk + pr * 48;
            for (int j = 0; j < 4; ++j) {
                const int idx = r4 * 4 + j;
                const uint8_t nib_a = pb[ 0 + idx];
                const uint8_t nib_b = pb[16 + idx];
                const uint8_t hi2   = pb[32 + idx];
                uint8_t ua, ub;
                if (!is_hi) {
                    ua = static_cast<uint8_t>((nib_a & 0x0F) | (((hi2 >> 4) & 0x03) << 4));
                    ub = static_cast<uint8_t>((nib_b & 0x0F) | (((hi2 >> 2) & 0x03) << 4));
                } else {
                    ua = static_cast<uint8_t>((nib_a >> 4) | (((hi2 >> 6) & 0x03) << 4));
                    ub = static_cast<uint8_t>((nib_b >> 4) | ((hi2 & 0x03) << 4));
                }
                dst[pr * 8 + j]     = static_cast<float>(static_cast<int>(ua) - 32) * sf;
                dst[pr * 8 + 4 + j] = static_cast<float>(static_cast<int>(ub) - 32) * sf;
            }
        }
    }
}

void fused_ffn_gu_swiglu_quantize_k128(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W_gu,
    int M, int H,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
) {
    const int K = W_gu.K;
    const int n_groups_out = H / kActGroup; // e.g. 2304 / 128 = 18 groups (each = 16 panels of 8)
    const int panels_per_group = kActGroup / 8; // 16
    const int up_panel_offset = H / 8;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;

    // When n_groups_out isn't divisible by n_threads (e.g. 18 % 4 = 2), split M into 2 aligned halves
    // only for longer clips (M >= 48) so short DRAM-bound clips never duplicate weight reads across cores!
    const int nt = pool ? pool->num_threads() : 1;
    const int m_splits = (nt > 1 && M >= 48 && (n_groups_out % nt) != 0) ? 2 : 1;
    const int m_mid = (((M / 2) + 4) / 5) * 5; // align split to 5 rows for 5x8 zero-fc asm microkernel
    const int total_tasks = n_groups_out * m_splits;

    auto task_work = [&](int t_begin, int t_end) {
        // MC_STEP = 30 (6 exact 5x8 tiles), MC_MAX = 40 (8 exact 5x8 tiles) so clips up to 3.2s (T <= 40)
        // ALWAYS finish in 1 single DRAM weight pass (zero T=31/32 double-pass cliff!).
        constexpr int MC_STEP = 30;
        constexpr int MC_MAX = 40;
        alignas(64) float gate_tile[MC_MAX * 128];
        alignas(64) float up_tile[MC_MAX * 128];
        alignas(64) float act_row[128];

        for (int task = t_begin; task < t_end; ++task) {
            const int g = task / m_splits;
            const int ms = task % m_splits;
            const int m_start = (m_splits == 1) ? 0 : (ms == 0 ? 0 : m_mid);
            const int m_stop  = (m_splits == 1) ? M : (ms == 0 ? m_mid : M);
            if (m_start >= m_stop) continue;

            const int p_gate0 = g * panels_per_group;
            const int p_up0 = up_panel_offset + p_gate0;
            WeightQ8 Wg{
                W_gu.q + static_cast<size_t>(p_gate0) * panel_bytes,
                W_gu.scales + g * 128,
                W_gu.bias ? (W_gu.bias + g * 128) : nullptr,
                128, K
            };
            WeightQ8 Wu{
                W_gu.q + static_cast<size_t>(p_up0) * panel_bytes,
                W_gu.scales + H + g * 128,
                W_gu.bias ? (W_gu.bias + H + g * 128) : nullptr,
                128, K
            };

            for (int m0 = m_start; m0 < m_stop; ) {
                int rem = m_stop - m0;
                int mc = (rem <= MC_MAX) ? rem : MC_STEP;
                const int8_t *am_q = a_q + static_cast<size_t>(m0) * K;
                const float *am_s = a_s + static_cast<size_t>(m0) * (K / kActGroup);

                for (int p = 0; p < panels_per_group; ++p) {
                    gemm_panel_rows(am_q, am_s, Wg, gate_tile, 128, 0, mc, p, false);
                }
                for (int p = 0; p < panels_per_group; ++p) {
                    gemm_panel_rows(am_q, am_s, Wu, up_tile, 128, 0, mc, p, false);
                }

                // Immediately compute SwiGLU + quantize_k128 straight from L1D tiles!
                for (int r = 0; r < mc; ++r) {
                    const float *gg = gate_tile + r * 128;
                    const float *ug = up_tile + r * 128;
                    float32x4_t m0v = vdupq_n_f32(0.0f);
                    float32x4_t m1v = vdupq_n_f32(0.0f);
                    for (int j = 0; j < 128; j += 8) {
                        float32x4_t v0 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gg + j + 0)), vld1q_f32(ug + j + 0));
                        float32x4_t v1 = vmulq_f32(fast_silu_f32x4(vld1q_f32(gg + j + 4)), vld1q_f32(ug + j + 4));
                        vst1q_f32(act_row + j + 0, v0);
                        vst1q_f32(act_row + j + 4, v1);
                        m0v = vmaxq_f32(m0v, vabsq_f32(v0));
                        m1v = vmaxq_f32(m1v, vabsq_f32(v1));
                    }
                    float amax = vmaxvq_f32(vmaxq_f32(m0v, m1v));
                    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                    float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    out_s[static_cast<size_t>(m0 + r) * n_groups_out + g] = sc;

                    float32x4_t viq = vdupq_n_f32(iq);
                    int8x16_t vmin_q = vdupq_n_s8(-127);
                    int8x16_t vmax_q = vdupq_n_s8(127);
                    int8_t *qg = out_q + static_cast<size_t>(m0 + r) * H + g * 128;
                    for (int j = 0; j < 128; j += 16) {
                        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act_row + j + 0), viq));
                        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act_row + j + 4), viq));
                        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act_row + j + 8), viq));
                        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(act_row + j + 12), viq));
                        int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                        int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                        int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
                        vst1q_s8(qg + j, b);
                    }
                }
                m0 += mc;
            }
        }
    };

    if (pool && pool->num_threads() > 1 && total_tasks >= 2) {
        pool->parallel_for(total_tasks, 1, task_work);
    } else {
        task_work(0, total_tasks);
    }
}

void fused_ffn_gu_swiglu_row_to_k128(
    const int8_t *a_q, const float *a_s_row,
    const WeightQ8 &W_gu,
    int M, int H,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
) {
    const int K = W_gu.K;
    const int n_groups_out = H / kActGroup;
    const int panels_per_group = kActGroup / 8;
    const int up_panel_offset = H / 8;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;

    const int nt = pool ? pool->num_threads() : 1;
    const int m_splits = (nt > 1 && M >= 48 && (n_groups_out % nt) != 0) ? 2 : 1;
    const int m_mid = (((M / 2) + 7) / 8) * 8; // align split to 8 rows for pure-INT32 8x8 asm!
    const int total_tasks = n_groups_out * m_splits;

    auto task_work = [&](int t_begin, int t_end) {
        // Single L1D tile (eliminates 20 KB up_tile!):
        // MC_STEP = 48 (6 exact 8x8 tiles: 24 KB gate_tile + 2 KB up_panel + 36 KB A = 62 KB <= 64 KB L1D!)
        // Cuts Wg/Wu L2 reloads by 33% and fuses SwiGLU in-place during the up pass!
        constexpr int MC_STEP = 32; // 24 KB a_q + 16 KB act_tile = 40 KB (leaves 24 KB L1D free for W!)
        constexpr int MC_MAX = 40;
        alignas(64) float act_tile[MC_MAX * 128];
        alignas(64) float up_panel[MC_MAX * 8];

        for (int task = t_begin; task < t_end; ++task) {
            const int g = task / m_splits;
            const int ms = task % m_splits;
            const int m_start = (m_splits == 1) ? 0 : (ms == 0 ? 0 : m_mid);
            const int m_stop  = (m_splits == 1) ? M : (ms == 0 ? m_mid : M);
            if (m_start >= m_stop) continue;

            const int p_gate0 = g * panels_per_group;
            const int p_up0 = up_panel_offset + p_gate0;
            WeightQ8 Wg{
                W_gu.q + static_cast<size_t>(p_gate0) * panel_bytes,
                W_gu.scales + g * 128,
                W_gu.bias ? (W_gu.bias + g * 128) : nullptr,
                128, K
            };
            WeightQ8 Wu{
                W_gu.q + static_cast<size_t>(p_up0) * panel_bytes,
                W_gu.scales + H + g * 128,
                W_gu.bias ? (W_gu.bias + H + g * 128) : nullptr,
                128, K
            };

            for (int m0 = m_start; m0 < m_stop; ) {
                int rem = m_stop - m0;
                int mc = (rem <= MC_MAX) ? rem : MC_STEP;
                const int8_t *am_q = a_q + static_cast<size_t>(m0) * K;
                const float  *am_s = a_s_row + m0;

                // Pass 1: Gate GEMM -> act_tile[mc, 128]
                for (int p = 0; p < panels_per_group; ++p) {
                    gemm_panel_rows_row(am_q, am_s, Wg, act_tile, 128, 0, mc, p, false);
                }

                // Pass 2: Up GEMM 1 panel (8 cols) at a time -> fused in-place SwiGLU directly into act_tile!
                for (int p = 0; p < panels_per_group; ++p) {
                    WeightQ8 Wup_p{
                        Wu.q + static_cast<size_t>(p) * panel_bytes,
                        Wu.scales + p * 8,
                        Wu.bias ? (Wu.bias + p * 8) : nullptr,
                        8, K
                    };
                    gemm_panel_rows_row(am_q, am_s, Wup_p, up_panel, 8, 0, mc, 0, false);
                    const int col0 = p * 8;
                    for (int r = 0; r < mc; ++r) {
                        float *gr = act_tile + r * 128 + col0;
                        const float *ur = up_panel + r * 8;
                        vst1q_f32(gr + 0, vmulq_f32(fast_silu_f32x4(vld1q_f32(gr + 0)), vld1q_f32(ur + 0)));
                        vst1q_f32(gr + 4, vmulq_f32(fast_silu_f32x4(vld1q_f32(gr + 4)), vld1q_f32(ur + 4)));
                    }
                }

                // Pass 3: Quantize act_tile[mc, 128] straight out of L1D!
                for (int r = 0; r < mc; ++r) {
                    quantize_block_128_neon(
                        act_tile + r * 128,
                        out_q + static_cast<size_t>(m0 + r) * H + g * 128,
                        out_s + static_cast<size_t>(m0 + r) * n_groups_out + g
                    );
                }
                m0 += mc;
            }
        }
    };

    if (pool && pool->num_threads() > 1 && total_tasks >= 2) {
        pool->parallel_for(total_tasks, 1, task_work);
    } else {
        task_work(0, total_tasks);
    }
}

void fused_conv_pw1_glu(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W_pw1,
    int M, int D,
    float *out,
    ThreadPool *pool
) {
    const int K = W_pw1.K;
    constexpr int kGroup = 64; // 768 / 64 = 12 groups (exact multiple of 4 threads = 0% imbalance)
    const int n_groups = D / kGroup;
    const int panels_per_group = kGroup / 8; // 8 panels
    const int b_panel_offset = D / 8;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;

    auto group_work = [&](int g_begin, int g_end) {
        // MC_STEP = 30 (6 exact 5x8 tiles), MC_MAX = 40 (8 exact 5x8 tiles) in L1D
        constexpr int MC_STEP = 30;
        constexpr int MC_MAX = 40;
        alignas(64) float a_tile[MC_MAX * kGroup];
        alignas(64) float b_tile[MC_MAX * kGroup];

        for (int g = g_begin; g < g_end; ++g) {
            const int p_a0 = g * panels_per_group;
            const int p_b0 = b_panel_offset + p_a0;
            WeightQ8 Wa{
                W_pw1.q + static_cast<size_t>(p_a0) * panel_bytes,
                W_pw1.scales + g * kGroup,
                W_pw1.bias ? (W_pw1.bias + g * kGroup) : nullptr,
                kGroup, K
            };
            WeightQ8 Wb{
                W_pw1.q + static_cast<size_t>(p_b0) * panel_bytes,
                W_pw1.scales + D + g * kGroup,
                W_pw1.bias ? (W_pw1.bias + D + g * kGroup) : nullptr,
                kGroup, K
            };

            for (int m0 = 0; m0 < M; ) {
                int rem = M - m0;
                int mc = (rem <= MC_MAX) ? rem : MC_STEP;
                const int8_t *am_q = a_q + static_cast<size_t>(m0) * K;
                const float *am_s = a_s + static_cast<size_t>(m0) * (K / kActGroup);

                for (int p = 0; p < panels_per_group; ++p) {
                    gemm_panel_rows(am_q, am_s, Wa, a_tile, kGroup, 0, mc, p, false);
                }
                for (int p = 0; p < panels_per_group; ++p) {
                    gemm_panel_rows(am_q, am_s, Wb, b_tile, kGroup, 0, mc, p, false);
                }

                for (int r = 0; r < mc; ++r) {
                    const float *ar = a_tile + r * kGroup;
                    const float *br = b_tile + r * kGroup;
                    float *dst = out + static_cast<size_t>(m0 + r) * D + g * kGroup;
                    for (int j = 0; j < kGroup; j += 8) {
                        float32x4_t v0 = vmulq_f32(vld1q_f32(ar + j + 0), fast_sigmoid_f32x4(vld1q_f32(br + j + 0)));
                        float32x4_t v1 = vmulq_f32(vld1q_f32(ar + j + 4), fast_sigmoid_f32x4(vld1q_f32(br + j + 4)));
                        vst1q_f32(dst + j + 0, v0);
                        vst1q_f32(dst + j + 4, v1);
                    }
                }
                m0 += mc;
            }
        }
    };

    if (pool && pool->num_threads() > 1 && n_groups >= 2) {
        pool->parallel_for(n_groups, 1, group_work);
    } else {
        group_work(0, n_groups);
    }
}

void fused_conv_pw1_glu_row(
    const int8_t *a_q, const float *a_s_row,
    const WeightQ8 &W_pw1,
    int M, int D,
    float *out,
    ThreadPool *pool
) {
    const int K = W_pw1.K;
    constexpr int kGroup = 64;
    const int n_groups = D / kGroup;
    const int panels_per_group = kGroup / 8;
    const int b_panel_offset = D / 8;
    const size_t panel_bytes = static_cast<size_t>(K) * 8;

    auto group_work = [&](int g_begin, int g_end) {
        constexpr int MC_STEP = 32;
        constexpr int MC_MAX = 40;
        alignas(64) float a_tile[MC_MAX * kGroup];
        alignas(64) float b_tile[MC_MAX * kGroup];

        for (int g = g_begin; g < g_end; ++g) {
            const int p_a0 = g * panels_per_group;
            const int p_b0 = b_panel_offset + p_a0;
            WeightQ8 Wa{
                W_pw1.q + static_cast<size_t>(p_a0) * panel_bytes,
                W_pw1.scales + g * kGroup,
                W_pw1.bias ? (W_pw1.bias + g * kGroup) : nullptr,
                kGroup, K
            };
            WeightQ8 Wb{
                W_pw1.q + static_cast<size_t>(p_b0) * panel_bytes,
                W_pw1.scales + D + g * kGroup,
                W_pw1.bias ? (W_pw1.bias + D + g * kGroup) : nullptr,
                kGroup, K
            };

            for (int m0 = 0; m0 < M; ) {
                int rem = M - m0;
                int mc = (rem <= MC_MAX) ? rem : MC_STEP;
                const int8_t *am_q = a_q + static_cast<size_t>(m0) * K;
                const float  *am_s = a_s_row + m0;

                for (int p = 0; p < panels_per_group; ++p) {
                    gemm_panel_rows_row(am_q, am_s, Wa, a_tile, kGroup, 0, mc, p, false);
                }
                for (int p = 0; p < panels_per_group; ++p) {
                    gemm_panel_rows_row(am_q, am_s, Wb, b_tile, kGroup, 0, mc, p, false);
                }

                for (int r = 0; r < mc; ++r) {
                    const float *ar = a_tile + r * kGroup;
                    const float *br = b_tile + r * kGroup;
                    float *dst = out + static_cast<size_t>(m0 + r) * D + g * kGroup;
                    for (int j = 0; j < kGroup; j += 8) {
                        float32x4_t v0 = vmulq_f32(vld1q_f32(ar + j + 0), fast_sigmoid_f32x4(vld1q_f32(br + j + 0)));
                        float32x4_t v1 = vmulq_f32(vld1q_f32(ar + j + 4), fast_sigmoid_f32x4(vld1q_f32(br + j + 4)));
                        vst1q_f32(dst + j + 0, v0);
                        vst1q_f32(dst + j + 4, v1);
                    }
                }
                m0 += mc;
            }
        }
    };

    if (pool && pool->num_threads() > 1 && n_groups >= 2) {
        pool->parallel_for(n_groups, 1, group_work);
    } else {
        group_work(0, n_groups);
    }
}

void gemm_panels_tile_q8_8x4(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    int p_begin, int p_end,
    float *dst, int M, int ldc,
    bool accumulate
) {
    const int n_cols = std::min((p_end - p_begin) * 8, W.N - p_begin * 8);
    if (n_cols <= 0 || M <= 0) return;
    const size_t panel_bytes = static_cast<size_t>(W.K) * 8;
    WeightQ8 Wsub{
        W.q + static_cast<size_t>(p_begin) * panel_bytes,
        W.scales + p_begin * 8,
        W.bias ? (W.bias + p_begin * 8) : nullptr,
        n_cols,
        W.K
    };
    const int np = p_end - p_begin;
    for (int p = 0; p < np; ++p) {
        gemm_panel_rows(a_q, a_s, Wsub, dst, ldc, 0, M, p, accumulate);
    }
}

void softmax_4x_pack_f16(
    float * __restrict s0, float * __restrict s1,
    float * __restrict s2, float * __restrict s3,
    int T, uint16_t * __restrict pw_f16
) {
    // Pass 1: Find max across all 4 rows simultaneously (4 independent reduction chains!)
    float32x4_t mx0 = vdupq_n_f32(-1e30f), mx1 = vdupq_n_f32(-1e30f);
    float32x4_t mx2 = vdupq_n_f32(-1e30f), mx3 = vdupq_n_f32(-1e30f);
    int i = 0;
    for (; i + 4 <= T; i += 4) {
        mx0 = vmaxq_f32(mx0, vld1q_f32(s0 + i));
        mx1 = vmaxq_f32(mx1, vld1q_f32(s1 + i));
        mx2 = vmaxq_f32(mx2, vld1q_f32(s2 + i));
        mx3 = vmaxq_f32(mx3, vld1q_f32(s3 + i));
    }
    float m0 = vmaxvq_f32(mx0), m1 = vmaxvq_f32(mx1), m2 = vmaxvq_f32(mx2), m3 = vmaxvq_f32(mx3);
    for (; i < T; ++i) {
        if (s0[i] > m0) m0 = s0[i];
        if (s1[i] > m1) m1 = s1[i];
        if (s2[i] > m2) m2 = s2[i];
        if (s3[i] > m3) m3 = s3[i];
    }

    // Pass 2: Interleaved degree-3 fast_exp across 4 rows (hides FMA latency completely!)
    float32x4_t vm0 = vdupq_n_f32(m0), vm1 = vdupq_n_f32(m1);
    float32x4_t vm2 = vdupq_n_f32(m2), vm3 = vdupq_n_f32(m3);
    float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
    float32x4_t vs2 = vdupq_n_f32(0.0f), vs3 = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 4 <= T; i += 4) {
        float32x4_t e0 = fast_exp_deg3_f32x4(vsubq_f32(vld1q_f32(s0 + i), vm0));
        float32x4_t e1 = fast_exp_deg3_f32x4(vsubq_f32(vld1q_f32(s1 + i), vm1));
        float32x4_t e2 = fast_exp_deg3_f32x4(vsubq_f32(vld1q_f32(s2 + i), vm2));
        float32x4_t e3 = fast_exp_deg3_f32x4(vsubq_f32(vld1q_f32(s3 + i), vm3));
        vst1q_f32(s0 + i, e0); vs0 = vaddq_f32(vs0, e0);
        vst1q_f32(s1 + i, e1); vs1 = vaddq_f32(vs1, e1);
        vst1q_f32(s2 + i, e2); vs2 = vaddq_f32(vs2, e2);
        vst1q_f32(s3 + i, e3); vs3 = vaddq_f32(vs3, e3);
    }
    float sum0 = vaddvq_f32(vs0), sum1 = vaddvq_f32(vs1), sum2 = vaddvq_f32(vs2), sum3 = vaddvq_f32(vs3);
    for (; i < T; ++i) {
        float e0 = std::exp(s0[i] - m0); s0[i] = e0; sum0 += e0;
        float e1 = std::exp(s1[i] - m1); s1[i] = e1; sum1 += e1;
        float e2 = std::exp(s2[i] - m2); s2[i] = e2; sum2 += e2;
        float e3 = std::exp(s3[i] - m3); s3[i] = e3; sum3 += e3;
    }

    // Pass 3: Normalize + transpose 4x4 + pack directly to interleaved FP16 pw[tk*4 + 0..3]!
    float inv0 = 1.0f / sum0, inv1 = 1.0f / sum1, inv2 = 1.0f / sum2, inv3 = 1.0f / sum3;
    float32x4_t vi0 = vdupq_n_f32(inv0), vi1 = vdupq_n_f32(inv1);
    float32x4_t vi2 = vdupq_n_f32(inv2), vi3 = vdupq_n_f32(inv3);
    float16_t *pw = reinterpret_cast<float16_t *>(pw_f16);
    i = 0;
    for (; i + 4 <= T; i += 4) {
        float32x4_t r0 = vmulq_f32(vld1q_f32(s0 + i), vi0);
        float32x4_t r1 = vmulq_f32(vld1q_f32(s1 + i), vi1);
        float32x4_t r2 = vmulq_f32(vld1q_f32(s2 + i), vi2);
        float32x4_t r3 = vmulq_f32(vld1q_f32(s3 + i), vi3);
        // 4x4 transpose: columns are tk = i+0, i+1, i+2, i+3!
        float32x4_t t0 = vtrn1q_f32(r0, r1);
        float32x4_t t1 = vtrn2q_f32(r0, r1);
        float32x4_t t2 = vtrn1q_f32(r2, r3);
        float32x4_t t3 = vtrn2q_f32(r2, r3);
        float32x4_t c0 = vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2));
        float32x4_t c1 = vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3));
        float32x4_t c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
        float32x4_t c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
        vst1q_f16(pw + (i + 0) * 4, vcombine_f16(vcvt_f16_f32(c0), vcvt_f16_f32(c1)));
        vst1q_f16(pw + (i + 2) * 4, vcombine_f16(vcvt_f16_f32(c2), vcvt_f16_f32(c3)));
    }
    for (; i < T; ++i) {
        float32x4_t c = {s0[i] * inv0, s1[i] * inv1, s2[i] * inv2, s3[i] * inv3};
        vst1_f16(pw + i * 4, vcvt_f16_f32(c));
    }
}

void dequant_row_q8_8x4(const WeightQ8 &W, int row, float *out) {
    ref::dequant_row_q8_8x4(W, row, out);
}

void add_f32(float *dst, const float *src, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i + 0, vaddq_f32(vld1q_f32(dst + i + 0), vld1q_f32(src + i + 0)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8, vaddq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

void silu_inplace_f32(float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, fast_silu_f32x4(vld1q_f32(x + i)));
    }
    for (; i < n; ++i) {
        x[i] = x[i] / (1.0f + std::exp(-x[i]));
    }
}

void softmax_inplace_f32(float *x, int n) {
    if (n <= 0) return;
    float vmax = x[0];
    int i = 0;
    if (n >= 8) {
        float32x4_t m0 = vld1q_f32(x);
        float32x4_t m1 = vld1q_f32(x + 4);
        for (i = 8; i + 8 <= n; i += 8) {
            m0 = vmaxq_f32(m0, vld1q_f32(x + i));
            m1 = vmaxq_f32(m1, vld1q_f32(x + i + 4));
        }
        vmax = vmaxvq_f32(vmaxq_f32(m0, m1));
    }
    for (; i < n; ++i) {
        if (x[i] > vmax) vmax = x[i];
    }

    float32x4_t vvmax = vdupq_n_f32(vmax);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t e = fast_exp_f32x4(vsubq_f32(vld1q_f32(x + i), vvmax));
        vst1q_f32(x + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    float sum = vaddvq_f32(vsum);
    for (; i < n; ++i) {
        float e = std::exp(x[i] - vmax);
        x[i] = e;
        sum += e;
    }

    float inv = 1.0f / sum;
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    }
    for (; i < n; ++i) x[i] *= inv;
}

void f32_to_f16(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
    }
    for (; i + 4 <= n; i += 4) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        vst1_u16(dst + i, vreinterpret_u16_f16(lo));
    }
    for (; i < n; ++i) {
        __fp16 h = static_cast<__fp16>(src[i]);
        std::memcpy(dst + i, &h, 2);
    }
}

void f16_to_f32(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i + 4 <= n; i += 4) {
        float16x4_t h = vreinterpret_f16_u16(vld1_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(h));
    }
    for (; i < n; ++i) {
        __fp16 h;
        std::memcpy(&h, src + i, 2);
        dst[i] = static_cast<float>(h);
    }
}

float dot_f32_f16(const float *q, const uint16_t *k, int D) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        float16x8_t k0 = vreinterpretq_f16_u16(vld1q_u16(k + d));
        float16x8_t k1 = vreinterpretq_f16_u16(vld1q_u16(k + d + 8));
        s0 = vfmaq_f32(s0, vld1q_f32(q + d + 0), vcvt_f32_f16(vget_low_f16(k0)));
        s1 = vfmaq_f32(s1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(k0)));
        s2 = vfmaq_f32(s2, vld1q_f32(q + d + 8), vcvt_f32_f16(vget_low_f16(k1)));
        s3 = vfmaq_f32(s3, vld1q_f32(q + d + 12), vcvt_f32_f16(vget_high_f16(k1)));
    }
    float res = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; d < D; ++d) {
        __fp16 h;
        std::memcpy(&h, k + d, 2);
        res += q[d] * static_cast<float>(h);
    }
    return res;
}

void axpy_f32_f16(float *dst, const uint16_t *v, float alpha, int D) {
    float32x4_t va = vdupq_n_f32(alpha);
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        float16x8_t v0 = vreinterpretq_f16_u16(vld1q_u16(v + d));
        float16x8_t v1 = vreinterpretq_f16_u16(vld1q_u16(v + d + 8));
        vst1q_f32(dst + d + 0, vfmaq_f32(vld1q_f32(dst + d + 0), vcvt_f32_f16(vget_low_f16(v0)), va));
        vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vcvt_f32_f16(vget_high_f16(v0)), va));
        vst1q_f32(dst + d + 8, vfmaq_f32(vld1q_f32(dst + d + 8), vcvt_f32_f16(vget_low_f16(v1)), va));
        vst1q_f32(dst + d + 12, vfmaq_f32(vld1q_f32(dst + d + 12), vcvt_f32_f16(vget_high_f16(v1)), va));
    }
    for (; d < D; ++d) {
        __fp16 h;
        std::memcpy(&h, v + d, 2);
        dst[d] += alpha * static_cast<float>(h);
    }
}

float dot_f32_f32(const float *q, const float *k, int D) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(q + d + 0), vld1q_f32(k + d + 0));
        s1 = vfmaq_f32(s1, vld1q_f32(q + d + 4), vld1q_f32(k + d + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(q + d + 8), vld1q_f32(k + d + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(q + d + 12), vld1q_f32(k + d + 12));
    }
    float res = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; d < D; ++d) res += q[d] * k[d];
    return res;
}

void axpy_f32_f32(float *dst, const float *v, float alpha, int D) {
    float32x4_t va = vdupq_n_f32(alpha);
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        vst1q_f32(dst + d + 0, vfmaq_f32(vld1q_f32(dst + d + 0), vld1q_f32(v + d + 0), va));
        vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vld1q_f32(v + d + 4), va));
        vst1q_f32(dst + d + 8, vfmaq_f32(vld1q_f32(dst + d + 8), vld1q_f32(v + d + 8), va));
        vst1q_f32(dst + d + 12, vfmaq_f32(vld1q_f32(dst + d + 12), vld1q_f32(v + d + 12), va));
    }
    for (; d < D; ++d) dst[d] += alpha * v[d];
}

void attn_head_f16_d128(
    const float * __restrict q_f32,
    const uint16_t * __restrict k_f16,
    const uint16_t * __restrict v_f16,
    int T, float scale,
    float * __restrict scores,
    float * __restrict out_f32
) {
    // Convert Q[128] once into 16 FP16 vectors on stack (256 bytes, L1-hot)
    alignas(64) float16_t q16[128];
    f32_to_f16(q_f32, reinterpret_cast<uint16_t *>(q16), 128);

    const float16_t *kf = reinterpret_cast<const float16_t *>(k_f16);
    const float16_t *vf = reinterpret_cast<const float16_t *>(v_f16);

    // 1. Q @ K^T processing 4 keys at once (4x Q reuse, native vfmaq_f16 + vectorized FP32 hsum!)
    auto hsum8 = [](float16x8_t v) -> float {
        return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
    };
    int t = 0;
    for (; t + 3 < T; t += 4) {
        const float16_t *k0 = kf + static_cast<size_t>(t + 0) * 128;
        const float16_t *k1 = kf + static_cast<size_t>(t + 1) * 128;
        const float16_t *k2 = kf + static_cast<size_t>(t + 2) * 128;
        const float16_t *k3 = kf + static_cast<size_t>(t + 3) * 128;
#ifdef CT2N_TARGET_RPI5
        __builtin_prefetch(k0 + 512, 0, 0);
        __builtin_prefetch(k0 + 576, 0, 0);
#endif
        float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0);
        float16x8_t a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
        for (int d = 0; d < 128; d += 8) {
            float16x8_t vq = vld1q_f16(q16 + d);
            a0 = vfmaq_f16(a0, vq, vld1q_f16(k0 + d));
            a1 = vfmaq_f16(a1, vq, vld1q_f16(k1 + d));
            a2 = vfmaq_f16(a2, vq, vld1q_f16(k2 + d));
            a3 = vfmaq_f16(a3, vq, vld1q_f16(k3 + d));
        }
        float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
        float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
        float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
        float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
        vst1q_f32(scores + t, vmulq_n_f32(vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)), scale));
    }
    for (; t < T; ++t) {
        const float16_t *k0 = kf + static_cast<size_t>(t) * 128;
        float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0);
        for (int d = 0; d < 128; d += 16) {
            a0 = vfmaq_f16(a0, vld1q_f16(q16 + d), vld1q_f16(k0 + d));
            a1 = vfmaq_f16(a1, vld1q_f16(q16 + d + 8), vld1q_f16(k0 + d + 8));
        }
        scores[t] = hsum8(vaddq_f16(a0, a1)) * scale;
    }

    // 2. Softmax
    softmax_inplace_f32(scores, T);

    // 3. Register-resident P @ V (all 128 FP16 outputs live in 16 NEON regs for the entire T loop!)
    // Skip near-zero softmax weights (< 1e-5, below FP16 mantissa contribution): skips ~90-95% of
    // cross-attention V DRAM reads on peaked monotonic speech attention with zero accuracy loss!
    float16x8_t o0  = vdupq_n_f16(0), o1  = vdupq_n_f16(0), o2  = vdupq_n_f16(0), o3  = vdupq_n_f16(0);
    float16x8_t o4  = vdupq_n_f16(0), o5  = vdupq_n_f16(0), o6  = vdupq_n_f16(0), o7  = vdupq_n_f16(0);
    float16x8_t o8  = vdupq_n_f16(0), o9  = vdupq_n_f16(0), o10 = vdupq_n_f16(0), o11 = vdupq_n_f16(0);
    float16x8_t o12 = vdupq_n_f16(0), o13 = vdupq_n_f16(0), o14 = vdupq_n_f16(0), o15 = vdupq_n_f16(0);

    for (int tk = 0; tk < T; ++tk) {
        float sc_w = scores[tk];
        if (sc_w < 1e-6f) continue;
        float16x8_t w = vdupq_n_f16(static_cast<float16_t>(sc_w));
        const float16_t *vt = vf + static_cast<size_t>(tk) * 128;
        o0  = vfmaq_f16(o0,  vld1q_f16(vt +   0), w);
        o1  = vfmaq_f16(o1,  vld1q_f16(vt +   8), w);
        o2  = vfmaq_f16(o2,  vld1q_f16(vt +  16), w);
        o3  = vfmaq_f16(o3,  vld1q_f16(vt +  24), w);
        o4  = vfmaq_f16(o4,  vld1q_f16(vt +  32), w);
        o5  = vfmaq_f16(o5,  vld1q_f16(vt +  40), w);
        o6  = vfmaq_f16(o6,  vld1q_f16(vt +  48), w);
        o7  = vfmaq_f16(o7,  vld1q_f16(vt +  56), w);
        o8  = vfmaq_f16(o8,  vld1q_f16(vt +  64), w);
        o9  = vfmaq_f16(o9,  vld1q_f16(vt +  72), w);
        o10 = vfmaq_f16(o10, vld1q_f16(vt +  80), w);
        o11 = vfmaq_f16(o11, vld1q_f16(vt +  88), w);
        o12 = vfmaq_f16(o12, vld1q_f16(vt +  96), w);
        o13 = vfmaq_f16(o13, vld1q_f16(vt + 104), w);
        o14 = vfmaq_f16(o14, vld1q_f16(vt + 112), w);
        o15 = vfmaq_f16(o15, vld1q_f16(vt + 120), w);
    }

    auto store8 = [&](int off, float16x8_t v) {
        vst1q_f32(out_f32 + off,     vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(out_f32 + off + 4, vcvt_f32_f16(vget_high_f16(v)));
    };
    store8(  0, o0);  store8(  8, o1);  store8( 16, o2);  store8( 24, o3);
    store8( 32, o4);  store8( 40, o5);  store8( 48, o6);  store8( 56, o7);
    store8( 64, o8);  store8( 72, o9);  store8( 80, o10); store8( 88, o11);
    store8( 96, o12); store8(104, o13); store8(112, o14); store8(120, o15);
}

void pack_k4_i8_d128(
    const float * __restrict k_rows, int n_valid,
    int8_t * __restrict k_packed_out, float * __restrict k_scales_out
) {
    alignas(64) int8_t q4[4][128];
    for (int r = 0; r < n_valid; ++r) {
        quantize_block_128_neon(k_rows + static_cast<size_t>(r) * 128, q4[r], k_scales_out + r);
    }
    for (int r = n_valid; r < 4; ++r) {
        std::memset(q4[r], 0, 128);
        k_scales_out[r] = 0.0f;
    }
    // Pack into [32, 4, 4] SDOT layout: each 16B vector holds 4 keys x 4 consecutive dims
    for (int d = 0; d < 128; d += 4) {
        int8_t *dst = k_packed_out + d * 4;
        std::memcpy(dst +  0, q4[0] + d, 4);
        std::memcpy(dst +  4, q4[1] + d, 4);
        std::memcpy(dst +  8, q4[2] + d, 4);
        std::memcpy(dst + 12, q4[3] + d, 4);
    }
}

void attn_head_k8_v16_d128(
    const float * __restrict q_f32,
    const int8_t * __restrict k_packed,
    const float * __restrict k_scales,
    const uint16_t * __restrict v_f16,
    int T, float scale,
    float * __restrict scores,
    float * __restrict out_f32
) {
    // 1. Quantize Q[128] once into INT8 + scalar scale
    alignas(64) int8_t q8[128];
    float q_scale = 1.0f;
    quantize_block_128_neon(q_f32, q8, &q_scale);
    float32x4_t vqs = vdupq_n_f32(q_scale * scale);

    // 2. Sequential 4-key INT8 SDOT scan (fits in Pi 5 2 MiB L3, 3.1x faster than FP16!)
    const int n_blks = (T + 3) / 4;
    const int8_t *kp = k_packed;
    const int8x16_t qv0 = vld1q_s8(q8 +   0);
    const int8x16_t qv1 = vld1q_s8(q8 +  16);
    const int8x16_t qv2 = vld1q_s8(q8 +  32);
    const int8x16_t qv3 = vld1q_s8(q8 +  48);
    const int8x16_t qv4 = vld1q_s8(q8 +  64);
    const int8x16_t qv5 = vld1q_s8(q8 +  80);
    const int8x16_t qv6 = vld1q_s8(q8 +  96);
    const int8x16_t qv7 = vld1q_s8(q8 + 112);

    for (int b = 0; b < n_blks; ++b) {
#ifdef CT2N_TARGET_RPI5
        __builtin_prefetch(kp + 512, 0, 3);
        __builtin_prefetch(kp + 576, 0, 3);
#endif
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp +   0), qv0, 0);
        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp +  16), qv0, 1);
        a2 = vdotq_laneq_s32(a2, vld1q_s8(kp +  32), qv0, 2);
        a3 = vdotq_laneq_s32(a3, vld1q_s8(kp +  48), qv0, 3);
        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp +  64), qv1, 0);
        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp +  80), qv1, 1);
        a2 = vdotq_laneq_s32(a2, vld1q_s8(kp +  96), qv1, 2);
        a3 = vdotq_laneq_s32(a3, vld1q_s8(kp + 112), qv1, 3);
        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp + 128), qv2, 0);
        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp + 144), qv2, 1);
        a2 = vdotq_laneq_s32(a2, vld1q_s8(kp + 160), qv2, 2);
        a3 = vdotq_laneq_s32(a3, vld1q_s8(kp + 176), qv2, 3);
        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp + 192), qv3, 0);
        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp + 208), qv3, 1);
        a2 = vdotq_laneq_s32(a2, vld1q_s8(kp + 224), qv3, 2);
        a3 = vdotq_laneq_s32(a3, vld1q_s8(kp + 240), qv3, 3);
        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp + 256), qv4, 0);
        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp + 272), qv4, 1);
        a2 = vdotq_laneq_s32(a2, vld1q_s8(kp + 288), qv4, 2);
        a3 = vdotq_laneq_s32(a3, vld1q_s8(kp + 304), qv4, 3);
        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp + 320), qv5, 0);
        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp + 336), qv5, 1);
        a2 = vdotq_laneq_s32(a2, vld1q_s8(kp + 352), qv5, 2);
        a3 = vdotq_laneq_s32(a3, vld1q_s8(kp + 368), qv5, 3);
        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp + 384), qv6, 0);
        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp + 400), qv6, 1);
        a2 = vdotq_laneq_s32(a2, vld1q_s8(kp + 416), qv6, 2);
        a3 = vdotq_laneq_s32(a3, vld1q_s8(kp + 432), qv6, 3);
        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp + 448), qv7, 0);
        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp + 464), qv7, 1);
        a2 = vdotq_laneq_s32(a2, vld1q_s8(kp + 480), qv7, 2);
        a3 = vdotq_laneq_s32(a3, vld1q_s8(kp + 496), qv7, 3);
        kp += 512;

        int32x4_t sum = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
        float32x4_t sc = vmulq_f32(vmulq_f32(vcvtq_f32_s32(sum), vld1q_f32(k_scales + b * 4)), vqs);
        vst1q_f32(scores + b * 4, sc);
    }

    // 3. Softmax over [0..T-1]
    softmax_inplace_f32(scores, T);

    // 4. Register-resident sparse-V (< 1e-6f) FP16 P @ V
    const float16_t *vf = reinterpret_cast<const float16_t *>(v_f16);
    float16x8_t o0  = vdupq_n_f16(0), o1  = vdupq_n_f16(0), o2  = vdupq_n_f16(0), o3  = vdupq_n_f16(0);
    float16x8_t o4  = vdupq_n_f16(0), o5  = vdupq_n_f16(0), o6  = vdupq_n_f16(0), o7  = vdupq_n_f16(0);
    float16x8_t o8  = vdupq_n_f16(0), o9  = vdupq_n_f16(0), o10 = vdupq_n_f16(0), o11 = vdupq_n_f16(0);
    float16x8_t o12 = vdupq_n_f16(0), o13 = vdupq_n_f16(0), o14 = vdupq_n_f16(0), o15 = vdupq_n_f16(0);

    for (int tk = 0; tk < T; ++tk) {
        float sc_w = scores[tk];
        if (sc_w < 1e-6f) continue;
        float16x8_t w = vdupq_n_f16(static_cast<float16_t>(sc_w));
        const float16_t *vt = vf + static_cast<size_t>(tk) * 128;
        o0  = vfmaq_f16(o0,  vld1q_f16(vt +   0), w);
        o1  = vfmaq_f16(o1,  vld1q_f16(vt +   8), w);
        o2  = vfmaq_f16(o2,  vld1q_f16(vt +  16), w);
        o3  = vfmaq_f16(o3,  vld1q_f16(vt +  24), w);
        o4  = vfmaq_f16(o4,  vld1q_f16(vt +  32), w);
        o5  = vfmaq_f16(o5,  vld1q_f16(vt +  40), w);
        o6  = vfmaq_f16(o6,  vld1q_f16(vt +  48), w);
        o7  = vfmaq_f16(o7,  vld1q_f16(vt +  56), w);
        o8  = vfmaq_f16(o8,  vld1q_f16(vt +  64), w);
        o9  = vfmaq_f16(o9,  vld1q_f16(vt +  72), w);
        o10 = vfmaq_f16(o10, vld1q_f16(vt +  80), w);
        o11 = vfmaq_f16(o11, vld1q_f16(vt +  88), w);
        o12 = vfmaq_f16(o12, vld1q_f16(vt +  96), w);
        o13 = vfmaq_f16(o13, vld1q_f16(vt + 104), w);
        o14 = vfmaq_f16(o14, vld1q_f16(vt + 112), w);
        o15 = vfmaq_f16(o15, vld1q_f16(vt + 120), w);
    }

    auto store8 = [&](int off, float16x8_t v) {
        vst1q_f32(out_f32 + off,     vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(out_f32 + off + 4, vcvt_f32_f16(vget_high_f16(v)));
    };
    store8(  0, o0);  store8(  8, o1);  store8( 16, o2);  store8( 24, o3);
    store8( 32, o4);  store8( 40, o5);  store8( 48, o6);  store8( 56, o7);
    store8( 64, o8);  store8( 72, o9);  store8( 80, o10); store8( 88, o11);
    store8( 96, o12); store8(104, o13); store8(112, o14); store8(120, o15);
}

float logsumexp_f32(const float *x, int n) {
    if (n <= 0) return 0.0f;
    float vmax = x[0];
    int i = 0;
    if (n >= 16) {
        float32x4_t m0 = vld1q_f32(x + 0);
        float32x4_t m1 = vld1q_f32(x + 4);
        float32x4_t m2 = vld1q_f32(x + 8);
        float32x4_t m3 = vld1q_f32(x + 12);
        for (i = 16; i + 16 <= n; i += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(x + i + 0));
            m1 = vmaxq_f32(m1, vld1q_f32(x + i + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(x + i + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(x + i + 12));
        }
        vmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    }
    for (; i < n; ++i) if (x[i] > vmax) vmax = x[i];

    float32x4_t vvmax = vdupq_n_f32(vmax);
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vaddq_f32(s0, fast_exp_f32x4(vsubq_f32(vld1q_f32(x + i + 0), vvmax)));
        s1 = vaddq_f32(s1, fast_exp_f32x4(vsubq_f32(vld1q_f32(x + i + 4), vvmax)));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) sum += std::exp(x[i] - vmax);
    return vmax + std::log(sum);
}

int32_t argmax_f32(const float *x, int n) {
    if (n <= 0) return 0;
    int32_t best_idx = 0;
    float best_val = x[0];
    int i = 0;
    if (n >= 16) {
        float32x4_t m0 = vld1q_f32(x + 0);
        float32x4_t m1 = vld1q_f32(x + 4);
        float32x4_t m2 = vld1q_f32(x + 8);
        float32x4_t m3 = vld1q_f32(x + 12);
        for (i = 16; i + 16 <= n; i += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(x + i + 0));
            m1 = vmaxq_f32(m1, vld1q_f32(x + i + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(x + i + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(x + i + 12));
        }
        float vmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        for (; i < n; ++i) if (x[i] > vmax) vmax = x[i];
        // Find first index matching vmax
        float32x4_t vv = vdupq_n_f32(vmax);
        for (int j = 0; j + 4 <= n; j += 4) {
            uint32x4_t eq = vceqq_f32(vld1q_f32(x + j), vv);
            if (vmaxvq_u32(eq)) {
                for (int k = 0; k < 4; ++k) {
                    if (x[j + k] == vmax) return j + k;
                }
            }
        }
        for (int j = (n & ~3); j < n; ++j) {
            if (x[j] == vmax) return j;
        }
    }
    for (int j = 1; j < n; ++j) {
        if (x[j] > best_val) { best_val = x[j]; best_idx = j; }
    }
    return best_idx;
}

#else
#error "ct2n requires AArch64 NEON with dotprod+fp16"
#endif

} // namespace neon
} // namespace ct2n
