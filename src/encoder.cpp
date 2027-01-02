#include "encoder.h"
#include "kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace ct2n {

struct EncProfile {
    bool enabled = false;
    double sub_ms = 0.0;
    double ffn_norm_ms = 0.0;
    double ffn_gu_ms = 0.0;
    double ffn_down_ms = 0.0;
    double att_qkv_ms = 0.0;
    double att_sdpa_ms = 0.0;
    double sdpa_prep_ms = 0.0;
    double sdpa_qk_ms = 0.0;
    double sdpa_sm_ms = 0.0;
    double sdpa_pv_ms = 0.0;
    double att_out_ms = 0.0;
    double conv_pw1_ms = 0.0;
    double conv_dw_ms = 0.0;
    double conv_pw2_ms = 0.0;
    double final_norm_ms = 0.0;

    static double now_ms() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    }
};

#if defined(__aarch64__) || defined(__arm64__)
// Fast pipelined SiLU helper for subsampler (matches kernels_neon.cpp accuracy, zero FDIV stalls!)
static inline float32x4_t enc_fast_silu_f32x4(float32x4_t x) {
    float32x4_t nx = vnegq_f32(x);
    nx = vmaxq_f32(vminq_f32(nx, vdupq_n_f32(88.3762626647949f)), vdupq_n_f32(-88.3762626647949f));
    const float32x4_t log2e  = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndaq_f32(vmulq_f32(nx, log2e));
    int32x4_t n = vcvtq_s32_f32(fx);
    float32x4_t r = vfmsq_f32(vfmsq_f32(nx, fx, ln2_hi), fx, ln2_lo);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), vdupq_n_f32(1.9875691500e-4f), r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vaddq_f32(vfmaq_f32(r, p, r2), vdupq_n_f32(1.0f));
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    float32x4_t ex = vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
    float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), ex);
    float32x4_t inv = vrecpeq_f32(d);
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    return vmulq_f32(x, inv);
}

// FP16 3x3 stride-2 pad-1 depthwise Conv2d fused with per-row INT8 quantization!
// Uses native vfmaq_f16 (32 ch/iter = 2x SIMD throughput) and eliminates 48 KB dw1/dw2 intermediate buffers!
static inline void dwconv2d_row_3x3_s2_p1_f16_qrow(
    const float16_t *r0, const float16_t *r1, const float16_t *r2,
    int F_in, int C,
    const float16_t *w_9c, const float16_t *bias,
    int8_t *out_q, float *out_s, int F_out
) {
    const float16_t *rows[3] = {r0, r1, r2};
    alignas(64) float16_t tmp16[256];
    for (int fo = 0; fo < F_out; ++fo) {
        const float16_t *srcs[9];
        const float16_t *wks[9];
        int n_valid = 0;
        for (int kt = 0; kt < 3; ++kt) {
            if (!rows[kt]) continue;
            for (int kf = 0; kf < 3; ++kf) {
                int fi = fo * 2 + kf - 1;
                if (fi < 0 || fi >= F_in) continue;
                srcs[n_valid] = rows[kt] + static_cast<size_t>(fi) * C;
                wks[n_valid]  = w_9c + static_cast<size_t>(kt * 3 + kf) * C;
                ++n_valid;
            }
        }
        float16x8_t m0 = vdupq_n_f16(0), m1 = vdupq_n_f16(0);
        float16x8_t m2 = vdupq_n_f16(0), m3 = vdupq_n_f16(0);
        for (int c = 0; c < C; c += 32) {
            float16x8_t a0 = vld1q_f16(bias + c +  0);
            float16x8_t a1 = vld1q_f16(bias + c +  8);
            float16x8_t a2 = vld1q_f16(bias + c + 16);
            float16x8_t a3 = vld1q_f16(bias + c + 24);
            for (int vi = 0; vi < n_valid; ++vi) {
                const float16_t *s = srcs[vi] + c;
                const float16_t *w = wks[vi] + c;
                a0 = vfmaq_f16(a0, vld1q_f16(s +  0), vld1q_f16(w +  0));
                a1 = vfmaq_f16(a1, vld1q_f16(s +  8), vld1q_f16(w +  8));
                a2 = vfmaq_f16(a2, vld1q_f16(s + 16), vld1q_f16(w + 16));
                a3 = vfmaq_f16(a3, vld1q_f16(s + 24), vld1q_f16(w + 24));
            }
            vst1q_f16(tmp16 + c +  0, a0);
            vst1q_f16(tmp16 + c +  8, a1);
            vst1q_f16(tmp16 + c + 16, a2);
            vst1q_f16(tmp16 + c + 24, a3);
            m0 = vmaxq_f16(m0, vabsq_f16(a0));
            m1 = vmaxq_f16(m1, vabsq_f16(a1));
            m2 = vmaxq_f16(m2, vabsq_f16(a2));
            m3 = vmaxq_f16(m3, vabsq_f16(a3));
        }
        float16x8_t mm = vmaxq_f16(vmaxq_f16(m0, m1), vmaxq_f16(m2, m3));
        float amax = std::max(
            vmaxvq_f32(vcvt_f32_f16(vget_low_f16(mm))),
            vmaxvq_f32(vcvt_f32_f16(vget_high_f16(mm)))
        );
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        out_s[fo] = sc;

        float32x4_t viq = vdupq_n_f32(iq);
        int8x16_t vmin_q = vdupq_n_s8(-127);
        int8x16_t vmax_q = vdupq_n_s8(127);
        int8_t *dst_q = out_q + static_cast<size_t>(fo) * C;
        for (int c = 0; c < C; c += 16) {
            float16x8_t h0 = vld1q_f16(tmp16 + c + 0);
            float16x8_t h1 = vld1q_f16(tmp16 + c + 8);
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)),  viq));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), viq));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)),  viq));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), viq));
            int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)), vmax_q), vmin_q);
            vst1q_s8(dst_q + c, b);
        }
    }
}

// Vectorized 16 x 256 -> 256 x 16 FP32 transpose using NEON 4x4 micro-transposes!
static inline void transpose_16x256_f32(const float * __restrict src, float * __restrict dst) {
    for (int f = 0; f < 16; f += 4) {
        const float *r0 = src + (f + 0) * 256;
        const float *r1 = src + (f + 1) * 256;
        const float *r2 = src + (f + 2) * 256;
        const float *r3 = src + (f + 3) * 256;
        for (int c = 0; c < 256; c += 4) {
            float32x4_t v0 = vld1q_f32(r0 + c);
            float32x4_t v1 = vld1q_f32(r1 + c);
            float32x4_t v2 = vld1q_f32(r2 + c);
            float32x4_t v3 = vld1q_f32(r3 + c);
            float32x4_t t0 = vtrn1q_f32(v0, v1);
            float32x4_t t1 = vtrn2q_f32(v0, v1);
            float32x4_t t2 = vtrn1q_f32(v2, v3);
            float32x4_t t3 = vtrn2q_f32(v2, v3);
            vst1q_f32(dst + (c + 0) * 16 + f, vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2)));
            vst1q_f32(dst + (c + 1) * 16 + f, vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3)));
            vst1q_f32(dst + (c + 2) * 16 + f, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
            vst1q_f32(dst + (c + 3) * 16 + f, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
        }
    }
}
#endif

// FP16 L2-resident fused streaming subsampler!
// Total working set per thread: 96 KB (t1_ring FP16) + 48 KB (t2_ring FP16) + ~180 KB weights/scratch
// = ~324 KB < 512 KB Cortex-A76 L2 (down from 523 KB FP32 overflow!), with 2x FP16 conv0/dw1/dw2 SIMD!
static int run_subsampler(
    const Model &model,
    const float *mel, int T_mel,
    EncoderScratch &sc,
    std::vector<float> &x_out,
    ThreadPool *pool
) {
    const int C = model.hdr.sub_channels; // 256
    const int F0 = model.hdr.n_mel_bins;  // 128
    const int T1 = (T_mel - 1) / 2 + 1;
    const int F1 = F0 / 2;                // 64
    const int T2 = (T1 - 1) / 2 + 1;
    const int F2 = F1 / 2;                // 32
    const int T3 = (T2 - 1) / 2 + 1;
    const int F3 = F2 / 2;                // 16
    const int D_flat = C * F3;            // 4096
    const int D = model.hdr.enc_dim;      // 768

    // Pre-transpose 3x3 kernels [C, 9] -> [9, C]:
    // conv0 accumulates in FP32 (preserving full log-mel dynamic range) and stores FP16 into L2-resident t1_ring!
    alignas(64) float     w0_9c[9 * 256];
    alignas(64) float16_t w2_9c[9 * 256];
    alignas(64) float16_t w5_9c[9 * 256];
    alignas(64) float16_t b2_16[256];
    alignas(64) float16_t b5_16[256];
    for (int c = 0; c < C; ++c) {
        b2_16[c] = static_cast<float16_t>(model.sub.conv2_b[c]);
        b5_16[c] = static_cast<float16_t>(model.sub.conv5_b[c]);
        for (int k = 0; k < 9; ++k) {
            w0_9c[k * C + c] = model.sub.conv0_w[c * 9 + k];
            w2_9c[k * C + c] = static_cast<float16_t>(model.sub.conv2_w[c * 9 + k]);
            w5_9c[k * C + c] = static_cast<float16_t>(model.sub.conv5_w[c * 9 + k]);
        }
    }

    sc.aq.resize(static_cast<size_t>(T3) * D_flat);
    sc.as.resize(static_cast<size_t>(T3) * (D_flat / kActGroup));

    auto stream_work = [&](int t3_begin, int t3_end) {
        // Per-thread FP16 L2-resident ring buffers: 96 KB (t1) + 48 KB (t2) = 144 KB total!
        std::vector<float16_t> t1_ring(static_cast<size_t>(3) * F1 * C);
        std::vector<float16_t> t2_ring(static_cast<size_t>(3) * F2 * C);
        int t1_id[3] = {-2, -2, -2};
        int t2_id[3] = {-2, -2, -2};

        alignas(64) int8_t q1_buf[32 * 256];
        alignas(64) float  s1_buf[32];
        alignas(64) float  pw1_buf[32 * 256];

        alignas(64) int8_t q2_buf[16 * 256];
        alignas(64) float  s2_buf[16];
        alignas(64) float  pw2_buf[16 * 256];
        alignas(64) float  row_flat[4096];

        auto get_t1 = [&](int t1) -> const float16_t * {
            if (t1 < 0 || t1 >= T1) return nullptr;
            int slot = t1 % 3;
            float16_t *dst_row = t1_ring.data() + static_cast<size_t>(slot) * F1 * C;
            if (t1_id[slot] == t1) return dst_row;

            for (int fo = 0; fo < F1; ++fo) {
                float vals[9];
                int taps[9];
                int n_valid = 0;
                for (int kt = 0; kt < 3; ++kt) {
                    int ti = t1 * 2 + kt - 1;
                    if (ti < 0 || ti >= T_mel) continue;
                    const float *mrow = mel + static_cast<size_t>(ti) * F0;
                    for (int kf = 0; kf < 3; ++kf) {
                        int fi = fo * 2 + kf - 1;
                        if (fi < 0 || fi >= F0) continue;
                        vals[n_valid] = mrow[fi];
                        taps[n_valid] = kt * 3 + kf;
                        ++n_valid;
                    }
                }
                float16_t *dst = dst_row + static_cast<size_t>(fo) * C;
                // FP32 accumulation + fused register-resident SiLU -> FP16 store into 96 KB L2 ring!
                for (int c = 0; c < C; c += 16) {
                    float32x4_t a0 = vld1q_f32(model.sub.conv0_b + c +  0);
                    float32x4_t a1 = vld1q_f32(model.sub.conv0_b + c +  4);
                    float32x4_t a2 = vld1q_f32(model.sub.conv0_b + c +  8);
                    float32x4_t a3 = vld1q_f32(model.sub.conv0_b + c + 12);
                    for (int vi = 0; vi < n_valid; ++vi) {
                        float32x4_t vv = vdupq_n_f32(vals[vi]);
                        const float *wk = w0_9c + taps[vi] * C + c;
                        a0 = vfmaq_f32(a0, vld1q_f32(wk +  0), vv);
                        a1 = vfmaq_f32(a1, vld1q_f32(wk +  4), vv);
                        a2 = vfmaq_f32(a2, vld1q_f32(wk +  8), vv);
                        a3 = vfmaq_f32(a3, vld1q_f32(wk + 12), vv);
                    }
                    a0 = enc_fast_silu_f32x4(a0);
                    a1 = enc_fast_silu_f32x4(a1);
                    a2 = enc_fast_silu_f32x4(a2);
                    a3 = enc_fast_silu_f32x4(a3);
                    vst1q_f16(dst + c + 0, vcombine_f16(vcvt_f16_f32(a0), vcvt_f16_f32(a1)));
                    vst1q_f16(dst + c + 8, vcombine_f16(vcvt_f16_f32(a2), vcvt_f16_f32(a3)));
                }
            }
            t1_id[slot] = t1;
            return dst_row;
        };

        auto get_t2 = [&](int t2) -> const float16_t * {
            if (t2 < 0 || t2 >= T2) return nullptr;
            int slot = t2 % 3;
            float16_t *dst_row = t2_ring.data() + static_cast<size_t>(slot) * F2 * C;
            if (t2_id[slot] == t2) return dst_row;

            const float16_t *r0 = get_t1(t2 * 2 - 1);
            const float16_t *r1 = get_t1(t2 * 2 + 0);
            const float16_t *r2 = get_t1(t2 * 2 + 1);
            dwconv2d_row_3x3_s2_p1_f16_qrow(r0, r1, r2, F1, C, w2_9c, b2_16, q1_buf, s1_buf, F2);
            neon::gemm_q8_row(q1_buf, s1_buf, model.sub.conv3, pw1_buf, F2, C, false, nullptr);
            // Fused SiLU + FP32->FP16 directly into L2-resident t2_ring!
            const int n_el = F2 * C;
            for (int i = 0; i < n_el; i += 8) {
                float32x4_t lo = enc_fast_silu_f32x4(vld1q_f32(pw1_buf + i));
                float32x4_t hi = enc_fast_silu_f32x4(vld1q_f32(pw1_buf + i + 4));
                vst1q_f16(dst_row + i, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
            }
            t2_id[slot] = t2;
            return dst_row;
        };

        for (int t3 = t3_begin; t3 < t3_end; ++t3) {
            const float16_t *r0 = get_t2(t3 * 2 - 1);
            const float16_t *r1 = get_t2(t3 * 2 + 0);
            const float16_t *r2 = get_t2(t3 * 2 + 1);
            dwconv2d_row_3x3_s2_p1_f16_qrow(r0, r1, r2, F2, C, w5_9c, b5_16, q2_buf, s2_buf, F3);
            neon::gemm_q8_row(q2_buf, s2_buf, model.sub.conv6, pw2_buf, F3, C, false, nullptr);
            neon::silu_inplace_f32(pw2_buf, static_cast<size_t>(F3) * C);

            transpose_16x256_f32(pw2_buf, row_flat);
            neon::quantize_k128(
                row_flat, 1, D_flat,
                sc.aq.data() + static_cast<size_t>(t3) * D_flat,
                sc.as.data() + static_cast<size_t>(t3) * (D_flat / kActGroup)
            );
        }
    };

    if (pool && pool->num_threads() > 1 && T3 >= 4) {
        pool->parallel_for(T3, 2, stream_work);
    } else {
        stream_work(0, T3);
    }

    x_out.resize(static_cast<size_t>(T3) * D);
    neon::gemm_q8_8x4(sc.aq.data(), sc.as.data(), model.sub.out, x_out.data(), T3, D, false, pool);
    return T3;
}

#if defined(__aarch64__) || defined(__arm64__)
// Fused gather + RMSNorm + half-split RoPE + per-token INT8 quantize for a single head row (HD=96).
static inline void gather_qknorm_rope_i8_hd96(
    const float * __restrict src, const float * __restrict norm_w,
    const float * __restrict ct, const float * __restrict st,
    int8_t * __restrict dst8, float * __restrict scale_out, float eps
) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 96; d += 8) {
        float32x4_t a0 = vld1q_f32(src + d);
        float32x4_t a1 = vld1q_f32(src + d + 4);
        s0 = vfmaq_f32(s0, a0, a0);
        s1 = vfmaq_f32(s1, a1, a1);
    }
    float inv = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)) * (1.0f / 96.0f) + eps);
    float32x4_t vinv = vdupq_n_f32(inv);

    alignas(64) float roped[96];
    float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 48; d += 8) {
        float32x4_t x1a = vmulq_f32(vmulq_f32(vld1q_f32(src + d + 0), vinv), vld1q_f32(norm_w + d + 0));
        float32x4_t x1b = vmulq_f32(vmulq_f32(vld1q_f32(src + d + 4), vinv), vld1q_f32(norm_w + d + 4));
        float32x4_t x2a = vmulq_f32(vmulq_f32(vld1q_f32(src + 48 + d + 0), vinv), vld1q_f32(norm_w + 48 + d + 0));
        float32x4_t x2b = vmulq_f32(vmulq_f32(vld1q_f32(src + 48 + d + 4), vinv), vld1q_f32(norm_w + 48 + d + 4));

        float32x4_t ca = vld1q_f32(ct + d + 0), cb = vld1q_f32(ct + d + 4);
        float32x4_t sa = vld1q_f32(st + d + 0), sb = vld1q_f32(st + d + 4);

        float32x4_t o1a = vfmsq_f32(vmulq_f32(x1a, ca), x2a, sa);
        float32x4_t o1b = vfmsq_f32(vmulq_f32(x1b, cb), x2b, sb);
        float32x4_t o2a = vfmaq_f32(vmulq_f32(x2a, ca), x1a, sa);
        float32x4_t o2b = vfmaq_f32(vmulq_f32(x2b, cb), x1b, sb);

        vst1q_f32(roped + d + 0, o1a);
        vst1q_f32(roped + d + 4, o1b);
        vst1q_f32(roped + 48 + d + 0, o2a);
        vst1q_f32(roped + 48 + d + 4, o2b);

        m0 = vmaxq_f32(m0, vmaxq_f32(vabsq_f32(o1a), vabsq_f32(o2a)));
        m1 = vmaxq_f32(m1, vmaxq_f32(vabsq_f32(o1b), vabsq_f32(o2b)));
    }
    float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float iq = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    *scale_out = sc;

    float32x4_t viq = vdupq_n_f32(iq);
    int8x16_t vmin_q = vdupq_n_s8(-127);
    int8x16_t vmax_q = vdupq_n_s8(127);
    for (int d = 0; d < 96; d += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(roped + d +  0), viq));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(roped + d +  4), viq));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(roped + d +  8), viq));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(roped + d + 12), viq));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
        vst1q_s8(dst8 + d, b);
    }
}

// 4-query x 4-key INT8 SDOT Q@K^T (HD=96):
//   - Only 96 SDOTs (48 cycles vs 128 cycles in FP16!)
//   - ZERO horizontal reductions (each int32x4_t lane is a complete dot product!)
//   - Sequential 384-byte packed K block fits 100% in L1D (38 KB/head at 31.5s!)
static inline void sdpa_qk_4x4_sdot_hd96(
    const int8_t * __restrict q0, const int8_t * __restrict q1,
    const int8_t * __restrict q2, const int8_t * __restrict q3,
    float qs0, float qs1, float qs2, float qs3,
    const int8_t * __restrict kp, const float * __restrict ks4_ptr,
    float scale,
    float * __restrict s0, float * __restrict s1,
    float * __restrict s2, float * __restrict s3
) {
    int32x4_t a0a = vdupq_n_s32(0), a0b = vdupq_n_s32(0);
    int32x4_t a1a = vdupq_n_s32(0), a1b = vdupq_n_s32(0);
    int32x4_t a2a = vdupq_n_s32(0), a2b = vdupq_n_s32(0);
    int32x4_t a3a = vdupq_n_s32(0), a3b = vdupq_n_s32(0);

    for (int d = 0; d < 96; d += 16, kp += 64) {
        int8x16_t vq0 = vld1q_s8(q0 + d);
        int8x16_t vq1 = vld1q_s8(q1 + d);
        int8x16_t vq2 = vld1q_s8(q2 + d);
        int8x16_t vq3 = vld1q_s8(q3 + d);

        int8x16_t k0 = vld1q_s8(kp +  0);
        a0a = vdotq_laneq_s32(a0a, k0, vq0, 0);
        a1a = vdotq_laneq_s32(a1a, k0, vq1, 0);
        a2a = vdotq_laneq_s32(a2a, k0, vq2, 0);
        a3a = vdotq_laneq_s32(a3a, k0, vq3, 0);

        int8x16_t k1 = vld1q_s8(kp + 16);
        a0b = vdotq_laneq_s32(a0b, k1, vq0, 1);
        a1b = vdotq_laneq_s32(a1b, k1, vq1, 1);
        a2b = vdotq_laneq_s32(a2b, k1, vq2, 1);
        a3b = vdotq_laneq_s32(a3b, k1, vq3, 1);

        int8x16_t k2 = vld1q_s8(kp + 32);
        a0a = vdotq_laneq_s32(a0a, k2, vq0, 2);
        a1a = vdotq_laneq_s32(a1a, k2, vq1, 2);
        a2a = vdotq_laneq_s32(a2a, k2, vq2, 2);
        a3a = vdotq_laneq_s32(a3a, k2, vq3, 2);

        int8x16_t k3 = vld1q_s8(kp + 48);
        a0b = vdotq_laneq_s32(a0b, k3, vq0, 3);
        a1b = vdotq_laneq_s32(a1b, k3, vq1, 3);
        a2b = vdotq_laneq_s32(a2b, k3, vq2, 3);
        a3b = vdotq_laneq_s32(a3b, k3, vq3, 3);
    }

    float32x4_t ks = vmulq_n_f32(vld1q_f32(ks4_ptr), scale);
    vst1q_f32(s0, vmulq_f32(vcvtq_f32_s32(vaddq_s32(a0a, a0b)), vmulq_n_f32(ks, qs0)));
    vst1q_f32(s1, vmulq_f32(vcvtq_f32_s32(vaddq_s32(a1a, a1b)), vmulq_n_f32(ks, qs1)));
    vst1q_f32(s2, vmulq_f32(vcvtq_f32_s32(vaddq_s32(a2a, a2b)), vmulq_n_f32(ks, qs2)));
    vst1q_f32(s3, vmulq_f32(vcvtq_f32_s32(vaddq_s32(a3a, a3b)), vmulq_n_f32(ks, qs3)));
}

// 4-query tiled FP16 P@V consuming pre-packed pw[T, 4] directly (24 acc + 2 v + 1 w = 27 regs, 0 spills!)
static inline void sdpa_pv_4x_f16_hd96(
    const float16_t * __restrict pw,
    const float16_t * __restrict vh, int T,
    float * __restrict o0, float * __restrict o1,
    float * __restrict o2, float * __restrict o3
) {
    for (int d0 = 0; d0 < 96; d0 += 48) {
        float16x8_t a00 = vdupq_n_f16(0), a01 = vdupq_n_f16(0), a02 = vdupq_n_f16(0);
        float16x8_t a03 = vdupq_n_f16(0), a04 = vdupq_n_f16(0), a05 = vdupq_n_f16(0);
        float16x8_t a10 = vdupq_n_f16(0), a11 = vdupq_n_f16(0), a12 = vdupq_n_f16(0);
        float16x8_t a13 = vdupq_n_f16(0), a14 = vdupq_n_f16(0), a15 = vdupq_n_f16(0);
        float16x8_t a20 = vdupq_n_f16(0), a21 = vdupq_n_f16(0), a22 = vdupq_n_f16(0);
        float16x8_t a23 = vdupq_n_f16(0), a24 = vdupq_n_f16(0), a25 = vdupq_n_f16(0);
        float16x8_t a30 = vdupq_n_f16(0), a31 = vdupq_n_f16(0), a32 = vdupq_n_f16(0);
        float16x8_t a33 = vdupq_n_f16(0), a34 = vdupq_n_f16(0), a35 = vdupq_n_f16(0);

        const float16_t *vt = vh + d0;
        const float16_t *wp = pw;
        for (int tk = 0; tk < T; ++tk, vt += 96, wp += 4) {
            float16x4_t w = vld1_f16(wp);
            float16x8_t v0 = vld1q_f16(vt +  0);
            float16x8_t v1 = vld1q_f16(vt +  8);
            a00 = vfmaq_lane_f16(a00, v0, w, 0); a01 = vfmaq_lane_f16(a01, v1, w, 0);
            a10 = vfmaq_lane_f16(a10, v0, w, 1); a11 = vfmaq_lane_f16(a11, v1, w, 1);
            a20 = vfmaq_lane_f16(a20, v0, w, 2); a21 = vfmaq_lane_f16(a21, v1, w, 2);
            a30 = vfmaq_lane_f16(a30, v0, w, 3); a31 = vfmaq_lane_f16(a31, v1, w, 3);

            v0 = vld1q_f16(vt + 16);
            v1 = vld1q_f16(vt + 24);
            a02 = vfmaq_lane_f16(a02, v0, w, 0); a03 = vfmaq_lane_f16(a03, v1, w, 0);
            a12 = vfmaq_lane_f16(a12, v0, w, 1); a13 = vfmaq_lane_f16(a13, v1, w, 1);
            a22 = vfmaq_lane_f16(a22, v0, w, 2); a23 = vfmaq_lane_f16(a23, v1, w, 2);
            a32 = vfmaq_lane_f16(a32, v0, w, 3); a33 = vfmaq_lane_f16(a33, v1, w, 3);

            v0 = vld1q_f16(vt + 32);
            v1 = vld1q_f16(vt + 40);
            a04 = vfmaq_lane_f16(a04, v0, w, 0); a05 = vfmaq_lane_f16(a05, v1, w, 0);
            a14 = vfmaq_lane_f16(a14, v0, w, 1); a15 = vfmaq_lane_f16(a15, v1, w, 1);
            a24 = vfmaq_lane_f16(a24, v0, w, 2); a25 = vfmaq_lane_f16(a25, v1, w, 2);
            a34 = vfmaq_lane_f16(a34, v0, w, 3); a35 = vfmaq_lane_f16(a35, v1, w, 3);
        }

        auto store48 = [&](float *dst,
                           float16x8_t x0, float16x8_t x1, float16x8_t x2,
                           float16x8_t x3, float16x8_t x4, float16x8_t x5) {
            vst1q_f32(dst + d0 +  0, vcvt_f32_f16(vget_low_f16(x0)));
            vst1q_f32(dst + d0 +  4, vcvt_f32_f16(vget_high_f16(x0)));
            vst1q_f32(dst + d0 +  8, vcvt_f32_f16(vget_low_f16(x1)));
            vst1q_f32(dst + d0 + 12, vcvt_f32_f16(vget_high_f16(x1)));
            vst1q_f32(dst + d0 + 16, vcvt_f32_f16(vget_low_f16(x2)));
            vst1q_f32(dst + d0 + 20, vcvt_f32_f16(vget_high_f16(x2)));
            vst1q_f32(dst + d0 + 24, vcvt_f32_f16(vget_low_f16(x3)));
            vst1q_f32(dst + d0 + 28, vcvt_f32_f16(vget_high_f16(x3)));
            vst1q_f32(dst + d0 + 32, vcvt_f32_f16(vget_low_f16(x4)));
            vst1q_f32(dst + d0 + 36, vcvt_f32_f16(vget_high_f16(x4)));
            vst1q_f32(dst + d0 + 40, vcvt_f32_f16(vget_low_f16(x5)));
            vst1q_f32(dst + d0 + 44, vcvt_f32_f16(vget_high_f16(x5)));
        };
        store48(o0, a00, a01, a02, a03, a04, a05);
        store48(o1, a10, a11, a12, a13, a14, a15);
        store48(o2, a20, a21, a22, a23, a24, a25);
        store48(o3, a30, a31, a32, a33, a34, a35);
    }
}
#endif

static void run_encoder_self_attention(
    const Model &model,
    const EncoderBlockWeights &blk,
    float *x, int T,
    EncoderScratch &sc,
    EncProfile &prof,
    ThreadPool *pool
) {
    const int D = model.hdr.enc_dim;        // 768
    const int H = model.hdr.enc_heads;      // 8
    const int HD = model.hdr.enc_head_dim;  // 96
    const int half = HD / 2;
    const float eps = model.hdr.rms_norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    double t0 = prof.enabled ? EncProfile::now_ms() : 0.0;
    // 1. Pre-RMSNorm + per-row INT8 quantize once for all 8 heads (enables pure-INT32 8x8 SDOT!)
    if (pool && T >= 24) {
        pool->parallel_for(T, 8, [&](int m0, int m1) {
            neon::rmsnorm_quantize_row(
                x + static_cast<size_t>(m0) * D, blk.norm_att, m1 - m0, D, eps,
                sc.aq.data() + static_cast<size_t>(m0) * D,
                sc.as.data() + m0
            );
        });
    } else {
        neon::rmsnorm_quantize_row(x, blk.norm_att, T, D, eps, sc.aq.data(), sc.as.data());
    }
    double t1 = prof.enabled ? EncProfile::now_ms() : 0.0;
    if (prof.enabled) prof.att_qkv_ms += t1 - t0;

    // 2. FUSED PER-HEAD (Pure-INT32 8x8 QKV + QK-RMSNorm + RoPE + INT8) + 4x4 INT8 SDOT QK^T + FP16 P@V!
    // Each head's packed INT8 K is only 38 KB (fits in 64 KB L1D!) and Q@K^T runs at 614 GOPS SDOT peak!
    double h_prep[8] = {0}, h_qk[8] = {0}, h_sm[8] = {0}, h_pv[8] = {0};
    const int p_head = HD / 8;    // 12 panels per head
    const int p_d    = D / 8;     // 96 panels per Q/K/V block
    const int T_pad  = (T + 3) & ~3;
    const int n_kblks = T_pad / 4;

    auto head_work = [&](int h_begin, int h_end) {
        constexpr int MC_STEP = 32; // exact multiple of 8 (8x8 asm!) AND 4 (4-key SDOT packing!)
        constexpr int MC_MAX = 40;
        alignas(64) float qkv_tile[MC_MAX * 96]; // 15 KB L1D-resident!
        alignas(64) int8_t k4_tmp[4][96];
        alignas(64) uint16_t pw_stack[512 * 4];
        std::vector<uint16_t> pw_heap;
        uint16_t *pw_buf = pw_stack;
        if (T > 512) {
            pw_heap.resize(static_cast<size_t>(T) * 4);
            pw_buf = pw_heap.data();
        }

        for (int h = h_begin; h < h_end; ++h) {
            double tp0 = prof.enabled ? EncProfile::now_ms() : 0.0;
            int8_t   *qh8  = sc.q_h8.data()  + static_cast<size_t>(h) * T * HD;
            float    *qhs  = sc.q_hs.data()  + static_cast<size_t>(h) * T;
            int8_t   *kh8  = sc.k_h8.data()  + static_cast<size_t>(h) * T_pad * HD;
            float    *khs  = sc.k_hs.data()  + static_cast<size_t>(h) * T_pad;
            uint16_t *vh16 = sc.v_h16.data() + static_cast<size_t>(h) * T * HD;

            const int pq0 = 0 * p_d + h * p_head;
            const int pk0 = 1 * p_d + h * p_head;
            const int pv0 = 2 * p_d + h * p_head;

            for (int m0 = 0; m0 < T; ) {
                int rem = T - m0;
                int mc = (rem <= MC_MAX) ? rem : MC_STEP;
                const int8_t *am_q = sc.aq.data() + static_cast<size_t>(m0) * D;
                const float  *am_s = sc.as.data() + m0;

                // Q_h tile -> immediate L1D QK-RMSNorm + RoPE + INT8
                neon::gemm_panels_tile_q8_row(am_q, am_s, blk.att_qkv, pq0, pq0 + p_head, qkv_tile, mc, HD, false);
                for (int r = 0; r < mc; ++r) {
                    int t = m0 + r;
                    gather_qknorm_rope_i8_hd96(
                        qkv_tile + r * HD, blk.att_qn,
                        model.enc_rope_cos.data() + static_cast<size_t>(t) * half,
                        model.enc_rope_sin.data() + static_cast<size_t>(t) * half,
                        qh8 + static_cast<size_t>(t) * HD, qhs + t, eps
                    );
                }

                // K_h tile -> immediate L1D QK-RMSNorm + RoPE + 4-key packed INT8 SDOT blocks
                neon::gemm_panels_tile_q8_row(am_q, am_s, blk.att_qkv, pk0, pk0 + p_head, qkv_tile, mc, HD, false);
                for (int r = 0; r < mc; r += 4) {
                    int nv = std::min(4, mc - r);
                    int b = (m0 + r) / 4;
                    for (int k = 0; k < nv; ++k) {
                        int t = m0 + r + k;
                        gather_qknorm_rope_i8_hd96(
                            qkv_tile + (r + k) * HD, blk.att_kn,
                            model.enc_rope_cos.data() + static_cast<size_t>(t) * half,
                            model.enc_rope_sin.data() + static_cast<size_t>(t) * half,
                            k4_tmp[k], khs + b * 4 + k, eps
                        );
                    }
                    for (int k = nv; k < 4; ++k) {
                        std::memset(k4_tmp[k], 0, 96);
                        khs[b * 4 + k] = 0.0f;
                    }
                    int8_t *dst_blk = kh8 + static_cast<size_t>(b) * 4 * HD;
                    for (int d = 0; d < 96; d += 4) {
                        int8_t *dp = dst_blk + d * 4;
                        std::memcpy(dp +  0, k4_tmp[0] + d, 4);
                        std::memcpy(dp +  4, k4_tmp[1] + d, 4);
                        std::memcpy(dp +  8, k4_tmp[2] + d, 4);
                        std::memcpy(dp + 12, k4_tmp[3] + d, 4);
                    }
                }

                // V_h tile -> immediate L1D FP32 -> FP16
                neon::gemm_panels_tile_q8_row(am_q, am_s, blk.att_qkv, pv0, pv0 + p_head, qkv_tile, mc, HD, false);
                neon::f32_to_f16(qkv_tile, vh16 + static_cast<size_t>(m0) * HD, static_cast<size_t>(mc) * HD);

                m0 += mc;
            }
            if (prof.enabled) h_prep[h] += EncProfile::now_ms() - tp0;

            const float16_t *vf = reinterpret_cast<const float16_t *>(vh16);
            float *s_base = sc.scores_buf.data() + static_cast<size_t>(h) * 4 * T_pad;

            int tq = 0;
            for (; tq + 3 < T; tq += 4) {
                double tq0 = prof.enabled ? EncProfile::now_ms() : 0.0;
                float *s0 = s_base + 0 * T_pad;
                float *s1 = s_base + 1 * T_pad;
                float *s2 = s_base + 2 * T_pad;
                float *s3 = s_base + 3 * T_pad;

                const int8_t *q0 = qh8 + static_cast<size_t>(tq + 0) * HD;
                const int8_t *q1 = qh8 + static_cast<size_t>(tq + 1) * HD;
                const int8_t *q2 = qh8 + static_cast<size_t>(tq + 2) * HD;
                const int8_t *q3 = qh8 + static_cast<size_t>(tq + 3) * HD;
                float qs0 = qhs[tq + 0], qs1 = qhs[tq + 1], qs2 = qhs[tq + 2], qs3 = qhs[tq + 3];

                for (int b = 0; b < n_kblks; ++b) {
                    sdpa_qk_4x4_sdot_hd96(
                        q0, q1, q2, q3, qs0, qs1, qs2, qs3,
                        kh8 + static_cast<size_t>(b) * 384, khs + b * 4,
                        scale, s0 + b * 4, s1 + b * 4, s2 + b * 4, s3 + b * 4
                    );
                }
                double tq1 = prof.enabled ? EncProfile::now_ms() : 0.0;

                neon::softmax_4x_pack_f16(s0, s1, s2, s3, T, pw_buf);
                double tq2 = prof.enabled ? EncProfile::now_ms() : 0.0;

                sdpa_pv_4x_f16_hd96(
                    reinterpret_cast<const float16_t *>(pw_buf), vf, T,
                    sc.attn_out.data() + static_cast<size_t>(tq + 0) * D + h * HD,
                    sc.attn_out.data() + static_cast<size_t>(tq + 1) * D + h * HD,
                    sc.attn_out.data() + static_cast<size_t>(tq + 2) * D + h * HD,
                    sc.attn_out.data() + static_cast<size_t>(tq + 3) * D + h * HD
                );
                if (prof.enabled) {
                    double tq3 = EncProfile::now_ms();
                    h_qk[h] += tq1 - tq0;
                    h_sm[h] += tq2 - tq1;
                    h_pv[h] += tq3 - tq2;
                }
            }

            // Tail queries (T % 4)
            for (; tq < T; ++tq) {
                float *s0 = s_base;
                const int8_t *q0 = qh8 + static_cast<size_t>(tq) * HD;
                float qsc = qhs[tq] * scale;
                for (int b = 0; b < n_kblks; ++b) {
                    const int8_t *kp = kh8 + static_cast<size_t>(b) * 384;
                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                    for (int d = 0; d < 96; d += 16, kp += 64) {
                        int8x16_t vq = vld1q_s8(q0 + d);
                        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp +  0), vq, 0);
                        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp + 16), vq, 1);
                        a0 = vdotq_laneq_s32(a0, vld1q_s8(kp + 32), vq, 2);
                        a1 = vdotq_laneq_s32(a1, vld1q_s8(kp + 48), vq, 3);
                    }
                    vst1q_f32(s0 + b * 4, vmulq_f32(vcvtq_f32_s32(vaddq_s32(a0, a1)), vmulq_n_f32(vld1q_f32(khs + b * 4), qsc)));
                }
                neon::softmax_inplace_f32(s0, T);
                float *o0 = sc.attn_out.data() + static_cast<size_t>(tq) * D + h * HD;
                std::memset(o0, 0, HD * sizeof(float));
                for (int tk = 0; tk < T; ++tk) {
                    if (s0[tk] < 1e-6f) continue;
                    neon::axpy_f32_f16(o0, vh16 + static_cast<size_t>(tk) * HD, s0[tk], HD);
                }
            }
        }
    };

    if (pool && pool->num_threads() > 1) {
        pool->parallel_for(H, 1, head_work);
    } else {
        head_work(0, H);
    }
    double t2 = prof.enabled ? EncProfile::now_ms() : 0.0;
    if (prof.enabled) {
        prof.att_sdpa_ms += t2 - t1;
        double nt = static_cast<double>(pool ? std::min(pool->num_threads(), H) : 1);
        for (int h = 0; h < H; ++h) {
            prof.sdpa_prep_ms += h_prep[h] / nt;
            prof.sdpa_qk_ms   += h_qk[h] / nt;
            prof.sdpa_sm_ms   += h_sm[h] / nt;
            prof.sdpa_pv_ms   += h_pv[h] / nt;
        }
    }

    // 3. Per-row quantize attn_out + pure-INT32 8x8 output projection accumulated directly into residual x!
    if (pool && T >= 24) {
        pool->parallel_for(T, 8, [&](int m0, int m1) {
            neon::quantize_row(
                sc.attn_out.data() + static_cast<size_t>(m0) * D, m1 - m0, D,
                sc.aq.data() + static_cast<size_t>(m0) * D,
                sc.as.data() + m0
            );
        });
    } else {
        neon::quantize_row(sc.attn_out.data(), T, D, sc.aq.data(), sc.as.data());
    }
    neon::gemm_q8_row(sc.aq.data(), sc.as.data(), blk.att_out, x, T, D, true, pool);
    if (prof.enabled) prof.att_out_ms += EncProfile::now_ms() - t2;
}

static void run_encoder_ffn(
    const float *norm_w, const WeightQ8 &w_gu, const WeightQ8 &w_down,
    float *x, int T, int D, int H_ff, float eps,
    EncoderScratch &sc,
    EncProfile &prof,
    ThreadPool *pool
) {
    double t0 = prof.enabled ? EncProfile::now_ms() : 0.0;
    if (pool && T >= 24) {
        pool->parallel_for(T, 8, [&](int m0, int m1) {
            neon::rmsnorm_quantize_row(
                x + static_cast<size_t>(m0) * D, norm_w, m1 - m0, D, eps,
                sc.aq.data() + static_cast<size_t>(m0) * D,
                sc.as.data() + m0
            );
        });
    } else {
        neon::rmsnorm_quantize_row(x, norm_w, T, D, eps, sc.aq.data(), sc.as.data());
    }
    double t1 = prof.enabled ? EncProfile::now_ms() : 0.0;

    // L1D-resident pure-INT32 8x8 Gate+Up GEMM -> SwiGLU -> K=128 quantization for ffn_down!
    neon::fused_ffn_gu_swiglu_row_to_k128(
        sc.aq.data(), sc.as.data(), w_gu, T, H_ff,
        sc.aq2.data(), sc.as2.data(), pool
    );
    double t2 = prof.enabled ? EncProfile::now_ms() : 0.0;

    neon::gemm_q8_8x4(sc.aq2.data(), sc.as2.data(), w_down, x, T, D, true, pool);
    if (prof.enabled) {
        double t3 = EncProfile::now_ms();
        prof.ffn_norm_ms += t1 - t0;
        prof.ffn_gu_ms += t2 - t1;
        prof.ffn_down_ms += t3 - t2;
    }
}

static void run_encoder_conv(
    const EncoderBlockWeights &blk,
    float *x, int T, int D, float eps,
    EncoderScratch &sc,
    EncProfile &prof,
    ThreadPool *pool
) {
    double t0 = prof.enabled ? EncProfile::now_ms() : 0.0;
    if (pool && T >= 24) {
        pool->parallel_for(T, 8, [&](int m0, int m1) {
            neon::rmsnorm_quantize_row(
                x + static_cast<size_t>(m0) * D, blk.norm_conv, m1 - m0, D, eps,
                sc.aq.data() + static_cast<size_t>(m0) * D,
                sc.as.data() + m0
            );
        });
    } else {
        neon::rmsnorm_quantize_row(x, blk.norm_conv, T, D, eps, sc.aq.data(), sc.as.data());
    }

    // L1D-resident pure-INT32 8x8 conv_pw1 GEMM + GLU!
    neon::fused_conv_pw1_glu_row(sc.aq.data(), sc.as.data(), blk.conv_pw1, T, D, sc.conv_glu.data(), pool);
    double t1 = prof.enabled ? EncProfile::now_ms() : 0.0;

    neon::dwconv1d_k9_silu_quantize_row(
        sc.conv_glu.data(), blk.conv_dw_w, blk.conv_dw_b,
        T, D, sc.aq.data(), sc.as.data(), pool
    );
    double t2 = prof.enabled ? EncProfile::now_ms() : 0.0;

    neon::gemm_q8_row(sc.aq.data(), sc.as.data(), blk.conv_pw2, x, T, D, true, pool);
    if (prof.enabled) {
        double t3 = EncProfile::now_ms();
        prof.conv_pw1_ms += t1 - t0;
        prof.conv_dw_ms += t2 - t1;
        prof.conv_pw2_ms += t3 - t2;
    }
}

void run_encoder(
    const Model &model,
    const float *mel, int T_mel,
    bool capture_align,
    EncoderScratch &sc,
    EncoderOutput &out,
    ThreadPool *pool
) {
    const int D = model.hdr.enc_dim;
    const int H_ff = model.hdr.enc_ffn_dim;
    const float eps = model.hdr.rms_norm_eps;

    EncProfile prof;
    const char *env_prof = std::getenv("CT2N_PROFILE");
    prof.enabled = (env_prof && env_prof[0] != '\0' && env_prof[0] != '0');

    double t_sub0 = prof.enabled ? EncProfile::now_ms() : 0.0;
    int T = run_subsampler(model, mel, T_mel, sc, out.last_hidden, pool);
    if (prof.enabled) prof.sub_ms = EncProfile::now_ms() - t_sub0;
    out.T_enc = T;

    const int max_k = std::max(H_ff, D);
    const int T_pad = (T + 3) & ~3;
    sc.aq.resize(static_cast<size_t>(T) * max_k);
    sc.as.resize(static_cast<size_t>(T) * (max_k / kActGroup));
    sc.aq2.resize(static_cast<size_t>(T) * H_ff);
    sc.as2.resize(static_cast<size_t>(T) * (H_ff / kActGroup));
    sc.q_h8.resize(static_cast<size_t>(T) * D);
    sc.q_hs.resize(static_cast<size_t>(model.hdr.enc_heads) * T);
    sc.k_h8.resize(static_cast<size_t>(T_pad) * D);
    sc.k_hs.resize(static_cast<size_t>(model.hdr.enc_heads) * T_pad);
    sc.v_h16.resize(static_cast<size_t>(T) * D);
    sc.scores_buf.resize(static_cast<size_t>(model.hdr.enc_heads) * 4 * T_pad);
    sc.attn_out.resize(static_cast<size_t>(T) * D);
    sc.conv_glu.resize(static_cast<size_t>(T) * D);

    float *x = out.last_hidden.data();
    for (int l = 0; l < model.hdr.enc_layers; ++l) {
        const auto &blk = model.enc_blocks[l];
        run_encoder_ffn(blk.norm_ff1, blk.ff1_gu, blk.ff1_down, x, T, D, H_ff, eps, sc, prof, pool);
        run_encoder_self_attention(model, blk, x, T, sc, prof, pool);
        run_encoder_conv(blk, x, T, D, eps, sc, prof, pool);
        run_encoder_ffn(blk.norm_ff2, blk.ff2_gu, blk.ff2_down, x, T, D, H_ff, eps, sc, prof, pool);

        if (capture_align && l == model.hdr.align_ctc_layer) {
            out.hidden_l8 = out.last_hidden;
        }
        if (capture_align && l == model.hdr.align_bh_layer) {
            out.hidden_l18 = out.last_hidden;
        }
    }

    double t_fn0 = prof.enabled ? EncProfile::now_ms() : 0.0;
    if (pool && T >= 24) {
        pool->parallel_for(T, 8, [&](int m0, int m1) {
            neon::rmsnorm_f32(
                x + static_cast<size_t>(m0) * D, model.enc_final_norm,
                x + static_cast<size_t>(m0) * D, m1 - m0, D, eps
            );
        });
    } else {
        neon::rmsnorm_f32(x, model.enc_final_norm, x, T, D, eps);
    }
    if (prof.enabled) {
        prof.final_norm_ms = EncProfile::now_ms() - t_fn0;
        double total = prof.sub_ms + prof.ffn_norm_ms + prof.ffn_gu_ms + prof.ffn_down_ms
                     + prof.att_qkv_ms + prof.att_sdpa_ms + prof.att_out_ms
                     + prof.conv_pw1_ms + prof.conv_dw_ms + prof.conv_pw2_ms + prof.final_norm_ms;
        std::fprintf(
            stderr,
            "[ct2n-enc T=%d] total=%.1fms | sub=%.1f ffn(norm=%.1f gu=%.1f dn=%.1f) "
            "att(qkv=%.1f sdpa=%.1f[p=%.1f qk=%.1f sm=%.1f pv=%.1f] o=%.1f) conv(pw1=%.1f dw=%.1f pw2=%.1f) fn=%.1f\n",
            T, total, prof.sub_ms, prof.ffn_norm_ms, prof.ffn_gu_ms, prof.ffn_down_ms,
            prof.att_qkv_ms, prof.att_sdpa_ms, prof.sdpa_prep_ms, prof.sdpa_qk_ms, prof.sdpa_sm_ms, prof.sdpa_pv_ms,
            prof.att_out_ms, prof.conv_pw1_ms, prof.conv_dw_ms, prof.conv_pw2_ms, prof.final_norm_ms
        );
    }
}

} // namespace ct2n
