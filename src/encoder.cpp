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

// Register-resident 3x3 stride-2 pad-1 depthwise Conv2d for ONE output time row `to`:
// reads 3 input time rows (r0, r1, r2; any may be nullptr at sequence boundaries)
// and writes [F_out, C] in a single store per 16 channels!
static inline void dwconv2d_row_3x3_s2_p1(
    const float *r0, const float *r1, const float *r2,
    int F_in, int C,
    const float *w_9c, const float *bias,
    float *out_row, int F_out
) {
    const float *rows[3] = {r0, r1, r2};
    for (int fo = 0; fo < F_out; ++fo) {
        const float *srcs[9];
        const float *wks[9];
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
        float *dst = out_row + static_cast<size_t>(fo) * C;
#if defined(__aarch64__) || defined(__arm64__)
        for (int c = 0; c < C; c += 16) {
            float32x4_t a0 = vld1q_f32(bias + c + 0);
            float32x4_t a1 = vld1q_f32(bias + c + 4);
            float32x4_t a2 = vld1q_f32(bias + c + 8);
            float32x4_t a3 = vld1q_f32(bias + c + 12);
            for (int vi = 0; vi < n_valid; ++vi) {
                const float *s = srcs[vi] + c;
                const float *w = wks[vi] + c;
                a0 = vfmaq_f32(a0, vld1q_f32(s + 0),  vld1q_f32(w + 0));
                a1 = vfmaq_f32(a1, vld1q_f32(s + 4),  vld1q_f32(w + 4));
                a2 = vfmaq_f32(a2, vld1q_f32(s + 8),  vld1q_f32(w + 8));
                a3 = vfmaq_f32(a3, vld1q_f32(s + 12), vld1q_f32(w + 12));
            }
            vst1q_f32(dst + c + 0,  a0);
            vst1q_f32(dst + c + 4,  a1);
            vst1q_f32(dst + c + 8,  a2);
            vst1q_f32(dst + c + 12, a3);
        }
#else
        std::memcpy(dst, bias, static_cast<size_t>(C) * sizeof(float));
        for (int vi = 0; vi < n_valid; ++vi) {
            for (int c = 0; c < C; ++c) dst[c] += srcs[vi][c] * wks[vi][c];
        }
#endif
    }
}

// L2-resident fused streaming subsampler!
// Eliminates ~400 MB of DRAM traffic (103 MB sub_a + 26 MB sub_b + 26 MB sub_a2 + 12 barriers)
// by keeping 3-row sliding ring buffers per thread (192 KB t1 + 96 KB t2 = 288 KB < 512 KB L2!)
// and streaming conv0 -> dw1 -> pw1 -> dw2 -> pw2 -> transpose+quantize in ONE parallel_for!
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

    // Pre-transpose 3x3 kernels [C, 9] -> [9, C] once (9 KB each, L1D-hot!)
    alignas(64) float w0_9c[9 * 256];
    alignas(64) float w2_9c[9 * 256];
    alignas(64) float w5_9c[9 * 256];
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < 9; ++k) {
            w0_9c[k * C + c] = model.sub.conv0_w[c * 9 + k];
            w2_9c[k * C + c] = model.sub.conv2_w[c * 9 + k];
            w5_9c[k * C + c] = model.sub.conv5_w[c * 9 + k];
        }
    }

    sc.aq.resize(static_cast<size_t>(T3) * D_flat);
    sc.as.resize(static_cast<size_t>(T3) * (D_flat / kActGroup));

    auto stream_work = [&](int t3_begin, int t3_end) {
        // Per-thread L2-resident ring buffers: 192 KB (t1) + 96 KB (t2) + ~72 KB L1D scratch = 360 KB < 512 KB L2!
        std::vector<float> t1_ring(static_cast<size_t>(3) * F1 * C);
        std::vector<float> t2_ring(static_cast<size_t>(3) * F2 * C);
        int t1_id[3] = {-2, -2, -2};
        int t2_id[3] = {-2, -2, -2};

        alignas(64) float dw1_buf[32 * 256];
        alignas(64) int8_t q1_buf[32 * 256];
        alignas(64) float s1_buf[32 * 2];

        alignas(64) float dw2_buf[16 * 256];
        alignas(64) int8_t q2_buf[16 * 256];
        alignas(64) float s2_buf[16 * 2];
        alignas(64) float pw2_buf[16 * 256];
        alignas(64) float row_flat[4096];

        auto get_t1 = [&](int t1) -> const float * {
            if (t1 < 0 || t1 >= T1) return nullptr;
            int slot = t1 % 3;
            float *dst_row = t1_ring.data() + static_cast<size_t>(slot) * F1 * C;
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
                float *dst = dst_row + static_cast<size_t>(fo) * C;
#if defined(__aarch64__) || defined(__arm64__)
                for (int c = 0; c < C; c += 16) {
                    float32x4_t a0 = vld1q_f32(model.sub.conv0_b + c + 0);
                    float32x4_t a1 = vld1q_f32(model.sub.conv0_b + c + 4);
                    float32x4_t a2 = vld1q_f32(model.sub.conv0_b + c + 8);
                    float32x4_t a3 = vld1q_f32(model.sub.conv0_b + c + 12);
                    for (int vi = 0; vi < n_valid; ++vi) {
                        float32x4_t vv = vdupq_n_f32(vals[vi]);
                        const float *wk = w0_9c + taps[vi] * C + c;
                        a0 = vfmaq_f32(a0, vld1q_f32(wk + 0), vv);
                        a1 = vfmaq_f32(a1, vld1q_f32(wk + 4), vv);
                        a2 = vfmaq_f32(a2, vld1q_f32(wk + 8), vv);
                        a3 = vfmaq_f32(a3, vld1q_f32(wk + 12), vv);
                    }
                    vst1q_f32(dst + c + 0, a0);
                    vst1q_f32(dst + c + 4, a1);
                    vst1q_f32(dst + c + 8, a2);
                    vst1q_f32(dst + c + 12, a3);
                }
#else
                std::memcpy(dst, model.sub.conv0_b, static_cast<size_t>(C) * sizeof(float));
                for (int vi = 0; vi < n_valid; ++vi) {
                    neon::axpy_f32_f32(dst, w0_9c + taps[vi] * C, vals[vi], C);
                }
#endif
                neon::silu_inplace_f32(dst, static_cast<size_t>(C));
            }
            t1_id[slot] = t1;
            return dst_row;
        };

        auto get_t2 = [&](int t2) -> const float * {
            if (t2 < 0 || t2 >= T2) return nullptr;
            int slot = t2 % 3;
            float *dst_row = t2_ring.data() + static_cast<size_t>(slot) * F2 * C;
            if (t2_id[slot] == t2) return dst_row;

            // Fetch 3 consecutive t1 rows (distinct mod-3 slots -> zero eviction!)
            const float *r0 = get_t1(t2 * 2 - 1);
            const float *r1 = get_t1(t2 * 2 + 0);
            const float *r2 = get_t1(t2 * 2 + 1);
            dwconv2d_row_3x3_s2_p1(r0, r1, r2, F1, C, w2_9c, model.sub.conv2_b, dw1_buf, F2);
            neon::quantize_k128(dw1_buf, F2, C, q1_buf, s1_buf);
            neon::gemm_q8_8x4(q1_buf, s1_buf, model.sub.conv3, dst_row, F2, C, false, nullptr);
            neon::silu_inplace_f32(dst_row, static_cast<size_t>(F2) * C);
            t2_id[slot] = t2;
            return dst_row;
        };

        for (int t3 = t3_begin; t3 < t3_end; ++t3) {
            const float *r0 = get_t2(t3 * 2 - 1);
            const float *r1 = get_t2(t3 * 2 + 0);
            const float *r2 = get_t2(t3 * 2 + 1);
            dwconv2d_row_3x3_s2_p1(r0, r1, r2, F2, C, w5_9c, model.sub.conv5_b, dw2_buf, F3);
            neon::quantize_k128(dw2_buf, F3, C, q2_buf, s2_buf);
            neon::gemm_q8_8x4(q2_buf, s2_buf, model.sub.conv6, pw2_buf, F3, C, false, nullptr);
            neon::silu_inplace_f32(pw2_buf, static_cast<size_t>(F3) * C);

            for (int f = 0; f < F3; ++f) {
                const float *sf = pw2_buf + f * C;
                for (int c = 0; c < C; ++c) {
                    row_flat[c * F3 + f] = sf[c];
                }
            }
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
// Fused gather + RMSNorm + half-split RoPE + f32->f16 for a single head row (HD=96).
static inline void gather_qknorm_rope_f16_hd96(
    const float * __restrict src, const float * __restrict norm_w,
    const float * __restrict ct, const float * __restrict st,
    uint16_t * __restrict dst16, float eps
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

        vst1q_u16(dst16 + d, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(o1a), vcvt_f16_f32(o1b))));
        vst1q_u16(dst16 + 48 + d, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(o2a), vcvt_f16_f32(o2b))));
    }
}

static inline float hsum_f16x8(float16x8_t v) {
    float32x4_t lo = vcvt_f32_f16(vget_low_f16(v));
    float32x4_t hi = vcvt_f32_f16(vget_high_f16(v));
    return vaddvq_f32(vaddq_f32(lo, hi));
}

// Exact FP32 horizontal reduction of 4 FP16 accumulators -> 1 float32x4_t (matches hsum_f16x8 precision!)
static inline float32x4_t hsum4_f16x8(
    float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3, float scale
) {
    float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
    float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
    float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
    float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
    float32x4_t p01 = vpaddq_f32(f0, f1);
    float32x4_t p23 = vpaddq_f32(f2, f3);
    return vmulq_n_f32(vpaddq_f32(p01, p23), scale);
}

// 4-query x 4-key FP16 tiled Q@K^T (HD=96): 16 vfmaq_f16 per 8 loads + pairwise vpaddq_f16 epilogue!
static inline void sdpa_qk_4x4_f16_hd96(
    const float16_t * __restrict q0, const float16_t * __restrict q1,
    const float16_t * __restrict q2, const float16_t * __restrict q3,
    const float16_t * __restrict k0, const float16_t * __restrict k1,
    const float16_t * __restrict k2, const float16_t * __restrict k3,
    float scale,
    float * __restrict s0, float * __restrict s1,
    float * __restrict s2, float * __restrict s3
) {
    float16x8_t a00 = vdupq_n_f16(0), a01 = vdupq_n_f16(0), a02 = vdupq_n_f16(0), a03 = vdupq_n_f16(0);
    float16x8_t a10 = vdupq_n_f16(0), a11 = vdupq_n_f16(0), a12 = vdupq_n_f16(0), a13 = vdupq_n_f16(0);
    float16x8_t a20 = vdupq_n_f16(0), a21 = vdupq_n_f16(0), a22 = vdupq_n_f16(0), a23 = vdupq_n_f16(0);
    float16x8_t a30 = vdupq_n_f16(0), a31 = vdupq_n_f16(0), a32 = vdupq_n_f16(0), a33 = vdupq_n_f16(0);

    for (int d = 0; d < 96; d += 8) {
        float16x8_t vq0 = vld1q_f16(q0 + d);
        float16x8_t vq1 = vld1q_f16(q1 + d);
        float16x8_t vq2 = vld1q_f16(q2 + d);
        float16x8_t vq3 = vld1q_f16(q3 + d);

        float16x8_t vk0 = vld1q_f16(k0 + d);
        a00 = vfmaq_f16(a00, vq0, vk0); a10 = vfmaq_f16(a10, vq1, vk0);
        a20 = vfmaq_f16(a20, vq2, vk0); a30 = vfmaq_f16(a30, vq3, vk0);

        float16x8_t vk1 = vld1q_f16(k1 + d);
        a01 = vfmaq_f16(a01, vq0, vk1); a11 = vfmaq_f16(a11, vq1, vk1);
        a21 = vfmaq_f16(a21, vq2, vk1); a31 = vfmaq_f16(a31, vq3, vk1);

        float16x8_t vk2 = vld1q_f16(k2 + d);
        a02 = vfmaq_f16(a02, vq0, vk2); a12 = vfmaq_f16(a12, vq1, vk2);
        a22 = vfmaq_f16(a22, vq2, vk2); a32 = vfmaq_f16(a32, vq3, vk2);

        float16x8_t vk3 = vld1q_f16(k3 + d);
        a03 = vfmaq_f16(a03, vq0, vk3); a13 = vfmaq_f16(a13, vq1, vk3);
        a23 = vfmaq_f16(a23, vq2, vk3); a33 = vfmaq_f16(a33, vq3, vk3);
    }

    vst1q_f32(s0, hsum4_f16x8(a00, a01, a02, a03, scale));
    vst1q_f32(s1, hsum4_f16x8(a10, a11, a12, a13, scale));
    vst1q_f32(s2, hsum4_f16x8(a20, a21, a22, a23, scale));
    vst1q_f32(s3, hsum4_f16x8(a30, a31, a32, a33, scale));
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
    // 1. Pre-RMSNorm + quantize once for all 8 heads
    if (pool && T >= 24) {
        pool->parallel_for(T, 8, [&](int m0, int m1) {
            neon::rmsnorm_quantize_k128(
                x + static_cast<size_t>(m0) * D, blk.norm_att, m1 - m0, D, eps,
                sc.aq.data() + static_cast<size_t>(m0) * D,
                sc.as.data() + static_cast<size_t>(m0) * (D / kActGroup)
            );
        });
    } else {
        neon::rmsnorm_quantize_k128(x, blk.norm_att, T, D, eps, sc.aq.data(), sc.as.data());
    }
    double t1 = prof.enabled ? EncProfile::now_ms() : 0.0;
    if (prof.enabled) prof.att_qkv_ms += t1 - t0;

    // 2. FUSED PER-HEAD (QKV GEMM + QK-RMSNorm + RoPE + FP16) + 4x4 Tiled FP16 SDPA!
    // Eliminates the 3.63 MB sc.qkv DRAM write + 8x 9KB-stride cache-thrashing reads + 1 barrier/layer,
    // keeping each head's Q/K/V FP16 buffers (~227 KB) 100% hot in that core's 512 KB L2 cache!
    double h_prep[8] = {0}, h_qk[8] = {0}, h_sm[8] = {0}, h_pv[8] = {0};
    const int p_head = HD / 8;    // 12 panels per head
    const int p_d    = D / 8;     // 96 panels per Q/K/V block
    const int n_groups_in = D / kActGroup;

    auto head_work = [&](int h_begin, int h_end) {
        constexpr int MC_STEP = 30;
        constexpr int MC_MAX = 40;
        alignas(64) float qkv_tile[MC_MAX * 96]; // 15 KB L1D-resident!
        alignas(64) uint16_t pw_stack[512 * 4];
        std::vector<uint16_t> pw_heap;
        uint16_t *pw_buf = pw_stack;
        if (T > 512) {
            pw_heap.resize(static_cast<size_t>(T) * 4);
            pw_buf = pw_heap.data();
        }

        for (int h = h_begin; h < h_end; ++h) {
            double tp0 = prof.enabled ? EncProfile::now_ms() : 0.0;
            uint16_t *qh16 = sc.q_h16.data() + static_cast<size_t>(h) * T * HD;
            uint16_t *kh16 = sc.k_h16.data() + static_cast<size_t>(h) * T * HD;
            uint16_t *vh16 = sc.v_h16.data() + static_cast<size_t>(h) * T * HD;

            const int pq0 = 0 * p_d + h * p_head;
            const int pk0 = 1 * p_d + h * p_head;
            const int pv0 = 2 * p_d + h * p_head;

            for (int m0 = 0; m0 < T; ) {
                int rem = T - m0;
                int mc = (rem <= MC_MAX) ? rem : MC_STEP;
                const int8_t *am_q = sc.aq.data() + static_cast<size_t>(m0) * D;
                const float  *am_s = sc.as.data() + static_cast<size_t>(m0) * n_groups_in;

                // Q_h tile -> immediate L1D QK-RMSNorm + RoPE + FP16
                neon::gemm_panels_tile_q8_8x4(am_q, am_s, blk.att_qkv, pq0, pq0 + p_head, qkv_tile, mc, HD, false);
                for (int r = 0; r < mc; ++r) {
                    int t = m0 + r;
                    gather_qknorm_rope_f16_hd96(
                        qkv_tile + r * HD, blk.att_qn,
                        model.enc_rope_cos.data() + static_cast<size_t>(t) * half,
                        model.enc_rope_sin.data() + static_cast<size_t>(t) * half,
                        qh16 + static_cast<size_t>(t) * HD, eps
                    );
                }

                // K_h tile -> immediate L1D QK-RMSNorm + RoPE + FP16
                neon::gemm_panels_tile_q8_8x4(am_q, am_s, blk.att_qkv, pk0, pk0 + p_head, qkv_tile, mc, HD, false);
                for (int r = 0; r < mc; ++r) {
                    int t = m0 + r;
                    gather_qknorm_rope_f16_hd96(
                        qkv_tile + r * HD, blk.att_kn,
                        model.enc_rope_cos.data() + static_cast<size_t>(t) * half,
                        model.enc_rope_sin.data() + static_cast<size_t>(t) * half,
                        kh16 + static_cast<size_t>(t) * HD, eps
                    );
                }

                // V_h tile -> immediate L1D FP32 -> FP16
                neon::gemm_panels_tile_q8_8x4(am_q, am_s, blk.att_qkv, pv0, pv0 + p_head, qkv_tile, mc, HD, false);
                neon::f32_to_f16(qkv_tile, vh16 + static_cast<size_t>(m0) * HD, static_cast<size_t>(mc) * HD);

                m0 += mc;
            }
            if (prof.enabled) h_prep[h] += EncProfile::now_ms() - tp0;

            const float16_t *qf = reinterpret_cast<const float16_t *>(qh16);
            const float16_t *kf = reinterpret_cast<const float16_t *>(kh16);
            const float16_t *vf = reinterpret_cast<const float16_t *>(vh16);
            float *s_base = sc.scores_buf.data() + static_cast<size_t>(h) * 4 * T;

            int tq = 0;
            for (; tq + 3 < T; tq += 4) {
                double tq0 = prof.enabled ? EncProfile::now_ms() : 0.0;
                float *s0 = s_base + 0 * T;
                float *s1 = s_base + 1 * T;
                float *s2 = s_base + 2 * T;
                float *s3 = s_base + 3 * T;

                const float16_t *q0 = qf + static_cast<size_t>(tq + 0) * HD;
                const float16_t *q1 = qf + static_cast<size_t>(tq + 1) * HD;
                const float16_t *q2 = qf + static_cast<size_t>(tq + 2) * HD;
                const float16_t *q3 = qf + static_cast<size_t>(tq + 3) * HD;

                int tk = 0;
                for (; tk + 3 < T; tk += 4) {
                    sdpa_qk_4x4_f16_hd96(
                        q0, q1, q2, q3,
                        kf + static_cast<size_t>(tk + 0) * HD,
                        kf + static_cast<size_t>(tk + 1) * HD,
                        kf + static_cast<size_t>(tk + 2) * HD,
                        kf + static_cast<size_t>(tk + 3) * HD,
                        scale, s0 + tk, s1 + tk, s2 + tk, s3 + tk
                    );
                }
                for (; tk < T; ++tk) {
                    const float16_t *kt = kf + static_cast<size_t>(tk) * HD;
                    float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
                    for (int d = 0; d < 96; d += 8) {
                        float16x8_t vk = vld1q_f16(kt + d);
                        a0 = vfmaq_f16(a0, vld1q_f16(q0 + d), vk);
                        a1 = vfmaq_f16(a1, vld1q_f16(q1 + d), vk);
                        a2 = vfmaq_f16(a2, vld1q_f16(q2 + d), vk);
                        a3 = vfmaq_f16(a3, vld1q_f16(q3 + d), vk);
                    }
                    s0[tk] = hsum_f16x8(a0) * scale;
                    s1[tk] = hsum_f16x8(a1) * scale;
                    s2[tk] = hsum_f16x8(a2) * scale;
                    s3[tk] = hsum_f16x8(a3) * scale;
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
                const float16_t *q0 = qf + static_cast<size_t>(tq) * HD;
                for (int tk = 0; tk < T; ++tk) {
                    const float16_t *kt = kf + static_cast<size_t>(tk) * HD;
                    float16x8_t a0 = vdupq_n_f16(0);
                    for (int d = 0; d < 96; d += 8) a0 = vfmaq_f16(a0, vld1q_f16(q0 + d), vld1q_f16(kt + d));
                    s0[tk] = hsum_f16x8(a0) * scale;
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

    // 3. Quantize attn_out + output projection accumulated directly into residual x!
    if (pool && T >= 24) {
        pool->parallel_for(T, 8, [&](int m0, int m1) {
            neon::quantize_k128(
                sc.attn_out.data() + static_cast<size_t>(m0) * D, m1 - m0, D,
                sc.aq.data() + static_cast<size_t>(m0) * D,
                sc.as.data() + static_cast<size_t>(m0) * (D / kActGroup)
            );
        });
    } else {
        neon::quantize_k128(sc.attn_out.data(), T, D, sc.aq.data(), sc.as.data());
    }
    neon::gemm_q8_8x4(sc.aq.data(), sc.as.data(), blk.att_out, x, T, D, true, pool);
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
            neon::rmsnorm_quantize_k128(
                x + static_cast<size_t>(m0) * D, norm_w, m1 - m0, D, eps,
                sc.aq.data() + static_cast<size_t>(m0) * D,
                sc.as.data() + static_cast<size_t>(m0) * (D / kActGroup)
            );
        });
    } else {
        neon::rmsnorm_quantize_k128(x, norm_w, T, D, eps, sc.aq.data(), sc.as.data());
    }
    double t1 = prof.enabled ? EncProfile::now_ms() : 0.0;

    // L1D-resident fused Gate+Up GEMM -> SwiGLU -> K=128 quantization (zero 5.9 MB intermediate!)
    neon::fused_ffn_gu_swiglu_quantize_k128(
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
            neon::rmsnorm_quantize_k128(
                x + static_cast<size_t>(m0) * D, blk.norm_conv, m1 - m0, D, eps,
                sc.aq.data() + static_cast<size_t>(m0) * D,
                sc.as.data() + static_cast<size_t>(m0) * (D / kActGroup)
            );
        });
    } else {
        neon::rmsnorm_quantize_k128(x, blk.norm_conv, T, D, eps, sc.aq.data(), sc.as.data());
    }

    // L1D-resident fused conv_pw1 GEMM + GLU (eliminates 2 MB intermediate + barrier!)
    neon::fused_conv_pw1_glu(sc.aq.data(), sc.as.data(), blk.conv_pw1, T, D, sc.conv_glu.data(), pool);
    double t1 = prof.enabled ? EncProfile::now_ms() : 0.0;

    neon::dwconv1d_k9_silu_quantize_k128(
        sc.conv_glu.data(), blk.conv_dw_w, blk.conv_dw_b,
        T, D, sc.aq.data(), sc.as.data(), pool
    );
    double t2 = prof.enabled ? EncProfile::now_ms() : 0.0;

    neon::gemm_q8_8x4(sc.aq.data(), sc.as.data(), blk.conv_pw2, x, T, D, true, pool);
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
    sc.aq.resize(static_cast<size_t>(T) * max_k);
    sc.as.resize(static_cast<size_t>(T) * (max_k / kActGroup));
    sc.aq2.resize(static_cast<size_t>(T) * H_ff);
    sc.as2.resize(static_cast<size_t>(T) * (H_ff / kActGroup));
    sc.q_h16.resize(static_cast<size_t>(T) * D);
    sc.k_h16.resize(static_cast<size_t>(T) * D);
    sc.v_h16.resize(static_cast<size_t>(T) * D);
    sc.scores_buf.resize(static_cast<size_t>(model.hdr.enc_heads) * 4 * T);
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
