#include "decoder.h"
#include "kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ct2n {

struct DecProfile {
    bool enabled = false;
    double self_qkv_ms = 0.0;
    double self_attn_ms = 0.0;
    double self_o_ms = 0.0;
    double cross_q_ms = 0.0;
    double cross_attn_ms = 0.0;
    double cross_o_ms = 0.0;
    double ffn_gu_ms = 0.0;
    double ffn_dn_ms = 0.0;
    double lmhead_ms = 0.0;
};

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void prepare_cross_kv(
    const Model &model,
    const float *enc_out, int T_enc,
    DecoderState &st,
    ThreadPool *pool
) {
    const int enc_d = model.hdr.enc_dim;      // 768
    const int dec_d = model.hdr.dec_dim;      // 1024
    const int H = model.hdr.dec_heads;        // 8
    const int HD = model.hdr.dec_head_dim;    // 128
    const int n_layers = model.hdr.dec_layers;// 4
    const float eps = model.hdr.rms_norm_eps;
    const int T_pad = (T_enc + 3) & ~3;

    st.T_enc = T_enc;
    st.T_pad = T_pad;
    st.aq.resize(static_cast<size_t>(T_enc) * enc_d);
    st.as.resize(static_cast<size_t>(T_enc) * (enc_d / kActGroup));
    st.cross_scores.resize(static_cast<size_t>(H) * T_pad);

    for (int l = 0; l < n_layers; ++l) {
        st.cross_k8[l].resize(static_cast<size_t>(H) * T_pad * HD);
        st.cross_ks[l].resize(static_cast<size_t>(H) * T_pad);
        st.cross_v[l].resize(static_cast<size_t>(H) * T_enc * HD);
    }

    // Quantize encoder output ONCE for all 4 decoder layers (per-row INT8 for pure-INT32 8x8!)
    if (pool && T_enc >= 24) {
        pool->parallel_for(T_enc, 8, [&](int m0, int m1) {
            neon::quantize_row(
                enc_out + static_cast<size_t>(m0) * enc_d, m1 - m0, enc_d,
                st.aq.data() + static_cast<size_t>(m0) * enc_d,
                st.as.data() + m0
            );
        });
    } else {
        neon::quantize_row(enc_out, T_enc, enc_d, st.aq.data(), st.as.data());
    }

    // Fused 32-task (4 layers x 8 heads) single-barrier Cross-KV projection:
    // Eliminates 12.8 MB st.cross_tmp + 7 barriers, packs K into L3-resident 4-key INT8 SDOT blocks!
    const int p_head = HD / 8; // 16 panels per head
    const int p_d = dec_d / 8; // 128 panels per K or V block
    const int total_tasks = n_layers * H;

    auto lh_work = [&](int t_begin, int t_end) {
        constexpr int MC_STEP = 32; // exact multiple of 8 (8x8 asm!) AND 4 (4-key SDOT packing!)
        constexpr int MC_MAX = 40;
        alignas(64) float tile[MC_MAX * 128]; // 20 KB L1D-resident!

        for (int task = t_begin; task < t_end; ++task) {
            const int l = task / H;
            const int h = task % H;
            const auto &dl = model.dec_layers[l];
            const int pk0 = h * p_head;
            const int pv0 = p_d + h * p_head;

            int8_t   *kh8_dst = st.cross_k8[l].data() + static_cast<size_t>(h) * T_pad * HD;
            float    *khs_dst = st.cross_ks[l].data() + static_cast<size_t>(h) * T_pad;
            uint16_t *vh_dst  = st.cross_v[l].data()  + static_cast<size_t>(h) * T_enc * HD;

            for (int m0 = 0; m0 < T_enc; ) {
                int rem = T_enc - m0;
                int mc = (rem <= MC_MAX) ? rem : MC_STEP;
                const int8_t *am_q = st.aq.data() + static_cast<size_t>(m0) * enc_d;
                const float  *am_s = st.as.data() + m0;

                // K_h tile -> K-RMSNorm -> 4-key INT8 SDOT blocks
                neon::gemm_panels_tile_q8_row(am_q, am_s, dl.cross_kv, pk0, pk0 + p_head, tile, mc, HD, false);
                neon::head_rmsnorm_f32(tile, dl.cross_kn, mc, 1, HD, eps);
                for (int r = 0; r < mc; r += 4) {
                    int n_valid = std::min(4, mc - r);
                    int b = (m0 + r) / 4;
                    neon::pack_k4_i8_d128(
                        tile + static_cast<size_t>(r) * HD, n_valid,
                        kh8_dst + static_cast<size_t>(b) * 4 * HD,
                        khs_dst + static_cast<size_t>(b) * 4
                    );
                }

                // V_h tile -> FP16 directly
                neon::gemm_panels_tile_q8_row(am_q, am_s, dl.cross_kv, pv0, pv0 + p_head, tile, mc, HD, false);
                neon::f32_to_f16(tile, vh_dst + static_cast<size_t>(m0) * HD, static_cast<size_t>(mc) * HD);

                m0 += mc;
            }
        }
    };

    if (pool && pool->num_threads() > 1) {
        pool->parallel_for(total_tasks, 1, lh_work);
    } else {
        lh_work(0, total_tasks);
    }
}

// Forward M tokens (M=6 for prompt prefill, M=1 for autoregressive decode) through all 4 decoder layers.
static int32_t decoder_step(
    const Model &model,
    const int32_t *token_ids, int M, int pos_offset,
    int gemv_threads,
    DecoderState &st,
    DecProfile *prof,
    ThreadPool *pool
) {
    const int D = model.hdr.dec_dim;        // 1024
    const int H = model.hdr.dec_heads;      // 8
    const int KVH = model.hdr.dec_kv_heads; // 4
    const int GQA = H / KVH;                // 2
    const int HD = model.hdr.dec_head_dim;  // 128
    const int H_ff = model.hdr.dec_ffn_dim; // 3072
    const float eps = model.hdr.rms_norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int T_enc = st.T_enc;
    const int max_seq = st.max_seq;
    const int step_threads = (M == 1) ? gemv_threads : 0;
    const bool pe = (prof && prof->enabled && M == 1);

    st.x.resize(static_cast<size_t>(M) * D);
    st.aq.resize(static_cast<size_t>(M) * H_ff);
    st.as.resize(static_cast<size_t>(M) * (H_ff / kActGroup));
    st.qkv.resize(static_cast<size_t>(M) * (D + 2 * KVH * HD)); // 2048
    st.q_cross.resize(static_cast<size_t>(M) * D);
    st.attn_out.resize(static_cast<size_t>(M) * D);
    if (M > 1) st.ffn_gu.resize(static_cast<size_t>(M) * (2 * H_ff));

    // 1. Token embeddings from tied packed Q6 matrix
    for (int m = 0; m < M; ++m) {
        neon::dequant_row_q6_8x128(model.dec_embed_proj, token_ids[m], st.x.data() + static_cast<size_t>(m) * D);
    }

    // 2. 4 Decoder Layers
    for (int l = 0; l < model.hdr.dec_layers; ++l) {
        const auto &dl = model.dec_layers[l];

        // ---- Self-Attention (Causal GQA 8/4 with QK-RMSNorm + RoPE) ----
        double t0 = pe ? now_ms() : 0.0;
        neon::rmsnorm_quantize_k128(st.x.data(), dl.self_norm, M, D, eps, st.aq.data(), st.as.data());
        neon::gemm_q6_8x128(st.aq.data(), st.as.data(), dl.self_qkv, st.qkv.data(), M, D + 2 * KVH * HD, false, pool, step_threads);
        double t1 = pe ? now_ms() : 0.0;

        // Apply QK-RMSNorm + RoPE and append K, V to self FP16 KV cache
        for (int m = 0; m < M; ++m) {
            float *row = st.qkv.data() + static_cast<size_t>(m) * (D + 2 * KVH * HD);
            float *q_ptr = row;
            float *k_ptr = row + D;
            float *v_ptr = row + D + KVH * HD;

            neon::qk_norm_rope_f32(
                q_ptr, dl.self_qn, model.dec_rope_cos.data(), model.dec_rope_sin.data(),
                1, H, HD, pos_offset + m, eps
            );
            neon::qk_norm_rope_f32(
                k_ptr, dl.self_kn, model.dec_rope_cos.data(), model.dec_rope_sin.data(),
                1, KVH, HD, pos_offset + m, eps
            );

            int p = pos_offset + m;
            for (int kh = 0; kh < KVH; ++kh) {
                uint16_t *kd = st.self_k[l].data() + (static_cast<size_t>(kh) * max_seq + p) * HD;
                uint16_t *vd = st.self_v[l].data() + (static_cast<size_t>(kh) * max_seq + p) * HD;
                neon::f32_to_f16(k_ptr + kh * HD, kd, HD);
                neon::f32_to_f16(v_ptr + kh * HD, vd, HD);
            }
        }

        // Compute causal self-attention using register-resident FP16 kernel
        for (int m = 0; m < M; ++m) {
            const int seq_len = pos_offset + m + 1;
            const float *q_row = st.qkv.data() + static_cast<size_t>(m) * (D + 2 * KVH * HD);
            float *o_row = st.attn_out.data() + static_cast<size_t>(m) * D;
            alignas(64) float scores[1024];

            for (int h = 0; h < H; ++h) {
                const int kh = h / GQA;
                const uint16_t *k_base = st.self_k[l].data() + static_cast<size_t>(kh) * max_seq * HD;
                const uint16_t *v_base = st.self_v[l].data() + static_cast<size_t>(kh) * max_seq * HD;
                neon::attn_head_f16_d128(q_row + h * HD, k_base, v_base, seq_len, scale, scores, o_row + h * HD);
            }
        }
        double t2 = pe ? now_ms() : 0.0;

        neon::quantize_k128(st.attn_out.data(), M, D, st.aq.data(), st.as.data());
        neon::gemm_q6_8x128(st.aq.data(), st.as.data(), dl.self_o, st.x.data(), M, D, true, pool, step_threads);
        double t3 = pe ? now_ms() : 0.0;

        // ---- Cross-Attention (MHA 8/8 over precomputed INT8-K / FP16-V cross-KV cache) ----
        neon::rmsnorm_quantize_k128(st.x.data(), dl.cross_norm, M, D, eps, st.aq.data(), st.as.data());
        neon::gemm_q6_8x128(st.aq.data(), st.as.data(), dl.cross_q, st.q_cross.data(), M, D, false, pool, step_threads);
        neon::head_rmsnorm_f32(st.q_cross.data(), dl.cross_qn, M, H, HD, eps);
        double t4 = pe ? now_ms() : 0.0;

        auto cross_head_work = [&](int h_begin, int h_end) {
            const int T_pad = st.T_pad;
            for (int h = h_begin; h < h_end; ++h) {
                float *scores = st.cross_scores.data() + static_cast<size_t>(h) * T_pad;
                const int8_t   *k8_base = st.cross_k8[l].data() + static_cast<size_t>(h) * T_pad * HD;
                const float    *ks_base = st.cross_ks[l].data() + static_cast<size_t>(h) * T_pad;
                const uint16_t *v_base  = st.cross_v[l].data()  + static_cast<size_t>(h) * T_enc * HD;
                for (int m = 0; m < M; ++m) {
                    const float *qv = st.q_cross.data() + static_cast<size_t>(m) * D + h * HD;
                    float *ov = st.attn_out.data() + static_cast<size_t>(m) * D + h * HD;
                    neon::attn_head_k8_v16_d128(qv, k8_base, ks_base, v_base, T_enc, scale, scores, ov);
                }
            }
        };
        // Match decode thread cap (1T on RPi5 avoids futex wakeups and LPDDR4X row contention!)
        if (pool && pool->num_threads() > 1 && T_enc >= 48 && step_threads != 1) {
            pool->parallel_for_capped(H, 2, step_threads, cross_head_work);
        } else {
            cross_head_work(0, H);
        }
        double t5 = pe ? now_ms() : 0.0;

        neon::quantize_k128(st.attn_out.data(), M, D, st.aq.data(), st.as.data());
        neon::gemm_q6_8x128(st.aq.data(), st.as.data(), dl.cross_o, st.x.data(), M, D, true, pool, step_threads);
        double t6 = pe ? now_ms() : 0.0;

        // ---- SwiGLU FFN (Q6_sym_G128, 6.125 bpw: -23.4% DRAM across entire decoder, zero CER loss!) ----
        neon::rmsnorm_quantize_k128(st.x.data(), dl.ffn_norm, M, D, eps, st.aq.data(), st.as.data());
        if (M == 1) {
            alignas(64) int8_t in_q[1024];
            alignas(64) float in_s[8];
            std::memcpy(in_q, st.aq.data(), static_cast<size_t>(D));
            std::memcpy(in_s, st.as.data(), static_cast<size_t>(D / kActGroup) * sizeof(float));
            neon::fused_dec_ffn_gu_swiglu_q6(in_q, in_s, dl.ffn_gu, H_ff, st.aq.data(), st.as.data(), pool, step_threads);
        } else {
            neon::gemm_q6_8x128(st.aq.data(), st.as.data(), dl.ffn_gu, st.ffn_gu.data(), M, 2 * H_ff, false, pool, step_threads);
            neon::swiglu_quantize_k128(st.ffn_gu.data(), M, H_ff, st.aq.data(), st.as.data());
        }
        double t7 = pe ? now_ms() : 0.0;

        neon::gemm_q6_8x128(st.aq.data(), st.as.data(), dl.ffn_down, st.x.data(), M, D, true, pool, step_threads);
        double t8 = pe ? now_ms() : 0.0;

        if (pe) {
            prof->self_qkv_ms   += t1 - t0;
            prof->self_attn_ms  += t2 - t1;
            prof->self_o_ms     += t3 - t2;
            prof->cross_q_ms    += t4 - t3;
            prof->cross_attn_ms += t5 - t4;
            prof->cross_o_ms    += t6 - t5;
            prof->ffn_gu_ms     += t7 - t6;
            prof->ffn_dn_ms     += t8 - t7;
        }
    }

    // 3. Final RMSNorm + Fused Q6 LM Head GEMV + Argmax (zero 64 KB logits round-trip!)
    double tl0 = pe ? now_ms() : 0.0;
    const float *last_x = st.x.data() + static_cast<size_t>(M - 1) * D;
    neon::rmsnorm_quantize_k128(last_x, model.dec_final_norm, 1, D, eps, st.aq.data(), st.as.data());
    int32_t tok = neon::gemv_argmax_q6_8x128(st.aq.data(), st.as.data(), model.dec_embed_proj, pool, gemv_threads);
    if (pe) prof->lmhead_ms += now_ms() - tl0;
    return tok;
}

std::vector<int32_t> run_decoder(
    const Model &model,
    const float *enc_out, int T_enc,
    const std::vector<int32_t> &prompt_ids,
    int max_new_tokens,
    int decode_threads,
    DecoderState &st,
    DecoderTimings *timings,
    ThreadPool *pool
) {
    const int KVH = model.hdr.dec_kv_heads;
    const int HD = model.hdr.dec_head_dim;
    const int max_seq = static_cast<int>(prompt_ids.size()) + max_new_tokens + 4;
    st.max_seq = max_seq;
    st.cur_pos = 0;
    for (int l = 0; l < model.hdr.dec_layers; ++l) {
        st.self_k[l].resize(static_cast<size_t>(KVH) * max_seq * HD);
        st.self_v[l].resize(static_cast<size_t>(KVH) * max_seq * HD);
    }

    DecProfile prof;
    const char *env_prof = std::getenv("CT2N_PROFILE");
    prof.enabled = (env_prof && env_prof[0] != '\0' && env_prof[0] != '0');

    double t0 = now_ms();
    prepare_cross_kv(model, enc_out, T_enc, st, pool);
    double t1 = now_ms();

    // Batched prompt prefill (M = 6, uses all threads)
    int32_t next_tok = decoder_step(model, prompt_ids.data(), static_cast<int>(prompt_ids.size()), 0, decode_threads, st, &prof, pool);
    int pos = static_cast<int>(prompt_ids.size());
    double t2 = now_ms();

    std::vector<int32_t> generated;
    generated.reserve(128);
    const int32_t eos = model.hdr.tok_eos;

    while (next_tok != eos && static_cast<int>(generated.size()) < max_new_tokens) {
        generated.push_back(next_tok);
        next_tok = decoder_step(model, &next_tok, 1, pos, decode_threads, st, &prof, pool);
        ++pos;
    }
    double t3 = now_ms();

    if (prof.enabled) {
        std::fprintf(
            stderr,
            "[ct2n-dec tok=%zu dt=%d] total=%.1fms (%.2fms/tok) | sqkv=%.1f sattn=%.1f so=%.1f "
            "cq=%.1f cattn=%.1f co=%.1f fgu=%.1f fdn=%.1f lmh=%.1f\n",
            generated.size(), decode_threads, t3 - t2,
            generated.empty() ? 0.0 : (t3 - t2) / static_cast<double>(generated.size()),
            prof.self_qkv_ms, prof.self_attn_ms, prof.self_o_ms,
            prof.cross_q_ms, prof.cross_attn_ms, prof.cross_o_ms,
            prof.ffn_gu_ms, prof.ffn_dn_ms, prof.lmhead_ms
        );
    }

    if (timings) {
        timings->cross_kv_ms = t1 - t0;
        timings->prefill_ms = t2 - t1;
        timings->decode_ms = t3 - t2;
    }
    return generated;
}

} // namespace ct2n
