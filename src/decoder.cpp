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
    const float eps = model.hdr.rms_norm_eps;

    st.T_enc = T_enc;
    st.aq.resize(static_cast<size_t>(T_enc) * enc_d);
    st.as.resize(static_cast<size_t>(T_enc) * (enc_d / kActGroup));
    st.cross_tmp.resize(static_cast<size_t>(T_enc) * (2 * dec_d));
    st.cross_scores.resize(static_cast<size_t>(H) * T_enc);

    // Quantize encoder output ONCE for all 4 decoder layers (parallelized for T_enc >= 24)!
    if (pool && T_enc >= 24) {
        pool->parallel_for(T_enc, 8, [&](int m0, int m1) {
            neon::quantize_k128(
                enc_out + static_cast<size_t>(m0) * enc_d, m1 - m0, enc_d,
                st.aq.data() + static_cast<size_t>(m0) * enc_d,
                st.as.data() + static_cast<size_t>(m0) * (enc_d / kActGroup)
            );
        });
    } else {
        neon::quantize_k128(enc_out, T_enc, enc_d, st.aq.data(), st.as.data());
    }

    for (int l = 0; l < model.hdr.dec_layers; ++l) {
        const auto &dl = model.dec_layers[l];
        neon::gemm_q8_8x4(st.aq.data(), st.as.data(), dl.cross_kv, st.cross_tmp.data(), T_enc, 2 * dec_d, false, pool);

        st.cross_k[l].resize(static_cast<size_t>(H) * T_enc * HD);
        st.cross_v[l].resize(static_cast<size_t>(H) * T_enc * HD);

        // Apply per-head K-RMSNorm and transpose K & V into head-major FP16 [H, T_enc, HD]
        auto work = [&](int h_begin, int h_end) {
            alignas(64) float k_normed[128];
            for (int h = h_begin; h < h_end; ++h) {
                uint16_t *kh_dst = st.cross_k[l].data() + static_cast<size_t>(h) * T_enc * HD;
                uint16_t *vh_dst = st.cross_v[l].data() + static_cast<size_t>(h) * T_enc * HD;
                for (int t = 0; t < T_enc; ++t) {
                    const float *row = st.cross_tmp.data() + static_cast<size_t>(t) * (2 * dec_d);
                    const float *k_src = row + h * HD;
                    const float *v_src = row + dec_d + h * HD;
                    std::memcpy(k_normed, k_src, HD * sizeof(float));
                    neon::head_rmsnorm_f32(k_normed, dl.cross_kn, 1, 1, HD, eps);
                    neon::f32_to_f16(k_normed, kh_dst + static_cast<size_t>(t) * HD, HD);
                    neon::f32_to_f16(v_src, vh_dst + static_cast<size_t>(t) * HD, HD);
                }
            }
        };
        if (pool && pool->num_threads() > 1) pool->parallel_for(H, 1, work);
        else work(0, H);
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

    // 1. Token embeddings from tied packed INT8 matrix
    for (int m = 0; m < M; ++m) {
        neon::dequant_row_q8_8x4(model.dec_embed_proj, token_ids[m], st.x.data() + static_cast<size_t>(m) * D);
    }

    // 2. 4 Decoder Layers
    for (int l = 0; l < model.hdr.dec_layers; ++l) {
        const auto &dl = model.dec_layers[l];

        // ---- Self-Attention (Causal GQA 8/4 with QK-RMSNorm + RoPE) ----
        double t0 = pe ? now_ms() : 0.0;
        neon::rmsnorm_quantize_k128(st.x.data(), dl.self_norm, M, D, eps, st.aq.data(), st.as.data());
        neon::gemm_q8_8x4(st.aq.data(), st.as.data(), dl.self_qkv, st.qkv.data(), M, D + 2 * KVH * HD, false, pool, step_threads);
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
        neon::gemm_q8_8x4(st.aq.data(), st.as.data(), dl.self_o, st.x.data(), M, D, true, pool, step_threads);
        double t3 = pe ? now_ms() : 0.0;

        // ---- Cross-Attention (MHA 8/8 over precomputed FP16 cross-KV cache) ----
        neon::rmsnorm_quantize_k128(st.x.data(), dl.cross_norm, M, D, eps, st.aq.data(), st.as.data());
        neon::gemm_q8_8x4(st.aq.data(), st.as.data(), dl.cross_q, st.q_cross.data(), M, D, false, pool, step_threads);
        neon::head_rmsnorm_f32(st.q_cross.data(), dl.cross_qn, M, H, HD, eps);
        double t4 = pe ? now_ms() : 0.0;

        auto cross_head_work = [&](int h_begin, int h_end) {
            for (int h = h_begin; h < h_end; ++h) {
                float *scores = st.cross_scores.data() + static_cast<size_t>(h) * T_enc;
                const uint16_t *k_base = st.cross_k[l].data() + static_cast<size_t>(h) * T_enc * HD;
                const uint16_t *v_base = st.cross_v[l].data() + static_cast<size_t>(h) * T_enc * HD;
                for (int m = 0; m < M; ++m) {
                    const float *qv = st.q_cross.data() + static_cast<size_t>(m) * D + h * HD;
                    float *ov = st.attn_out.data() + static_cast<size_t>(m) * D + h * HD;
                    neon::attn_head_f16_d128(qv, k_base, v_base, T_enc, scale, scores, ov);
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
        neon::gemm_q8_8x4(st.aq.data(), st.as.data(), dl.cross_o, st.x.data(), M, D, true, pool, step_threads);
        double t6 = pe ? now_ms() : 0.0;

        // ---- SwiGLU FFN ----
        neon::rmsnorm_quantize_k128(st.x.data(), dl.ffn_norm, M, D, eps, st.aq.data(), st.as.data());
        if (M == 1) {
            // Fused L1D-resident M=1 Gate+Up GEMV -> SwiGLU -> K=128 quantize (zero 24 KB round-trip!)
            // Safe to write into st.aq/st.as via separate small temp? No: st.aq is input [1024]!
            // Use stack copy of 1024-byte input a_q + 32-byte a_s so output writes directly into st.aq/st.as!
            alignas(64) int8_t in_q[1024];
            alignas(64) float in_s[8];
            std::memcpy(in_q, st.aq.data(), static_cast<size_t>(D));
            std::memcpy(in_s, st.as.data(), static_cast<size_t>(D / kActGroup) * sizeof(float));
            neon::fused_dec_ffn_gu_swiglu_q8(in_q, in_s, dl.ffn_gu, H_ff, st.aq.data(), st.as.data(), pool, step_threads);
        } else {
            neon::gemm_q8_8x4(st.aq.data(), st.as.data(), dl.ffn_gu, st.ffn_gu.data(), M, 2 * H_ff, false, pool, step_threads);
            neon::swiglu_quantize_k128(st.ffn_gu.data(), M, H_ff, st.aq.data(), st.as.data());
        }
        double t7 = pe ? now_ms() : 0.0;

        neon::gemm_q8_8x4(st.aq.data(), st.as.data(), dl.ffn_down, st.x.data(), M, D, true, pool, step_threads);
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

    // 3. Final RMSNorm + Fused LM Head GEMV + Argmax (zero 64 KB logits round-trip!)
    double tl0 = pe ? now_ms() : 0.0;
    const float *last_x = st.x.data() + static_cast<size_t>(M - 1) * D;
    neon::rmsnorm_quantize_k128(last_x, model.dec_final_norm, 1, D, eps, st.aq.data(), st.as.data());
    int32_t tok = neon::gemv_argmax_q8_8x4(st.aq.data(), st.as.data(), model.dec_embed_proj, pool, gemv_threads);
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
