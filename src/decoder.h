#ifndef CT2N_DECODER_H
#define CT2N_DECODER_H

#include "model.h"
#include "thread_pool.h"

#include <cstdint>
#include <vector>

namespace ct2n {

struct DecoderState {
    // Cross-attention head-major cache:
    //   cross_k8: INT8 packed in 4-key SDOT layout [8, T_pad/4, 128/4, 4, 4] (1.61 MiB @ 31.5s -> fits in L3!)
    //   cross_ks: per-frame K quantization scales [8, T_pad]
    //   cross_v:  FP16 head-major [8, T_enc, 128] (90-95% sparse-skipped at decode!)
    int T_enc = 0;
    int T_pad = 0;
    std::vector<int8_t> cross_k8[4];
    std::vector<float> cross_ks[4];
    std::vector<uint16_t> cross_v[4];

    // Self-attention head-major FP16 KV cache: [dec_layers][4 * max_seq * 128]
    int max_seq = 0;
    int cur_pos = 0;
    std::vector<uint16_t> self_k[4];
    std::vector<uint16_t> self_v[4];

    // Scratch buffers (sized for max_batch = 8 prompt prefill, reused for M=1 decode)
    std::vector<float> x;        // [M, 1024]
    std::vector<int8_t> aq;      // [M, 3072]
    std::vector<float> as;       // [M, 24]
    std::vector<float> qkv;      // [M, 2048]
    std::vector<float> q_cross;  // [M, 1024]
    std::vector<float> attn_out; // [M, 1024]
    std::vector<float> ffn_gu;   // [M, 6144]
    std::vector<float> logits;   // [16384]
    std::vector<float> cross_scores; // [8, T_pad] reusable per-head cross-attn scores (zero heap alloc!)
};

struct DecoderTimings {
    double cross_kv_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
};

// Precompute FP16 cross-attention KV cache for all 4 decoder layers from encoder output [T_enc, 768],
// prefill the 6-token prompt in one M=6 GEMM pass, and greedily decode until EOS or max_new_tokens.
// Returns generated token IDs (excluding prompt and EOS).
std::vector<int32_t> run_decoder(
    const Model &model,
    const float *enc_out, int T_enc,
    const std::vector<int32_t> &prompt_ids,
    int max_new_tokens,
    int decode_threads,
    DecoderState &st,
    DecoderTimings *timings,
    ThreadPool *pool
);

} // namespace ct2n

#endif /* CT2N_DECODER_H */
