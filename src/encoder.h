#ifndef CT2N_ENCODER_H
#define CT2N_ENCODER_H

#include "model.h"
#include "thread_pool.h"

#include <vector>

namespace ct2n {

struct EncoderScratch {
    // Encoder block buffers (reused across all 24 layers, zero per-layer alloc!)
    // Subsampler uses per-thread L2-resident ring buffers; QKV is fused per-head into q/k/v_h16!
    std::vector<int8_t> aq;     // [T_enc, max_K]
    std::vector<float> as;      // [T_enc, max_K / 128]
    std::vector<int8_t> aq2;    // [T_enc, 2304] fused SwiGLU quantized output (replaces 5.9 MB ff_gu!)
    std::vector<float> as2;     // [T_enc, 18]
    std::vector<uint16_t> q_h16;// [8, T_enc, 96] FP16 head-major
    std::vector<uint16_t> k_h16;// [8, T_enc, 96] FP16 head-major
    std::vector<uint16_t> v_h16;// [8, T_enc, 96] FP16 head-major
    std::vector<float> scores_buf; // [8, 4 * T_enc] per-head scratch (zero heap alloc!)
    std::vector<float> attn_out;// [T_enc, 768]
    std::vector<float> conv_glu;// [T_enc, 768] (fused conv_pw1+GLU writes directly here!)
};

struct EncoderOutput {
    int T_enc = 0;
    std::vector<float> last_hidden; // [T_enc, 768] after enc_final_norm
    std::vector<float> hidden_l8;   // [T_enc, 768] after block 8 (if capture_align)
    std::vector<float> hidden_l18;  // [T_enc, 768] after block 18 (if capture_align)
};

void run_encoder(
    const Model &model,
    const float *mel, // [T_mel, 128]
    int T_mel,
    bool capture_align,
    EncoderScratch &scratch,
    EncoderOutput &out,
    ThreadPool *pool
);

} // namespace ct2n

#endif /* CT2N_ENCODER_H */
