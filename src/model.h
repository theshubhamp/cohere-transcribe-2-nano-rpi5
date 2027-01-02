#ifndef CT2N_MODEL_H
#define CT2N_MODEL_H

#include "ct2n_format.h"
#include "kernels.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ct2n {

struct SubsamplerWeights {
    const float *conv0_w = nullptr; // [256, 9]
    const float *conv0_b = nullptr; // [256]
    const float *conv2_w = nullptr; // [256, 9] DW
    const float *conv2_b = nullptr; // [256]
    WeightQ8 conv3{};               // [256, 256] PW
    const float *conv5_w = nullptr; // [256, 9] DW
    const float *conv5_b = nullptr; // [256]
    WeightQ8 conv6{};               // [256, 256] PW
    WeightQ8 out{};                 // [768, 4096]
};

struct EncoderBlockWeights {
    const float *norm_ff1 = nullptr;
    WeightQ8 ff1_gu{};              // [4608, 768] + bias
    WeightQ8 ff1_down{};            // [768, 2304] + bias (0.5 folded)

    const float *norm_att = nullptr;
    WeightQ8 att_qkv{};             // [2304, 768]
    const float *att_qn = nullptr;  // [96]
    const float *att_kn = nullptr;  // [96]
    WeightQ8 att_out{};             // [768, 768] + bias

    const float *norm_conv = nullptr;
    WeightQ8 conv_pw1{};            // [1536, 768] + bias
    const float *conv_dw_w = nullptr; // [9, 768] (BN folded)
    const float *conv_dw_b = nullptr; // [768]    (BN folded)
    WeightQ8 conv_pw2{};            // [768, 768] + bias

    const float *norm_ff2 = nullptr;
    WeightQ8 ff2_gu{};              // [4608, 768] + bias
    WeightQ8 ff2_down{};            // [768, 2304] + bias (0.5 folded)
};

struct DecoderLayerWeights {
    const float *self_norm = nullptr;
    WeightQ6 self_qkv{};            // [2048, 1024] Q6_sym_G128 (6.125 bpw)
    const float *self_qn = nullptr; // [128]
    const float *self_kn = nullptr; // [128]
    WeightQ6 self_o{};              // [1024, 1024] Q6_sym_G128

    const float *cross_norm = nullptr;
    WeightQ6 cross_q{};             // [1024, 1024] Q6_sym_G128
    WeightQ8 cross_kv{};            // [2048, 768] (fused with encoder_bridge, run once per clip!)
    const float *cross_qn = nullptr;// [128]
    const float *cross_kn = nullptr;// [128]
    WeightQ6 cross_o{};             // [1024, 1024] Q6_sym_G128

    const float *ffn_norm = nullptr;
    WeightQ6 ffn_gu{};              // [6144, 1024] Q6_sym_G128
    WeightQ6 ffn_down{};            // [1024, 3072] Q6_sym_G128
};

struct BoundaryBlockWeights {
    const float *norm_w = nullptr;  // [256]
    const float *norm_b = nullptr;  // [256]
    WeightQ8 conv_taps[5]{};        // 5x [256, 256] (bias stored on tap 0)
    const float *conv_b = nullptr;  // [256]
    WeightQ8 pw{};                  // [256, 256] + bias
};

struct AlignmentWeights {
    WeightQ8 ctc{};                 // [14965 (pad 14968), 768] + bias
    WeightQ8 bh_enc{};              // [256, 768] + bias
    const float *bh_sub = nullptr;  // [8, 256]
    WeightQ8 bh_mel_taps[5]{};      // 5x [256, 128]
    const float *bh_mel_b = nullptr;// [256]
    BoundaryBlockWeights bh_blocks[4]{};
    const float *bh_out_w = nullptr;// [2, 256]
    const float *bh_out_b = nullptr;// [2]
};

struct Model {
    ct2n_file_header hdr{};

    // Page-aligned anonymous mmap arena holding packed weights and tables in RAM
    void *arena_ptr = nullptr;
    size_t arena_size = 0;

    // Embedded tables
    const float *mel_filters = nullptr; // [128, 257]
    const uint8_t *tok_main_blob = nullptr;
    size_t tok_main_size = 0;
    const uint8_t *tok_align_blob = nullptr;
    size_t tok_align_size = 0;
    const uint8_t *tok_langs_blob = nullptr;
    size_t tok_langs_size = 0;

    // Weights
    SubsamplerWeights sub{};
    std::vector<EncoderBlockWeights> enc_blocks;
    const float *enc_final_norm = nullptr;

    std::vector<DecoderLayerWeights> dec_layers;
    const float *dec_final_norm = nullptr;
    WeightQ6 dec_embed_proj{};      // [16384, 1024] Q6_sym_G128 (tied embed + LM head)

    AlignmentWeights align{};

    // Precomputed RoPE tables (cos, sin)
    std::vector<float> enc_rope_cos; // [max_enc_pos, enc_head_dim/2]
    std::vector<float> enc_rope_sin;
    std::vector<float> dec_rope_cos; // [max_dec_pos, dec_head_dim/2]
    std::vector<float> dec_rope_sin;

    ~Model();
    bool load(const std::string &path);

private:
    bool load_from_bytes(const uint8_t *base, size_t size, const char *label);
};

} // namespace ct2n

#endif /* CT2N_MODEL_H */
