#include "model.h"
#include "hf_loader.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>

namespace ct2n {

Model::~Model() {
    if (arena_ptr && arena_ptr != MAP_FAILED) {
        munmap(arena_ptr, arena_size);
    }
}

static void build_rope_tables(
    int max_pos, int head_dim, float theta,
    std::vector<float> &cos_out, std::vector<float> &sin_out
) {
    const int half = head_dim / 2;
    cos_out.resize(static_cast<size_t>(max_pos) * half);
    sin_out.resize(static_cast<size_t>(max_pos) * half);
    std::vector<double> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / head_dim);
    }
    for (int pos = 0; pos < max_pos; ++pos) {
        float *cp = cos_out.data() + static_cast<size_t>(pos) * half;
        float *sp = sin_out.data() + static_cast<size_t>(pos) * half;
        for (int i = 0; i < half; ++i) {
            double ang = static_cast<double>(pos) * inv_freq[i];
            cp[i] = static_cast<float>(std::cos(ang));
            sp[i] = static_cast<float>(std::sin(ang));
        }
    }
}

bool Model::load(const std::string &path) {
    std::string hf_dir, sf_path;
    if (!resolve_hf_model_path(path, hf_dir, sf_path)) {
        std::fprintf(
            stderr,
            "ct2n: '%s' is not a valid Hugging Face checkpoint (expected model directory or model.safetensors alongside config.json and tokenizer.json)\n",
            path.c_str()
        );
        return false;
    }

    if (!load_hf_model_into_memory(hf_dir, sf_path, arena_ptr, arena_size)) {
        return false;
    }
    return load_from_bytes(static_cast<const uint8_t *>(arena_ptr), arena_size, sf_path.c_str());
}

bool Model::load_from_bytes(const uint8_t *base, size_t size, const char *label) {
    if (!base || size < sizeof(ct2n_file_header)) {
        std::fprintf(stderr, "ct2n: truncated buffer for %s\n", label);
        return false;
    }
    std::memcpy(&hdr, base, sizeof(ct2n_file_header));
    if (hdr.magic != CT2N_MAGIC || hdr.version != CT2N_VERSION) {
        std::fprintf(stderr, "ct2n: invalid cache header magic/version in %s\n", label);
        return false;
    }

    std::vector<ct2n_tensor_desc> descs(hdr.n_tensors);
    std::memcpy(descs.data(), base + sizeof(ct2n_file_header),
                static_cast<size_t>(hdr.n_tensors) * sizeof(ct2n_tensor_desc));
    std::unordered_map<std::string, const ct2n_tensor_desc *> by_name;
    by_name.reserve(hdr.n_tensors * 2);
    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
        by_name[std::string(descs[i].name)] = &descs[i];
    }

    auto find_desc = [&](const std::string &name) -> const ct2n_tensor_desc * {
        auto it = by_name.find(name);
        if (it == by_name.end()) {
            std::fprintf(stderr, "ct2n: missing tensor '%s'\n", name.c_str());
            return nullptr;
        }
        return it->second;
    };

    auto get_f32 = [&](const std::string &name) -> const float * {
        const auto *d = find_desc(name);
        return d ? reinterpret_cast<const float *>(base + d->offset) : nullptr;
    };

    auto get_u8 = [&](const std::string &name, size_t &sz) -> const uint8_t * {
        const auto *d = find_desc(name);
        if (!d) return nullptr;
        sz = static_cast<size_t>(d->nbytes);
        return base + d->offset;
    };

    auto get_q8 = [&](const std::string &name, bool has_bias, int logical_n = -1) -> WeightQ8 {
        WeightQ8 w{};
        const auto *dq = find_desc(name + ".q");
        const auto *ds = find_desc(name + ".s");
        if (!dq || !ds) return w;
        w.q = reinterpret_cast<const int8_t *>(base + dq->offset);
        w.scales = reinterpret_cast<const float *>(base + ds->offset);
        w.bias = has_bias ? get_f32(name + ".b") : nullptr;
        w.N = (logical_n > 0) ? logical_n : dq->shape[0];
        w.K = dq->shape[1];
        return w;
    };

    auto get_q6 = [&](const std::string &name, bool has_bias, int logical_n = -1) -> WeightQ6 {
        WeightQ6 w{};
        const auto *dq = find_desc(name + ".q6");
        if (!dq) return w;
        w.blocks = base + dq->offset;
        w.bias = has_bias ? get_f32(name + ".b") : nullptr;
        w.N = (logical_n > 0) ? logical_n : dq->shape[0];
        w.K = dq->shape[1];
        return w;
    };

    mel_filters = get_f32("mel_filters");
    tok_main_blob = get_u8("tokenizer.main", tok_main_size);
    tok_align_blob = get_u8("tokenizer.align", tok_align_size);
    tok_langs_blob = get_u8("tokenizer.langs", tok_langs_size);
    if (!mel_filters || !tok_main_blob || !tok_align_blob || !tok_langs_blob) return false;

    // Subsampler
    sub.conv0_w = get_f32("sub.conv0.w");
    sub.conv0_b = get_f32("sub.conv0.b");
    sub.conv2_w = get_f32("sub.conv2.w");
    sub.conv2_b = get_f32("sub.conv2.b");
    sub.conv3 = get_q8("sub.conv3", true);
    sub.conv5_w = get_f32("sub.conv5.w");
    sub.conv5_b = get_f32("sub.conv5.b");
    sub.conv6 = get_q8("sub.conv6", true);
    sub.out = get_q8("sub.out", true);

    // 24 Encoder blocks
    enc_blocks.resize(static_cast<size_t>(hdr.enc_layers));
    for (int l = 0; l < hdr.enc_layers; ++l) {
        std::string p = "enc." + std::to_string(l);
        auto &b = enc_blocks[l];
        b.norm_ff1 = get_f32(p + ".norm_ff1");
        b.ff1_gu = get_q8(p + ".ff1_gu", true);
        b.ff1_down = get_q8(p + ".ff1_down", true);
        b.norm_att = get_f32(p + ".norm_att");
        b.att_qkv = get_q8(p + ".att_qkv", false);
        b.att_qn = get_f32(p + ".att_qn");
        b.att_kn = get_f32(p + ".att_kn");
        b.att_out = get_q8(p + ".att_out", true);
        b.norm_conv = get_f32(p + ".norm_conv");
        b.conv_pw1 = get_q8(p + ".conv_pw1", true);
        b.conv_dw_w = get_f32(p + ".conv_dw.w");
        b.conv_dw_b = get_f32(p + ".conv_dw.b");
        b.conv_pw2 = get_q8(p + ".conv_pw2", true);
        b.norm_ff2 = get_f32(p + ".norm_ff2");
        b.ff2_gu = get_q8(p + ".ff2_gu", true);
        b.ff2_down = get_q8(p + ".ff2_down", true);
        if (!b.ff1_gu.q || !b.ff2_down.q) return false;
    }
    enc_final_norm = get_f32("enc.final_norm");

    // 4 Decoder layers
    dec_layers.resize(static_cast<size_t>(hdr.dec_layers));
    for (int l = 0; l < hdr.dec_layers; ++l) {
        std::string p = "dec." + std::to_string(l);
        auto &d = dec_layers[l];
        d.self_norm = get_f32(p + ".self_norm");
        d.self_qkv = get_q6(p + ".self_qkv", false);
        d.self_qn = get_f32(p + ".self_qn");
        d.self_kn = get_f32(p + ".self_kn");
        d.self_o = get_q6(p + ".self_o", false);
        d.cross_norm = get_f32(p + ".cross_norm");
        d.cross_q = get_q6(p + ".cross_q", false);
        d.cross_kv = get_q8(p + ".cross_kv", false);
        d.cross_qn = get_f32(p + ".cross_qn");
        d.cross_kn = get_f32(p + ".cross_kn");
        d.cross_o = get_q6(p + ".cross_o", false);
        d.ffn_norm = get_f32(p + ".ffn_norm");
        d.ffn_gu = get_q6(p + ".ffn_gu", false);
        d.ffn_down = get_q6(p + ".ffn_down", false);
        if (!d.self_qkv.blocks || !d.ffn_down.blocks) return false;
    }
    dec_final_norm = get_f32("dec.final_norm");
    dec_embed_proj = get_q6("dec.embed_proj", false, hdr.vocab_size);

    // Alignment heads
    align.ctc = get_q8("align.ctc", true, hdr.align_ctc_vocab);
    align.bh_enc = get_q8("align.bh_enc", true);
    align.bh_sub = get_f32("align.bh_sub");
    for (int tap = 0; tap < 5; ++tap) {
        align.bh_mel_taps[tap] = get_q8("align.bh_mel." + std::to_string(tap), false);
    }
    align.bh_mel_b = get_f32("align.bh_mel.b");
    for (int bi = 0; bi < 4; ++bi) {
        std::string bp = "align.bh." + std::to_string(bi);
        auto &blk = align.bh_blocks[bi];
        blk.norm_w = get_f32(bp + ".nw");
        blk.norm_b = get_f32(bp + ".nb");
        for (int tap = 0; tap < 5; ++tap) {
            blk.conv_taps[tap] = get_q8(bp + ".c." + std::to_string(tap), false);
        }
        blk.conv_b = get_f32(bp + ".c.b");
        blk.pw = get_q8(bp + ".pw", true);
    }
    align.bh_out_w = get_f32("align.bh_out.w");
    align.bh_out_b = get_f32("align.bh_out.b");

    // Precompute RoPE tables (encoder max 2048 frames = ~163s per chunk; decoder max 1024 tokens)
    build_rope_tables(2048, hdr.enc_head_dim, hdr.rope_theta, enc_rope_cos, enc_rope_sin);
    build_rope_tables(1024, hdr.dec_head_dim, hdr.rope_theta, dec_rope_cos, dec_rope_sin);

    return true;
}

} // namespace ct2n
