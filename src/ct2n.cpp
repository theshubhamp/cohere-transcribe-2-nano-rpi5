#include "ct2n.h"
#include "align.h"
#include "audio.h"
#include "decoder.h"
#include "encoder.h"
#include "model.h"
#include "thread_pool.h"
#include "tokenizer.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct ct2n_model {
    ct2n::Model model;
    ct2n::TokenizerBundle tok;
};

struct ct2n_context {
    const ct2n_model *m = nullptr;
    std::unique_ptr<ct2n::ThreadPool> pool;
    ct2n::EncoderScratch enc_scratch;
    ct2n::EncoderOutput enc_out;
    ct2n::DecoderState dec_state;
    std::vector<float> mel_buf;
};

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static char *dup_cstr(const std::string &s) {
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

extern "C" {

ct2n_params ct2n_default_params(void) {
    ct2n_params p{};
    p.language = "en";
    p.mode = CT2N_MODE_VERBATIM;
    p.timestamps = 1;
    p.boundary_refinement = 1;
    p.n_threads = 4;
    p.decode_threads = 0;
    p.max_tokens = 512;
    p.dither = 1;
    return p;
}

ct2n_model *ct2n_load_model(const char *path) {
    if (!path) return nullptr;
    auto *m = new ct2n_model();
    if (!m->model.load(path)) {
        delete m;
        return nullptr;
    }
    if (!m->tok.load(
            m->model.tok_main_blob, m->model.tok_main_size,
            m->model.tok_align_blob, m->model.tok_align_size,
            m->model.tok_langs_blob, m->model.tok_langs_size)) {
        delete m;
        return nullptr;
    }
    return m;
}

void ct2n_free_model(ct2n_model *model) {
    delete model;
}

ct2n_context *ct2n_create_context(const ct2n_model *model, int n_threads) {
    if (!model) return nullptr;
    auto *ctx = new ct2n_context();
    ctx->m = model;
    ctx->pool = std::make_unique<ct2n::ThreadPool>(n_threads > 0 ? n_threads : 4);
    return ctx;
}

void ct2n_free_context(ct2n_context *ctx) {
    delete ctx;
}

void ct2n_free_result(ct2n_result *r) {
    if (!r) return;
    std::free(r->text);
    if (r->words) {
        for (size_t i = 0; i < r->n_words; ++i) {
            std::free(r->words[i].text);
        }
        std::free(r->words);
    }
    std::free(r->token_ids);
    std::free(r->alignment_error);
    std::memset(r, 0, sizeof(*r));
}

int ct2n_transcribe_pcm(
    ct2n_context *ctx,
    const float *pcm,
    size_t n_samples,
    const ct2n_params *params_in,
    ct2n_result *out
) {
    if (!ctx || !ctx->m || !pcm || n_samples == 0 || !out) return -1;
    std::memset(out, 0, sizeof(*out));
    ct2n_params params = params_in ? *params_in : ct2n_default_params();

    const auto &model = ctx->m->model;
    const auto &tok = ctx->m->tok;
    auto *pool = ctx->pool.get();

    double t_total_0 = now_ms();
    out->timings.audio_s = static_cast<double>(n_samples) / 16000.0;

    // Digital silence check (all near-zero samples)
    float max_abs = 0.0f;
    for (size_t i = 0; i < n_samples; ++i) {
        float v = std::fabs(pcm[i]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs < 1e-6f) {
        out->text = dup_cstr("");
        out->timings.total_ms = now_ms() - t_total_0;
        return 0;
    }

    auto chunks = ct2n::split_audio_chunks_energy(pcm, n_samples);
    out->timings.n_chunks = static_cast<int>(chunks.size());

    std::vector<int32_t> prompt = tok.build_prompt(
        model.hdr, params.language, static_cast<int>(params.mode)
    );

    std::vector<std::string> chunk_texts;
    std::vector<ct2n::WordTimestamp> all_words;
    std::vector<int32_t> all_tokens;
    std::string align_errors;
    double chunk_time_offset_s = 0.0;

    for (const auto &ch : chunks) {
        const float *ch_pcm = pcm + ch.first;
        const size_t ch_len = ch.second - ch.first;

        // 1. Mel frontend
        double t0 = now_ms();
        int T_mel = ct2n::extract_log_mel(
            ch_pcm, ch_len, model.mel_filters,
            model.hdr.preemphasis,
            params.dither ? model.hdr.dither : 0.0f,
            ctx->mel_buf, pool
        );
        double t1 = now_ms();
        out->timings.frontend_ms += (t1 - t0);
        out->timings.n_mel_frames += T_mel;
        if (T_mel <= 0) continue;

        // 2. FastConformer Encoder
        ct2n::run_encoder(
            model, ctx->mel_buf.data(), T_mel,
            params.timestamps != 0,
            ctx->enc_scratch, ctx->enc_out, pool
        );
        double t2 = now_ms();
        out->timings.encoder_ms += (t2 - t1);
        out->timings.n_enc_frames += ctx->enc_out.T_enc;

        // 3. GQA Decoder (batched prompt prefill + greedy decode)
        int dec_threads = params.decode_threads;
#ifdef CT2N_TARGET_RPI5
        if (dec_threads <= 0) {
            // On BCM2712 LPDDR4X-4267, a single core's streaming LDNP GEMV saturates DRAM at 13.1 GB/s
            // with zero DRAM row-buffer contention and zero thread-barrier overhead (10% faster than 2T, 28% faster than 4T!)
            dec_threads = 1;
        }
#endif
        ct2n::DecoderTimings dt{};
        auto gen = ct2n::run_decoder(
            model, ctx->enc_out.last_hidden.data(), ctx->enc_out.T_enc,
            prompt, params.max_tokens > 0 ? params.max_tokens : 512,
            dec_threads,
            ctx->dec_state, &dt, pool
        );
        out->timings.encoder_ms += dt.cross_kv_ms;
        out->timings.decoder_prefill_ms += dt.prefill_ms;
        out->timings.decoder_decode_ms += dt.decode_ms;
        out->timings.n_tokens_generated += static_cast<int>(gen.size());

        std::string text = tok.main_tok.decode(gen.data(), gen.size(), true);
        if (!text.empty()) chunk_texts.push_back(text);
        all_tokens.insert(all_tokens.end(), gen.begin(), gen.end());

        // 4. Alignment heads (word-level timestamps)
        if (params.timestamps && !text.empty()) {
            ct2n::AlignTimings at{};
            auto al = ct2n::run_alignment(
                model, tok, text, gen, params.language,
                ctx->enc_out.hidden_l8.data(),
                params.boundary_refinement ? ctx->enc_out.hidden_l18.data() : nullptr,
                ctx->enc_out.T_enc,
                ctx->mel_buf.data(), T_mel,
                params.boundary_refinement != 0,
                &at, pool
            );
            out->timings.align_ctc_ms += at.ctc_ms;
            out->timings.align_boundary_ms += at.boundary_ms;
            for (auto &w : al.words) {
                w.start_s = std::round((chunk_time_offset_s + w.start_s) * 100.0) / 100.0;
                w.end_s = std::round((chunk_time_offset_s + w.end_s) * 100.0) / 100.0;
                all_words.push_back(std::move(w));
            }
            if (!al.error.empty()) {
                if (!align_errors.empty()) align_errors += " ";
                align_errors += al.error;
            }
        }

        chunk_time_offset_s += static_cast<double>(T_mel) * (160.0 / 16000.0);
    }

    // Join chunks (no space for zh/ja or auto-detected CJK)
    std::string joined_raw;
    for (const auto &s : chunk_texts) joined_raw += s;
    bool no_space = false;
    if (params.language && (std::strcmp(params.language, "zh") == 0 || std::strcmp(params.language, "ja") == 0)) {
        no_space = true;
    } else if (!params.language || params.language[0] == '\0' || std::strcmp(params.language, "auto") == 0) {
        no_space = ct2n::TokenizerBundle::is_cjk_or_japanese_script(joined_raw);
    }

    std::string full_text;
    for (size_t i = 0; i < chunk_texts.size(); ++i) {
        if (i > 0 && !no_space) full_text.push_back(' ');
        full_text += chunk_texts[i];
    }

    out->text = dup_cstr(full_text);
    if (!all_words.empty()) {
        out->n_words = all_words.size();
        out->words = static_cast<ct2n_word *>(std::calloc(all_words.size(), sizeof(ct2n_word)));
        for (size_t i = 0; i < all_words.size(); ++i) {
            out->words[i].text = dup_cstr(all_words[i].text);
            out->words[i].start_s = all_words[i].start_s;
            out->words[i].end_s = all_words[i].end_s;
        }
    }
    if (!all_tokens.empty()) {
        out->n_tokens = all_tokens.size();
        out->token_ids = static_cast<int32_t *>(std::malloc(all_tokens.size() * sizeof(int32_t)));
        std::memcpy(out->token_ids, all_tokens.data(), all_tokens.size() * sizeof(int32_t));
    }
    if (!align_errors.empty()) {
        out->alignment_error = dup_cstr(align_errors);
    }
    out->timings.total_ms = now_ms() - t_total_0;
    return 0;
}

int ct2n_transcribe_wav(
    ct2n_context *ctx,
    const char *wav_path,
    const ct2n_params *params,
    ct2n_result *out_result
) {
    if (!wav_path) return -1;
    std::vector<float> pcm;
    if (!ct2n::load_wav_16k(wav_path, pcm)) return -2;
    return ct2n_transcribe_pcm(ctx, pcm.data(), pcm.size(), params, out_result);
}

} // extern "C"
