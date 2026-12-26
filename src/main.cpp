#include "ct2n.h"
#include "audio.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static std::string json_escape(const char *s) {
    if (!s) return "";
    std::string out;
    for (; *s; ++s) {
        unsigned char c = static_cast<unsigned char>(*s);
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

static void print_usage(const char *prog) {
    std::fprintf(stderr,
        "Usage: %s -m <hf-model-dir|model.safetensors> [options] <audio.wav>\n"
        "Options:\n"
        "  -m, --model PATH       Hugging Face model directory or model.safetensors path (required)\n"
        "  -l, --lang CODE        Language code (ar,de,el,en,es,fr,it,ja,ko,nl,pl,pt,vi,zh,auto) [default: en]\n"
        "  --mode MODE            verbatim or clean [default: verbatim]\n"
        "  -t, --threads N        Worker threads [default: 4]\n"
        "  --decode-threads N     Threads for M=1 decode GEMV (0 = auto: 1 on RPi5, N otherwise) [default: 0]\n"
        "  --no-timestamps        Skip alignment heads (text-only)\n"
        "  --no-boundary          CTC timestamps only (skip 10ms boundary head)\n"
        "  --no-dither            Disable input dither\n"
        "  --runs N               Number of benchmark runs (with 1 warmup when N>1) [default: 1]\n"
        "  --json                 Emit JSON output (for benchmark/parity harnesses)\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = nullptr;
    const char *wav_path = nullptr;
    ct2n_params params = ct2n_default_params();
    int runs = 1;
    bool json_out = false;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "-m") == 0 || std::strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((std::strcmp(argv[i], "-l") == 0 || std::strcmp(argv[i], "--lang") == 0) && i + 1 < argc) {
            params.language = argv[++i];
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            params.mode = (std::strcmp(m, "clean") == 0) ? CT2N_MODE_CLEAN : CT2N_MODE_VERBATIM;
        } else if ((std::strcmp(argv[i], "-t") == 0 || std::strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
            params.n_threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--decode-threads") == 0 && i + 1 < argc) {
            params.decode_threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-timestamps") == 0) {
            params.timestamps = 0;
        } else if (std::strcmp(argv[i], "--no-boundary") == 0) {
            params.boundary_refinement = 0;
        } else if (std::strcmp(argv[i], "--no-dither") == 0) {
            params.dither = 0;
        } else if (std::strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--json") == 0) {
            json_out = true;
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-') {
            wav_path = argv[i];
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!model_path || !wav_path) {
        print_usage(argv[0]);
        return 1;
    }

    double t_load_0 = now_ms();
    ct2n_model *model = ct2n_load_model(model_path);
    if (!model) return 1;
    ct2n_context *ctx = ct2n_create_context(model, params.n_threads);
    double load_ms = now_ms() - t_load_0;

    std::vector<float> pcm;
    if (!ct2n::load_wav_16k(wav_path, pcm)) {
        ct2n_free_context(ctx);
        ct2n_free_model(model);
        return 1;
    }

    // Warmup run if benchmarking multiple iterations
    if (runs > 1) {
        ct2n_result warm{};
        ct2n_transcribe_pcm(ctx, pcm.data(), pcm.size(), &params, &warm);
        ct2n_free_result(&warm);
    }

    std::vector<double> times;
    ct2n_result last{};
    for (int r = 0; r < runs; ++r) {
        ct2n_free_result(&last);
        if (ct2n_transcribe_pcm(ctx, pcm.data(), pcm.size(), &params, &last) != 0) {
            std::fprintf(stderr, "ct2n: transcription failed\n");
            ct2n_free_context(ctx);
            ct2n_free_model(model);
            return 1;
        }
        times.push_back(last.timings.total_ms);
    }

    std::vector<double> sorted_t = times;
    std::sort(sorted_t.begin(), sorted_t.end());
    double med_ms = sorted_t[sorted_t.size() / 2];
    double min_ms = sorted_t.front();

    if (json_out) {
        std::printf("{\n");
        std::printf("  \"load_ms\": %.2f,\n", load_ms);
        std::printf("  \"audio_s\": %.3f,\n", last.timings.audio_s);
        std::printf("  \"infer_ms_median\": %.2f,\n", med_ms);
        std::printf("  \"infer_ms_min\": %.2f,\n", min_ms);
        std::printf("  \"rtfx\": %.2f,\n", last.timings.audio_s / (med_ms / 1000.0));
        std::printf("  \"breakdown_ms\": {\n");
        std::printf("    \"frontend\": %.2f,\n", last.timings.frontend_ms);
        std::printf("    \"encoder\": %.2f,\n", last.timings.encoder_ms);
        std::printf("    \"decoder_prefill\": %.2f,\n", last.timings.decoder_prefill_ms);
        std::printf("    \"decoder_decode\": %.2f,\n", last.timings.decoder_decode_ms);
        std::printf("    \"align_ctc\": %.2f,\n", last.timings.align_ctc_ms);
        std::printf("    \"align_boundary\": %.2f\n", last.timings.align_boundary_ms);
        std::printf("  },\n");
        std::printf("  \"n_tokens\": %zu,\n", last.n_tokens);
        std::printf("  \"transcript\": \"%s\",\n", json_escape(last.text).c_str());
        std::printf("  \"words\": [");
        for (size_t i = 0; i < last.n_words; ++i) {
            std::printf("%s{\"text\":\"%s\",\"start\":%.2f,\"end\":%.2f}",
                i ? "," : "", json_escape(last.words[i].text).c_str(),
                last.words[i].start_s, last.words[i].end_s);
        }
        std::printf("]\n}\n");
    } else {
        std::fprintf(stderr,
            "ct2n: load=%.1fms | audio=%.2fs | infer=%.1fms (min=%.1fms) | RTFx=%.2fx | "
            "mel=%.1fms enc=%.1fms prefill=%.1fms dec=%.1fms (%zu tok) ctc=%.1fms bnd=%.1fms\n",
            load_ms, last.timings.audio_s, med_ms, min_ms,
            last.timings.audio_s / (med_ms / 1000.0),
            last.timings.frontend_ms, last.timings.encoder_ms,
            last.timings.decoder_prefill_ms, last.timings.decoder_decode_ms,
            last.n_tokens, last.timings.align_ctc_ms, last.timings.align_boundary_ms);
        std::printf("%s\n", last.text ? last.text : "");
        if (params.timestamps && last.n_words > 0) {
            for (size_t i = 0; i < last.n_words; ++i) {
                std::printf("  [%6.2f -> %6.2f] %s\n",
                    last.words[i].start_s, last.words[i].end_s, last.words[i].text);
            }
        }
    }

    ct2n_free_result(&last);
    ct2n_free_context(ctx);
    ct2n_free_model(model);
    return 0;
}
