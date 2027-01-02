#include "hf_loader.h"
#include "ct2n_format.h"
#include "thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace ct2n {

namespace {

// ============================================================================
// 1. Minimal RFC 8259 JSON parser (no exceptions, arena-allocated)
// ============================================================================

struct JsonVal {
    enum Type : uint8_t { Null, Bool, Num, Str, Arr, Obj };
    Type type = Null;
    bool b = false;
    double num = 0.0;
    int64_t inum = 0;
    std::string str;
    std::vector<size_t> arr;
    std::vector<std::pair<std::string, size_t>> obj;
};

struct JsonDoc {
    std::vector<JsonVal> nodes;

    const JsonVal *root() const { return nodes.empty() ? nullptr : &nodes[0]; }

    const JsonVal *find(const JsonVal *obj, const char *key) const {
        if (!obj || obj->type != JsonVal::Obj) return nullptr;
        for (const auto &kv : obj->obj) {
            if (kv.first == key) return &nodes[kv.second];
        }
        return nullptr;
    }

    int64_t get_int(const JsonVal *obj, const char *key, int64_t def = 0) const {
        const JsonVal *v = find(obj, key);
        return (v && v->type == JsonVal::Num) ? v->inum : def;
    }

    double get_num(const JsonVal *obj, const char *key, double def = 0.0) const {
        const JsonVal *v = find(obj, key);
        return (v && v->type == JsonVal::Num) ? v->num : def;
    }

    bool get_bool(const JsonVal *obj, const char *key, bool def = false) const {
        const JsonVal *v = find(obj, key);
        return (v && v->type == JsonVal::Bool) ? v->b : def;
    }

    std::string get_str(const JsonVal *obj, const char *key, const char *def = "") const {
        const JsonVal *v = find(obj, key);
        return (v && v->type == JsonVal::Str) ? v->str : std::string(def);
    }
};

struct JsonParser {
    const char *p;
    const char *end;
    JsonDoc &doc;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t &out) {
        if (p + 4 > end) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(p[i]);
            if (h < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        p += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string &out) {
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p >= end) return false;
            char esc = *p++;
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!parse_hex4(u1)) return false;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                        const char *saved = p;
                        p += 2;
                        uint32_t u2 = 0;
                        if (parse_hex4(u2) && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                            uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                            append_utf8(out, cp);
                            break;
                        }
                        p = saved;
                    }
                    append_utf8(out, u1);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    size_t parse_value(int depth) {
        if (depth > 64) return SIZE_MAX;
        skip_ws();
        if (p >= end) return SIZE_MAX;

        size_t idx = doc.nodes.size();
        doc.nodes.emplace_back();
        char c = *p;

        if (c == '"') {
            doc.nodes[idx].type = JsonVal::Str;
            if (!parse_string(doc.nodes[idx].str)) return SIZE_MAX;
            return idx;
        }
        if (c == '{') {
            ++p;
            doc.nodes[idx].type = JsonVal::Obj;
            skip_ws();
            if (p < end && *p == '}') { ++p; return idx; }
            while (p < end) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return SIZE_MAX;
                skip_ws();
                if (p >= end || *p != ':') return SIZE_MAX;
                ++p;
                size_t val_idx = parse_value(depth + 1);
                if (val_idx == SIZE_MAX) return SIZE_MAX;
                doc.nodes[idx].obj.emplace_back(std::move(key), val_idx);
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return idx; }
                return SIZE_MAX;
            }
            return SIZE_MAX;
        }
        if (c == '[') {
            ++p;
            doc.nodes[idx].type = JsonVal::Arr;
            skip_ws();
            if (p < end && *p == ']') { ++p; return idx; }
            while (p < end) {
                size_t elem_idx = parse_value(depth + 1);
                if (elem_idx == SIZE_MAX) return SIZE_MAX;
                doc.nodes[idx].arr.push_back(elem_idx);
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return idx; }
                return SIZE_MAX;
            }
            return SIZE_MAX;
        }
        if (c == 't' && p + 4 <= end && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            doc.nodes[idx].type = JsonVal::Bool;
            doc.nodes[idx].b = true;
            return idx;
        }
        if (c == 'f' && p + 5 <= end && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            doc.nodes[idx].type = JsonVal::Bool;
            doc.nodes[idx].b = false;
            return idx;
        }
        if (c == 'n' && p + 4 <= end && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            doc.nodes[idx].type = JsonVal::Null;
            return idx;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char *start = p;
            if (*p == '-') ++p;
            bool is_float = false;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') {
                is_float = true;
                ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                is_float = true;
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string tmp(start, static_cast<size_t>(p - start));
            doc.nodes[idx].type = JsonVal::Num;
            char *ep = nullptr;
            doc.nodes[idx].num = std::strtod(tmp.c_str(), &ep);
            doc.nodes[idx].inum = is_float
                ? static_cast<int64_t>(doc.nodes[idx].num)
                : std::strtoll(tmp.c_str(), &ep, 10);
            return idx;
        }
        return SIZE_MAX;
    }
};

static bool parse_json_str(const char *data, size_t len, JsonDoc &doc) {
    doc.nodes.clear();
    doc.nodes.reserve(len / 24 + 64);
    JsonParser parser{data, data + len, doc};
    return parser.parse_value(0) != SIZE_MAX;
}

static bool read_file_bytes(const std::string &path, std::string &out) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    long sz = std::ftell(f);
    if (sz < 0) { std::fclose(f); return false; }
    std::rewind(f);
    out.resize(static_cast<size_t>(sz));
    size_t rd = (sz > 0) ? std::fread(out.data(), 1, static_cast<size_t>(sz), f) : 0;
    std::fclose(f);
    return rd == static_cast<size_t>(sz);
}

static bool parse_json_file(const std::string &path, JsonDoc &doc) {
    std::string raw;
    if (!read_file_bytes(path, raw)) return false;
    return parse_json_str(raw.data(), raw.size(), doc);
}

// ============================================================================
// 2. Zero-copy mmap Safetensors reader (BF16, F16, F32)
// ============================================================================

enum class SfDtype : uint8_t { Unknown, BF16, F16, F32, I64 };

struct SfTensorInfo {
    SfDtype dtype = SfDtype::Unknown;
    std::vector<int64_t> shape;
    size_t data_off = 0; // relative to data_base
    size_t nbytes = 0;
};

struct SafetensorsFile {
    int fd = -1;
    void *mmap_ptr = nullptr;
    size_t mmap_size = 0;
    const uint8_t *data_base = nullptr;
    size_t data_size = 0;
    std::unordered_map<std::string, SfTensorInfo> tensors;

    ~SafetensorsFile() {
        if (mmap_ptr && mmap_ptr != MAP_FAILED) munmap(mmap_ptr, mmap_size);
        if (fd >= 0) close(fd);
    }

    bool open_file(const std::string &path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) return false;
        mmap_size = static_cast<size_t>(st.st_size);
        mmap_ptr = mmap(nullptr, mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mmap_ptr == MAP_FAILED) { mmap_ptr = nullptr; return false; }

        const uint8_t *base = static_cast<const uint8_t *>(mmap_ptr);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (hdr_len == 0 || 8 + hdr_len > mmap_size || hdr_len > (128ull << 20)) return false;

        data_base = base + 8 + hdr_len;
        data_size = mmap_size - (8 + hdr_len);

        JsonDoc hdr_doc;
        if (!parse_json_str(reinterpret_cast<const char *>(base + 8), static_cast<size_t>(hdr_len), hdr_doc)) {
            return false;
        }
        const JsonVal *root = hdr_doc.root();
        if (!root || root->type != JsonVal::Obj) return false;

        tensors.reserve(root->obj.size() * 2);
        for (const auto &kv : root->obj) {
            if (kv.first == "__metadata__") continue;
            const JsonVal *entry = &hdr_doc.nodes[kv.second];
            if (entry->type != JsonVal::Obj) continue;

            SfTensorInfo info{};
            std::string dt = hdr_doc.get_str(entry, "dtype");
            if (dt == "BF16") info.dtype = SfDtype::BF16;
            else if (dt == "F16") info.dtype = SfDtype::F16;
            else if (dt == "F32") info.dtype = SfDtype::F32;
            else if (dt == "I64") info.dtype = SfDtype::I64;

            const JsonVal *sh = hdr_doc.find(entry, "shape");
            if (sh && sh->type == JsonVal::Arr) {
                for (size_t idx : sh->arr) info.shape.push_back(hdr_doc.nodes[idx].inum);
            }
            const JsonVal *offs = hdr_doc.find(entry, "data_offsets");
            if (!offs || offs->type != JsonVal::Arr || offs->arr.size() != 2) return false;
            size_t b0 = static_cast<size_t>(hdr_doc.nodes[offs->arr[0]].inum);
            size_t b1 = static_cast<size_t>(hdr_doc.nodes[offs->arr[1]].inum);
            if (b1 < b0 || b1 > data_size) return false;
            info.data_off = b0;
            info.nbytes = b1 - b0;
            tensors.emplace(kv.first, std::move(info));
        }
        return !tensors.empty();
    }

    // Lookup supporting both raw Hub keys ("encoder.*") and save_pretrained() keys ("model.encoder.*")
    const SfTensorInfo *find(const std::string &key) const {
        auto it = tensors.find(key);
        if (it != tensors.end()) return &it->second;
        it = tensors.find("model." + key);
        if (it != tensors.end()) return &it->second;
        return nullptr;
    }

    static inline float f16_to_f32_scalar(uint16_t h) {
#if defined(__aarch64__) || defined(__arm64__)
        __fp16 v;
        std::memcpy(&v, &h, 2);
        return static_cast<float>(v);
#else
        uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t f = 0;
        if (exp == 0) {
            if (mant == 0) {
                f = sign;
            } else {
                exp = 127 - 14;
                while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
                mant &= 0x3FFu;
                f = sign | (exp << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float res;
        std::memcpy(&res, &f, 4);
        return res;
#endif
    }

    bool read_f32(const std::string &key, std::vector<float> &out, std::vector<int64_t> *shape_out = nullptr) const {
        const SfTensorInfo *ti = find(key);
        if (!ti) {
            std::fprintf(stderr, "ct2n: missing tensor '%s' in safetensors\n", key.c_str());
            return false;
        }
        size_t n = 1;
        for (int64_t d : ti->shape) n *= static_cast<size_t>(d);
        if (shape_out) *shape_out = ti->shape;
        out.resize(n);
        const uint8_t *src = data_base + ti->data_off;

        if (ti->dtype == SfDtype::F32) {
            if (ti->nbytes != n * 4) return false;
            std::memcpy(out.data(), src, n * 4);
            return true;
        }
        if (ti->dtype == SfDtype::BF16) {
            if (ti->nbytes != n * 2) return false;
            const uint16_t *s16 = reinterpret_cast<const uint16_t *>(src);
            uint32_t *d32 = reinterpret_cast<uint32_t *>(out.data());
            size_t i = 0;
#if defined(__aarch64__) || defined(__arm64__)
            for (; i + 8 <= n; i += 8) {
                uint16x8_t v = vld1q_u16(s16 + i);
                uint32x4_t lo = vshll_n_u16(vget_low_u16(v), 16);
                uint32x4_t hi = vshll_n_u16(vget_high_u16(v), 16);
                vst1q_u32(d32 + i, lo);
                vst1q_u32(d32 + i + 4, hi);
            }
#endif
            for (; i < n; ++i) d32[i] = static_cast<uint32_t>(s16[i]) << 16;
            return true;
        }
        if (ti->dtype == SfDtype::F16) {
            if (ti->nbytes != n * 2) return false;
            const uint16_t *s16 = reinterpret_cast<const uint16_t *>(src);
            size_t i = 0;
#if defined(__aarch64__) || defined(__arm64__)
            for (; i + 8 <= n; i += 8) {
                float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(s16 + i));
                vst1q_f32(out.data() + i, vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(out.data() + i + 4, vcvt_f32_f16(vget_high_f16(h)));
            }
#endif
            for (; i < n; ++i) out[i] = f16_to_f32_scalar(s16[i]);
            return true;
        }
        std::fprintf(stderr, "ct2n: unsupported dtype for tensor '%s'\n", key.c_str());
        return false;
    }
};

// ============================================================================
// 3. Exact Slaney FP32 Mel Filterbank [n_mels, n_fft/2 + 1]
//    Matches transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney")
// ============================================================================

static double hertz_to_mel_slaney(double freq) {
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = 15.0;
    const double logstep = 27.0 / std::log(6.4);
    if (freq >= min_log_hz) {
        return min_log_mel + std::log(freq / min_log_hz) * logstep;
    }
    return 3.0 * freq / 200.0;
}

static double mel_to_hertz_slaney(double mel) {
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = 15.0;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return min_log_hz * std::exp(logstep * (mel - min_log_mel));
    }
    return 200.0 * mel / 3.0;
}

static std::vector<float> build_slaney_mel_filters(int n_fft, int n_mels, int sample_rate) {
    const int n_bins = n_fft / 2 + 1;
    const double mel_min = hertz_to_mel_slaney(0.0);
    const double mel_max = hertz_to_mel_slaney(static_cast<double>(sample_rate) * 0.5);

    std::vector<double> filter_freqs(static_cast<size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        double m = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
        filter_freqs[i] = mel_to_hertz_slaney(m);
    }

    std::vector<double> fft_freqs(static_cast<size_t>(n_bins));
    const double nyq = static_cast<double>(sample_rate / 2);
    for (int b = 0; b < n_bins; ++b) {
        fft_freqs[b] = nyq * static_cast<double>(b) / static_cast<double>(n_bins - 1);
    }

    // Stored transposed [n_mels, n_bins] to match proc.feature_extractor.mel_filters
    std::vector<float> fb(static_cast<size_t>(n_mels) * n_bins, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        double f_left = filter_freqs[m];
        double f_center = filter_freqs[m + 1];
        double f_right = filter_freqs[m + 2];
        double d_left = f_center - f_left;
        double d_right = f_right - f_center;
        double enorm = 2.0 / (f_right - f_left);
        float *row = fb.data() + static_cast<size_t>(m) * n_bins;
        for (int b = 0; b < n_bins; ++b) {
            double f = fft_freqs[b];
            double down = (f - f_left) / d_left;
            double up = (f_right - f) / d_right;
            double tri = std::max(0.0, std::min(down, up));
            // Cast triangle to float32 before applying Slaney enorm (exact match to HF audio_utils)
            float tri_f32 = static_cast<float>(tri);
            row[b] = static_cast<float>(static_cast<double>(tri_f32) * enorm);
        }
    }
    return fb;
}

// ============================================================================
// 4. BPE tokenizer JSON -> compact binary blob for in-memory model arena
// ============================================================================

template <typename T>
static inline void push_pod(std::vector<uint8_t> &buf, const T &val) {
    size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &val, sizeof(T));
}

static bool encode_tokenizer_blob(
    const std::string &tok_json_path,
    bool is_alignment,
    std::vector<uint8_t> &out_blob,
    std::unordered_map<std::string, int32_t> &vocab_out
) {
    JsonDoc doc;
    if (!parse_json_file(tok_json_path, doc)) {
        std::fprintf(stderr, "ct2n: failed to parse tokenizer %s\n", tok_json_path.c_str());
        return false;
    }
    const JsonVal *root = doc.root();
    const JsonVal *model = doc.find(root, "model");
    const JsonVal *vocab_obj = doc.find(model, "vocab");
    if (!vocab_obj || vocab_obj->type != JsonVal::Obj) return false;

    vocab_out.clear();
    vocab_out.reserve(vocab_obj->obj.size() * 2);
    for (const auto &kv : vocab_obj->obj) {
        vocab_out[kv.first] = static_cast<int32_t>(doc.nodes[kv.second].inum);
    }

    std::unordered_set<int32_t> special_ids;
    const JsonVal *added = doc.find(root, "added_tokens");
    if (added && added->type == JsonVal::Arr) {
        for (size_t idx : added->arr) {
            const JsonVal *t = &doc.nodes[idx];
            int32_t tid = static_cast<int32_t>(doc.get_int(t, "id", -1));
            std::string content = doc.get_str(t, "content");
            if (doc.get_bool(t, "special", false)) special_ids.insert(tid);
            if (!content.empty() && vocab_out.find(content) == vocab_out.end()) {
                vocab_out[content] = tid;
            }
        }
    }

    int32_t max_id = 0;
    std::vector<std::pair<int32_t, std::string>> entries;
    entries.reserve(vocab_out.size());
    std::unordered_map<int32_t, std::string> id_to_piece;
    id_to_piece.reserve(vocab_out.size() * 2);
    for (const auto &kv : vocab_out) {
        if (kv.second > max_id) max_id = kv.second;
        id_to_piece[kv.second] = kv.first;
    }
    for (const auto &kv : id_to_piece) entries.emplace_back(kv.first, kv.second);
    std::sort(entries.begin(), entries.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });

    struct MergeTriple { int32_t a, b, ab; };
    std::vector<MergeTriple> merges;
    const JsonVal *merges_arr = doc.find(model, "merges");
    if (merges_arr && merges_arr->type == JsonVal::Arr) {
        merges.reserve(merges_arr->arr.size());
        for (size_t idx : merges_arr->arr) {
            const JsonVal *mv = &doc.nodes[idx];
            std::string sa, sb;
            if (mv->type == JsonVal::Arr && mv->arr.size() == 2) {
                sa = doc.nodes[mv->arr[0]].str;
                sb = doc.nodes[mv->arr[1]].str;
            } else if (mv->type == JsonVal::Str) {
                size_t sp = mv->str.find(' ');
                if (sp == std::string::npos) continue;
                sa = mv->str.substr(0, sp);
                sb = mv->str.substr(sp + 1);
            } else {
                continue;
            }
            auto ia = vocab_out.find(sa);
            auto ib = vocab_out.find(sb);
            auto iab = vocab_out.find(sa + sb);
            if (ia != vocab_out.end() && ib != vocab_out.end() && iab != vocab_out.end()) {
                merges.push_back({ia->second, ib->second, iab->second});
            }
        }
    }

    out_blob.clear();
    out_blob.reserve(entries.size() * 16 + merges.size() * 12 + 64);
    push_pod<uint32_t>(out_blob, static_cast<uint32_t>(max_id + 1));
    push_pod<uint32_t>(out_blob, static_cast<uint32_t>(entries.size()));
    push_pod<uint32_t>(out_blob, static_cast<uint32_t>(merges.size()));
    push_pod<uint32_t>(out_blob, is_alignment ? 1u : 0u);

    for (const auto &e : entries) {
        push_pod<int32_t>(out_blob, e.first);
        uint8_t is_sp = special_ids.count(e.first) ? 1 : 0;
        uint16_t blen = static_cast<uint16_t>(e.second.size());
        push_pod<uint8_t>(out_blob, is_sp);
        push_pod<uint16_t>(out_blob, blen);
        out_blob.insert(out_blob.end(), e.second.begin(), e.second.end());
    }
    for (const auto &m : merges) {
        push_pod<int32_t>(out_blob, m.a);
        push_pod<int32_t>(out_blob, m.b);
        push_pod<int32_t>(out_blob, m.ab);
    }
    return true;
}

// ============================================================================
// 5. Quantization packing (PACK_Q8_8x4) + NEON FP32 matmul for encoder_bridge
// ============================================================================

static void pack_q8_8x4_f32(
    const float *w_f32, int N, int K, float scale_mul,
    std::vector<uint8_t> &packed_bytes,
    std::vector<uint8_t> &scales_bytes
) {
    const int N_pad = (N + 7) & ~7;
    const int K_pad = (K + 3) & ~3;
    const int n_panels = N_pad / 8;
    const int k_chunks = K_pad / 4;

    packed_bytes.assign(static_cast<size_t>(N_pad) * K_pad, 0);
    scales_bytes.assign(static_cast<size_t>(N_pad) * sizeof(float), 0);
    int8_t *dst_q = reinterpret_cast<int8_t *>(packed_bytes.data());
    float *dst_s = reinterpret_cast<float *>(scales_bytes.data());

    for (int n = N; n < N_pad; ++n) dst_s[n] = 1.0f * scale_mul;

    std::vector<int8_t> row_q(static_cast<size_t>(K_pad), 0);
    for (int n = 0; n < N; ++n) {
        const float *row = w_f32 + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        int k = 0;
#if defined(__aarch64__) || defined(__arm64__)
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        for (; k + 8 <= K; k += 8) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(row + k)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(row + k + 4)));
        }
        amax = vmaxvq_f32(vmaxq_f32(m0, m1));
#endif
        for (; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));

        const bool nz = (amax > 1e-12f);
        const float sc = nz ? (amax / 127.0f) : 1.0f;
        const float inv = nz ? (127.0f / amax) : 0.0f;
        dst_s[n] = sc * scale_mul;

        k = 0;
#if defined(__aarch64__) || defined(__arm64__)
        float32x4_t vinv = vdupq_n_f32(inv);
        int8x16_t vmin_q = vdupq_n_s8(-127);
        int8x16_t vmax_q = vdupq_n_s8(127);
        for (; k + 16 <= K; k += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k +  8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + k + 12), vinv));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t b = vmaxq_s8(vminq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vmax_q), vmin_q);
            vst1q_s8(row_q.data() + k, b);
        }
#endif
        for (; k < K; ++k) {
            int v = static_cast<int>(std::nearbyintf(row[k] * inv));
            row_q[k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
        for (int kp = K; kp < K_pad; ++kp) row_q[kp] = 0;

        // Scatter into [p, k4, r, 0..3]
        const int p = n >> 3;
        const int r = n & 7;
        int8_t *panel_base = dst_q + static_cast<size_t>(p) * k_chunks * 32 + r * 4;
        for (int k4 = 0; k4 < k_chunks; ++k4) {
            std::memcpy(panel_base + static_cast<size_t>(k4) * 32, row_q.data() + k4 * 4, 4);
        }
    }
    (void)n_panels;
}

// Pack FP32 [N, K] weight matrix into symmetric 6-bit Q6_sym_G128 blocks (6.125 bpw):
// [N_pad/8, K/128] contiguous 784-byte blocks (1:1 aligned with K=128 activation groups!):
//   bytes [  0..767]: 16 pairs x 48B: [16B nib_a][16B nib_b][16B hi2_ab]
//                     Stored u = q + 32 in [1..63] (q in [-31..31]):
//                       nib_a[r*4+j] = (u[r, k4_a+j] & 0xF) | ((u[r+4, k4_a+j] & 0xF) << 4)
//                       nib_b[r*4+j] = (u[r, k4_b+j] & 0xF) | ((u[r+4, k4_b+j] & 0xF) << 4)
//                       hi2  [r*4+j] = (ha_hi << 6) | (ha_lo << 4) | (hb_lo << 2) | (hb_hi)
//   bytes [768..783]: 8x FP16 scales
static void pack_q6_8x128_f32(
    const float *w_f32, int N, int K,
    std::vector<uint8_t> &q6_out
) {
    const int N_pad = (N + 7) & ~7;
    const int n_panels = N_pad / 8;
    const int n_groups = K / 128;
    q6_out.assign(static_cast<size_t>(n_panels) * n_groups * 784, 0);

    for (int p = 0; p < n_panels; ++p) {
        for (int g = 0; g < n_groups; ++g) {
            uint8_t *blk = q6_out.data() + (static_cast<size_t>(p) * n_groups + g) * 784;
            uint8_t u8r[8][128];
            uint16_t sc16[8];

            for (int r = 0; r < 8; ++r) {
                int n = p * 8 + r;
                if (n >= N) {
                    std::memset(u8r[r], 32, 128);
                    sc16[r] = 0;
                    continue;
                }
                const float *row = w_f32 + static_cast<size_t>(n) * K + g * 128;
                float amax = 0.0f;
                int k = 0;
#if defined(__aarch64__) || defined(__arm64__)
                float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
                for (; k + 8 <= 128; k += 8) {
                    m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(row + k)));
                    m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(row + k + 4)));
                }
                amax = vmaxvq_f32(vmaxq_f32(m0, m1));
#endif
                for (; k < 128; ++k) amax = std::max(amax, std::fabs(row[k]));

                float scale = (amax > 1e-12f) ? (amax / 31.0f) : 0.0f;
                __fp16 hs = static_cast<__fp16>(scale);
                std::memcpy(&sc16[r], &hs, 2);
                float sf = static_cast<float>(hs);
                float inv = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;
                for (int j = 0; j < 128; ++j) {
                    int v = static_cast<int>(std::nearbyintf(row[j] * inv));
                    v = std::max(-31, std::min(31, v));
                    u8r[r][j] = static_cast<uint8_t>(v + 32);
                }
            }

            // Pack 16 pairs x 48 bytes: [16B nib_a][16B nib_b][16B hi2]
            for (int pr = 0; pr < 16; ++pr) {
                uint8_t *dst = blk + pr * 48;
                const int ka = pr * 8;
                const int kb = ka + 4;
                for (int r = 0; r < 4; ++r) {
                    for (int j = 0; j < 4; ++j) {
                        uint8_t ua_lo = u8r[r    ][ka + j];
                        uint8_t ua_hi = u8r[r + 4][ka + j];
                        uint8_t ub_lo = u8r[r    ][kb + j];
                        uint8_t ub_hi = u8r[r + 4][kb + j];
                        dst[ 0 + r * 4 + j] = static_cast<uint8_t>((ua_lo & 0x0F) | ((ua_hi & 0x0F) << 4));
                        dst[16 + r * 4 + j] = static_cast<uint8_t>((ub_lo & 0x0F) | ((ub_hi & 0x0F) << 4));
                        uint8_t ha_lo = (ua_lo >> 4) & 0x03;
                        uint8_t ha_hi = (ua_hi >> 4) & 0x03;
                        uint8_t hb_lo = (ub_lo >> 4) & 0x03;
                        uint8_t hb_hi = (ub_hi >> 4) & 0x03;
                        dst[32 + r * 4 + j] = static_cast<uint8_t>(
                            (ha_hi << 6) | (ha_lo << 4) | (hb_lo << 2) | hb_hi
                        );
                    }
                }
            }
            std::memcpy(blk + 768, sc16, 16);
        }
    }
}

// Fast FP32 matrix multiply C[M, N] = A[M, K] @ B[K, N] (used for W_k/W_v @ W_bridge)
static void matmul_f32_nn(const float *A, const float *B, float *C, int M, int N, int K) {
    std::memset(C, 0, static_cast<size_t>(M) * N * sizeof(float));
    for (int i = 0; i < M; ++i) {
        float *ci = C + static_cast<size_t>(i) * N;
        const float *ai = A + static_cast<size_t>(i) * K;
        for (int k = 0; k < K; ++k) {
            const float a = ai[k];
            const float *bk = B + static_cast<size_t>(k) * N;
            int j = 0;
#if defined(__aarch64__) || defined(__arm64__)
            float32x4_t va = vdupq_n_f32(a);
            for (; j + 16 <= N; j += 16) {
                vst1q_f32(ci + j +  0, vfmaq_f32(vld1q_f32(ci + j +  0), vld1q_f32(bk + j +  0), va));
                vst1q_f32(ci + j +  4, vfmaq_f32(vld1q_f32(ci + j +  4), vld1q_f32(bk + j +  4), va));
                vst1q_f32(ci + j +  8, vfmaq_f32(vld1q_f32(ci + j +  8), vld1q_f32(bk + j +  8), va));
                vst1q_f32(ci + j + 12, vfmaq_f32(vld1q_f32(ci + j + 12), vld1q_f32(bk + j + 12), va));
            }
#endif
            for (; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

// ============================================================================
// 6. Tensor container builder -> .ct2n binary stream or memory buffer
// ============================================================================

struct TensorEntry {
    std::string name;
    uint32_t dtype = CT2N_DTYPE_F32;
    uint32_t ndim = 0;
    int32_t shape[4] = {0, 0, 0, 0};
    std::vector<uint8_t> raw;
};

struct TensorList {
    std::vector<TensorEntry> items;

    void add_f32(const std::string &name, const float *data, int d0, int d1 = 0, int d2 = 0, int d3 = 0) {
        TensorEntry e;
        e.name = name;
        e.dtype = CT2N_DTYPE_F32;
        int dims[4] = {d0, d1, d2, d3};
        size_t n = 1;
        for (int i = 0; i < 4; ++i) {
            if (dims[i] > 0) {
                e.shape[e.ndim++] = dims[i];
                n *= static_cast<size_t>(dims[i]);
            }
        }
        e.raw.resize(n * sizeof(float));
        std::memcpy(e.raw.data(), data, n * sizeof(float));
        items.push_back(std::move(e));
    }

    void add_u8(const std::string &name, std::vector<uint8_t> blob) {
        TensorEntry e;
        e.name = name;
        e.dtype = CT2N_DTYPE_U8;
        e.ndim = 1;
        e.shape[0] = static_cast<int32_t>(blob.size());
        e.raw = std::move(blob);
        items.push_back(std::move(e));
    }

    void add_q8(const std::string &name, const float *w_f32, int N, int K, float scale_mul = 1.0f) {
        const int N_pad = (N + 7) & ~7;
        const int K_pad = (K + 3) & ~3;
        TensorEntry eq, es;
        eq.name = name + ".q";
        eq.dtype = CT2N_DTYPE_Q8_8X4;
        eq.ndim = 2;
        eq.shape[0] = N_pad;
        eq.shape[1] = K_pad;

        es.name = name + ".s";
        es.dtype = CT2N_DTYPE_F32;
        es.ndim = 1;
        es.shape[0] = N_pad;

        pack_q8_8x4_f32(w_f32, N, K, scale_mul, eq.raw, es.raw);
        items.push_back(std::move(eq));
        items.push_back(std::move(es));
    }

    void add_q6(const std::string &name, const float *w_f32, int N, int K) {
        const int N_pad = (N + 7) & ~7;
        TensorEntry eq;
        eq.name = name + ".q6";
        eq.dtype = CT2N_DTYPE_Q6_8X128;
        eq.ndim = 2;
        eq.shape[0] = N_pad;
        eq.shape[1] = K;
        pack_q6_8x128_f32(w_f32, N, K, eq.raw);
        items.push_back(std::move(eq));
    }
};

static bool build_ct2n_tensors(
    const std::string &hf_dir,
    const std::string &sf_path,
    ct2n_file_header &hdr,
    std::vector<TensorEntry> &all_tensors
) {
    JsonDoc cfg_doc, pcfg_doc;
    if (!parse_json_file(hf_dir + "/config.json", cfg_doc)) {
        std::fprintf(stderr, "ct2n: failed to read %s/config.json\n", hf_dir.c_str());
        return false;
    }
    if (!parse_json_file(hf_dir + "/processor_config.json", pcfg_doc)) {
        std::fprintf(stderr, "ct2n: failed to read %s/processor_config.json\n", hf_dir.c_str());
        return false;
    }

    const JsonVal *cfg = cfg_doc.root();
    const JsonVal *ecfg = cfg_doc.find(cfg, "encoder_config");
    const JsonVal *dcfg = cfg_doc.find(cfg, "decoder_config");
    const JsonVal *acfg = cfg_doc.find(cfg, "alignment_head_config");
    const JsonVal *pcfg = pcfg_doc.root();
    const JsonVal *fcfg = pcfg_doc.find(pcfg, "feature_extractor");
    if (!ecfg || !dcfg || !acfg || !fcfg) {
        std::fprintf(stderr, "ct2n: invalid config.json / processor_config.json schema in %s\n", hf_dir.c_str());
        return false;
    }

    // 1. Tokenizers
    std::vector<uint8_t> tok_main_blob, tok_align_blob;
    std::unordered_map<std::string, int32_t> main_vocab, align_vocab;
    if (!encode_tokenizer_blob(hf_dir + "/tokenizer.json", false, tok_main_blob, main_vocab)) return false;
    if (!encode_tokenizer_blob(hf_dir + "/alignment_tokenizer/tokenizer.json", true, tok_align_blob, align_vocab)) return false;

    auto main_tid = [&](const char *tok) -> int32_t {
        auto it = main_vocab.find(tok);
        return (it != main_vocab.end()) ? it->second : -1;
    };
    auto align_tid = [&](const char *tok) -> int32_t {
        auto it = align_vocab.find(tok);
        return (it != align_vocab.end()) ? it->second : -1;
    };

    // Language list: read from processor_config.json prompt_slots if present, else fallback to the 14 languages
    // (supports save_pretrained() checkpoints where processor_config.json omits prompt_slots!).
    std::vector<std::string> langs;
    const JsonVal *pslots = pcfg_doc.find(pcfg, "prompt_slots");
    const JsonVal *lslot = pcfg_doc.find(pslots, "language");
    const JsonVal *lvals = pcfg_doc.find(lslot, "values");
    if (lvals && lvals->type == JsonVal::Arr && !lvals->arr.empty()) {
        for (size_t idx : lvals->arr) langs.push_back(pcfg_doc.nodes[idx].str);
    } else {
        static const char *kDefaultLangs[] = {
            "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"
        };
        for (const char *code : kDefaultLangs) {
            if (main_vocab.count(std::string("<|") + code + "|>")) {
                langs.emplace_back(code);
            }
        }
    }

    std::vector<uint8_t> lang_blob;
    push_pod<uint32_t>(lang_blob, static_cast<uint32_t>(langs.size()));
    for (const std::string &code : langs) {
        char cb[4] = {0, 0, 0, 0};
        std::memcpy(cb, code.data(), std::min<size_t>(code.size(), 4));
        int32_t tid = main_tid((std::string("<|") + code + "|>").c_str());
        for (int i = 0; i < 4; ++i) lang_blob.push_back(static_cast<uint8_t>(cb[i]));
        push_pod<int32_t>(lang_blob, tid);
    }

    // 2. Open safetensors
    SafetensorsFile sf;
    if (!sf.open_file(sf_path)) {
        std::fprintf(stderr, "ct2n: failed to open safetensors %s\n", sf_path.c_str());
        return false;
    }

    const int n_mel_bins = static_cast<int>(cfg_doc.get_int(ecfg, "num_mel_bins", 128));
    const int n_fft = static_cast<int>(pcfg_doc.get_int(fcfg, "n_fft", 512));
    const int sample_rate = static_cast<int>(pcfg_doc.get_int(fcfg, "sampling_rate", 16000));
    const int enc_layers = static_cast<int>(cfg_doc.get_int(ecfg, "num_hidden_layers", 24));
    const int enc_dim = static_cast<int>(cfg_doc.get_int(ecfg, "hidden_size", 768));
    const int enc_heads = static_cast<int>(cfg_doc.get_int(ecfg, "num_attention_heads", 8));
    const int enc_ffn_dim = static_cast<int>(cfg_doc.get_int(ecfg, "intermediate_size", 2304));
    const int enc_conv_k = static_cast<int>(cfg_doc.get_int(ecfg, "conv_kernel_size", 9));
    const int sub_ch = static_cast<int>(cfg_doc.get_int(ecfg, "subsampling_conv_channels", 256));
    const int sub_factor = static_cast<int>(cfg_doc.get_int(ecfg, "subsampling_factor", 8));
    const float ff_scale = static_cast<float>(cfg_doc.get_num(ecfg, "feed_forward_residual_scale", 0.5));

    const int dec_layers = static_cast<int>(cfg_doc.get_int(dcfg, "num_hidden_layers", 4));
    const int dec_dim = static_cast<int>(cfg_doc.get_int(dcfg, "hidden_size", 1024));
    const int dec_heads = static_cast<int>(cfg_doc.get_int(dcfg, "num_attention_heads", 8));
    const int dec_kv_heads = static_cast<int>(cfg_doc.get_int(dcfg, "num_key_value_heads", 4));
    const int dec_head_dim = static_cast<int>(cfg_doc.get_int(dcfg, "head_dim", 128));
    const int dec_ffn_dim = static_cast<int>(cfg_doc.get_int(dcfg, "intermediate_size", 3072));
    const int vocab_size = static_cast<int>(cfg_doc.get_int(dcfg, "vocab_size", 16384));

    const int ctc_layer = static_cast<int>(cfg_doc.get_int(acfg, "word_timestamp_layer", 8));
    const int ctc_vocab = static_cast<int>(cfg_doc.get_int(acfg, "vocab_size", 14965));
    const int ctc_vocab_pad = (ctc_vocab + 7) & ~7;
    const int bh_layer = static_cast<int>(cfg_doc.get_int(acfg, "word_boundary_layer", 18));
    const int bh_dim = static_cast<int>(cfg_doc.get_int(acfg, "hidden_size", 256));
    const int bh_kernel = static_cast<int>(cfg_doc.get_int(acfg, "kernel_size", 5));
    const JsonVal *dil_arr = cfg_doc.find(acfg, "word_boundary_dilations");
    const int bh_blocks = (dil_arr && dil_arr->type == JsonVal::Arr) ? static_cast<int>(dil_arr->arr.size()) : 4;

    const JsonVal *rope_obj = cfg_doc.find(ecfg, "rope_parameters");
    const float rope_theta = static_cast<float>(cfg_doc.get_num(rope_obj, "rope_theta", 10000.0));

    // Populate header
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic = CT2N_MAGIC;
    hdr.version = CT2N_VERSION;
    hdr.n_mel_bins = n_mel_bins;
    hdr.enc_layers = enc_layers;
    hdr.enc_dim = enc_dim;
    hdr.enc_heads = enc_heads;
    hdr.enc_head_dim = enc_dim / enc_heads;
    hdr.enc_ffn_dim = enc_ffn_dim;
    hdr.enc_conv_kernel = enc_conv_k;
    hdr.sub_channels = sub_ch;
    hdr.sub_factor = sub_factor;
    hdr.dec_layers = dec_layers;
    hdr.dec_dim = dec_dim;
    hdr.dec_heads = dec_heads;
    hdr.dec_kv_heads = dec_kv_heads;
    hdr.dec_head_dim = dec_head_dim;
    hdr.dec_ffn_dim = dec_ffn_dim;
    hdr.vocab_size = vocab_size;
    hdr.align_ctc_layer = ctc_layer;
    hdr.align_ctc_vocab = ctc_vocab;
    hdr.align_ctc_vocab_pad = ctc_vocab_pad;
    hdr.align_ctc_blank_id = align_tid("\xE2\x96\x81");
    hdr.align_bh_layer = bh_layer;
    hdr.align_bh_dim = bh_dim;
    hdr.align_bh_kernel = bh_kernel;
    hdr.align_bh_blocks = bh_blocks;
    hdr.tok_decoder_start = main_tid("\xE2\x96\x81");
    hdr.tok_start_context = main_tid("<|startofcontext|>");
    hdr.tok_start_transcript = main_tid("<|startoftranscript|>");
    hdr.tok_pnc = main_tid("<|pnc|>");
    hdr.tok_verbatim = main_tid("<|verbatim|>");
    hdr.tok_clean = main_tid("<|clean|>");
    hdr.tok_unklang = main_tid("<|unklang|>");
    hdr.tok_eos = main_tid("<|endoftext|>");
    hdr.tok_pad = main_tid("<pad>");
    hdr.rms_norm_eps = static_cast<float>(cfg_doc.get_num(ecfg, "rms_norm_eps", 2.44140625e-10));
    hdr.rope_theta = rope_theta;
    hdr.preemphasis = static_cast<float>(pcfg_doc.get_num(fcfg, "preemphasis", 0.97));
    hdr.dither = static_cast<float>(pcfg_doc.get_num(fcfg, "dither", 1e-5));
    hdr.wb_window_frames = static_cast<int32_t>(pcfg_doc.get_int(pcfg, "word_boundary_window_frames", 48));
    hdr.wb_penalty = static_cast<float>(pcfg_doc.get_num(pcfg, "word_boundary_penalty", 0.05));
    hdr.wb_min_dur_frames = static_cast<int32_t>(pcfg_doc.get_int(pcfg, "word_boundary_min_duration_frames", 6));

    // Prefix tensors (mel + tokenizers + subsampler)
    TensorList prefix;
    {
        auto mel_fb = build_slaney_mel_filters(n_fft, n_mel_bins, sample_rate);
        prefix.add_f32("mel_filters", mel_fb.data(), n_mel_bins, n_fft / 2 + 1);
        prefix.add_u8("tokenizer.main", std::move(tok_main_blob));
        prefix.add_u8("tokenizer.align", std::move(tok_align_blob));
        prefix.add_u8("tokenizer.langs", std::move(lang_blob));

        std::vector<float> tmp;
        if (!sf.read_f32("encoder.pre_encode.conv.0.weight", tmp)) return false;
        prefix.add_f32("sub.conv0.w", tmp.data(), sub_ch, 1, 3, 3);
        if (!sf.read_f32("encoder.pre_encode.conv.0.bias", tmp)) return false;
        prefix.add_f32("sub.conv0.b", tmp.data(), sub_ch);
        if (!sf.read_f32("encoder.pre_encode.conv.2.weight", tmp)) return false;
        prefix.add_f32("sub.conv2.w", tmp.data(), sub_ch, 9);
        if (!sf.read_f32("encoder.pre_encode.conv.2.bias", tmp)) return false;
        prefix.add_f32("sub.conv2.b", tmp.data(), sub_ch);
        if (!sf.read_f32("encoder.pre_encode.conv.3.weight", tmp)) return false;
        prefix.add_q8("sub.conv3", tmp.data(), sub_ch, sub_ch);
        if (!sf.read_f32("encoder.pre_encode.conv.3.bias", tmp)) return false;
        prefix.add_f32("sub.conv3.b", tmp.data(), sub_ch);
        if (!sf.read_f32("encoder.pre_encode.conv.5.weight", tmp)) return false;
        prefix.add_f32("sub.conv5.w", tmp.data(), sub_ch, 9);
        if (!sf.read_f32("encoder.pre_encode.conv.5.bias", tmp)) return false;
        prefix.add_f32("sub.conv5.b", tmp.data(), sub_ch);
        if (!sf.read_f32("encoder.pre_encode.conv.6.weight", tmp)) return false;
        prefix.add_q8("sub.conv6", tmp.data(), sub_ch, sub_ch);
        if (!sf.read_f32("encoder.pre_encode.conv.6.bias", tmp)) return false;
        prefix.add_f32("sub.conv6.b", tmp.data(), sub_ch);
        if (!sf.read_f32("encoder.pre_encode.out.weight", tmp)) return false;
        prefix.add_q8("sub.out", tmp.data(), enc_dim, sub_ch * (n_mel_bins / sub_factor));
        if (!sf.read_f32("encoder.pre_encode.out.bias", tmp)) return false;
        prefix.add_f32("sub.out.b", tmp.data(), enc_dim);
    }

    // Parallel conversion across encoder blocks, decoder layers, and alignment heads!
    const int n_threads = std::max(1, std::min(4, static_cast<int>(std::thread::hardware_concurrency())));
    ThreadPool pool(n_threads);

    std::vector<TensorList> enc_lists(static_cast<size_t>(enc_layers));
    std::vector<uint8_t> enc_ok(static_cast<size_t>(enc_layers), 1);

    pool.parallel_for(enc_layers, 1, [&](int l0, int l1) {
        std::vector<float> a, b, c, w_cat;
        for (int l = l0; l < l1; ++l) {
            std::string p = "encoder.layers." + std::to_string(l);
            std::string op = "enc." + std::to_string(l);
            auto &tl = enc_lists[l];

            auto fail = [&]() { enc_ok[l] = 0; };

            // FFN 1
            if (!sf.read_f32(p + ".norm_feed_forward1.weight", a)) { fail(); return; }
            tl.add_f32(op + ".norm_ff1", a.data(), enc_dim);
            if (!sf.read_f32(p + ".feed_forward1.gate_proj.weight", a) ||
                !sf.read_f32(p + ".feed_forward1.up_proj.weight", b)) { fail(); return; }
            w_cat.resize(a.size() + b.size());
            std::memcpy(w_cat.data(), a.data(), a.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size(), b.data(), b.size() * sizeof(float));
            tl.add_q8(op + ".ff1_gu", w_cat.data(), 2 * enc_ffn_dim, enc_dim);
            if (!sf.read_f32(p + ".feed_forward1.gate_proj.bias", a) ||
                !sf.read_f32(p + ".feed_forward1.up_proj.bias", b)) { fail(); return; }
            w_cat.resize(a.size() + b.size());
            std::memcpy(w_cat.data(), a.data(), a.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size(), b.data(), b.size() * sizeof(float));
            tl.add_f32(op + ".ff1_gu.b", w_cat.data(), 2 * enc_ffn_dim);
            if (!sf.read_f32(p + ".feed_forward1.down_proj.weight", a)) { fail(); return; }
            tl.add_q8(op + ".ff1_down", a.data(), enc_dim, enc_ffn_dim, ff_scale);
            if (!sf.read_f32(p + ".feed_forward1.down_proj.bias", a)) { fail(); return; }
            for (float &v : a) v *= ff_scale;
            tl.add_f32(op + ".ff1_down.b", a.data(), enc_dim);

            // Self-Attention
            if (!sf.read_f32(p + ".norm_self_att.weight", a)) { fail(); return; }
            tl.add_f32(op + ".norm_att", a.data(), enc_dim);
            if (!sf.read_f32(p + ".self_attn.linear_q.weight", a) ||
                !sf.read_f32(p + ".self_attn.linear_k.weight", b) ||
                !sf.read_f32(p + ".self_attn.linear_v.weight", c)) { fail(); return; }
            w_cat.resize(a.size() + b.size() + c.size());
            std::memcpy(w_cat.data(), a.data(), a.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size(), b.data(), b.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size() + b.size(), c.data(), c.size() * sizeof(float));
            tl.add_q8(op + ".att_qkv", w_cat.data(), 3 * enc_dim, enc_dim);
            if (!sf.read_f32(p + ".self_attn.q_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".att_qn", a.data(), hdr.enc_head_dim);
            if (!sf.read_f32(p + ".self_attn.k_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".att_kn", a.data(), hdr.enc_head_dim);
            if (!sf.read_f32(p + ".self_attn.linear_out.weight", a)) { fail(); return; }
            tl.add_q8(op + ".att_out", a.data(), enc_dim, enc_dim);
            if (!sf.read_f32(p + ".self_attn.linear_out.bias", a)) { fail(); return; }
            tl.add_f32(op + ".att_out.b", a.data(), enc_dim);

            // Conv Module (BatchNorm1d folded into depthwise_conv [9, 768])
            if (!sf.read_f32(p + ".norm_conv.weight", a)) { fail(); return; }
            tl.add_f32(op + ".norm_conv", a.data(), enc_dim);
            if (!sf.read_f32(p + ".conv.pointwise_conv1.weight", a)) { fail(); return; }
            tl.add_q8(op + ".conv_pw1", a.data(), 2 * enc_dim, enc_dim);
            if (!sf.read_f32(p + ".conv.pointwise_conv1.bias", a)) { fail(); return; }
            tl.add_f32(op + ".conv_pw1.b", a.data(), 2 * enc_dim);

            std::vector<float> dw_w, dw_b, bn_w, bn_b, bn_mean, bn_var;
            if (!sf.read_f32(p + ".conv.depthwise_conv.weight", dw_w) ||
                !sf.read_f32(p + ".conv.depthwise_conv.bias", dw_b) ||
                !sf.read_f32(p + ".conv.batch_norm.weight", bn_w) ||
                !sf.read_f32(p + ".conv.batch_norm.bias", bn_b) ||
                !sf.read_f32(p + ".conv.batch_norm.running_mean", bn_mean) ||
                !sf.read_f32(p + ".conv.batch_norm.running_var", bn_var)) { fail(); return; }
            std::vector<float> dw_w_folded(static_cast<size_t>(enc_conv_k) * enc_dim);
            std::vector<float> dw_b_folded(static_cast<size_t>(enc_dim));
            for (int ch = 0; ch < enc_dim; ++ch) {
                double s = static_cast<double>(bn_w[ch]) / std::sqrt(static_cast<double>(bn_var[ch]) + 1e-5);
                dw_b_folded[ch] = static_cast<float>((static_cast<double>(dw_b[ch]) - static_cast<double>(bn_mean[ch])) * s + static_cast<double>(bn_b[ch]));
                for (int k = 0; k < enc_conv_k; ++k) {
                    dw_w_folded[static_cast<size_t>(k) * enc_dim + ch] =
                        static_cast<float>(static_cast<double>(dw_w[static_cast<size_t>(ch) * enc_conv_k + k]) * s);
                }
            }
            tl.add_f32(op + ".conv_dw.w", dw_w_folded.data(), enc_conv_k, enc_dim);
            tl.add_f32(op + ".conv_dw.b", dw_b_folded.data(), enc_dim);

            if (!sf.read_f32(p + ".conv.pointwise_conv2.weight", a)) { fail(); return; }
            tl.add_q8(op + ".conv_pw2", a.data(), enc_dim, enc_dim);
            if (!sf.read_f32(p + ".conv.pointwise_conv2.bias", a)) { fail(); return; }
            tl.add_f32(op + ".conv_pw2.b", a.data(), enc_dim);

            // FFN 2
            if (!sf.read_f32(p + ".norm_feed_forward2.weight", a)) { fail(); return; }
            tl.add_f32(op + ".norm_ff2", a.data(), enc_dim);
            if (!sf.read_f32(p + ".feed_forward2.gate_proj.weight", a) ||
                !sf.read_f32(p + ".feed_forward2.up_proj.weight", b)) { fail(); return; }
            w_cat.resize(a.size() + b.size());
            std::memcpy(w_cat.data(), a.data(), a.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size(), b.data(), b.size() * sizeof(float));
            tl.add_q8(op + ".ff2_gu", w_cat.data(), 2 * enc_ffn_dim, enc_dim);
            if (!sf.read_f32(p + ".feed_forward2.gate_proj.bias", a) ||
                !sf.read_f32(p + ".feed_forward2.up_proj.bias", b)) { fail(); return; }
            w_cat.resize(a.size() + b.size());
            std::memcpy(w_cat.data(), a.data(), a.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size(), b.data(), b.size() * sizeof(float));
            tl.add_f32(op + ".ff2_gu.b", w_cat.data(), 2 * enc_ffn_dim);
            if (!sf.read_f32(p + ".feed_forward2.down_proj.weight", a)) { fail(); return; }
            tl.add_q8(op + ".ff2_down", a.data(), enc_dim, enc_ffn_dim, ff_scale);
            if (!sf.read_f32(p + ".feed_forward2.down_proj.bias", a)) { fail(); return; }
            for (float &v : a) v *= ff_scale;
            tl.add_f32(op + ".ff2_down.b", a.data(), enc_dim);
        }
    });
    for (int l = 0; l < enc_layers; ++l) if (!enc_ok[l]) return false;

    std::vector<float> enc_final_norm, w_bridge;
    if (!sf.read_f32("encoder.final_norm.weight", enc_final_norm)) return false;
    if (!sf.read_f32("transf_decoder._decoder.encoder_bridge.weight", w_bridge)) return false;

    // Parallel decoder layers (including algebraic W_k/W_v @ W_bridge fusion)
    std::vector<TensorList> dec_lists(static_cast<size_t>(dec_layers));
    std::vector<uint8_t> dec_ok(static_cast<size_t>(dec_layers), 1);

    pool.parallel_for(dec_layers, 1, [&](int l0, int l1) {
        std::vector<float> a, b, c, w_cat;
        const int kv_dim = dec_kv_heads * dec_head_dim;
        for (int l = l0; l < l1; ++l) {
            std::string p = "transf_decoder._decoder.layers." + std::to_string(l);
            std::string op = "dec." + std::to_string(l);
            auto &tl = dec_lists[l];
            auto fail = [&]() { dec_ok[l] = 0; };

            if (!sf.read_f32(p + ".self_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".self_norm", a.data(), dec_dim);
            if (!sf.read_f32(p + ".self_attention.q_proj.weight", a) ||
                !sf.read_f32(p + ".self_attention.k_proj.weight", b) ||
                !sf.read_f32(p + ".self_attention.v_proj.weight", c)) { fail(); return; }
            w_cat.resize(a.size() + b.size() + c.size());
            std::memcpy(w_cat.data(), a.data(), a.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size(), b.data(), b.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size() + b.size(), c.data(), c.size() * sizeof(float));
            tl.add_q6(op + ".self_qkv", w_cat.data(), dec_dim + 2 * kv_dim, dec_dim);
            if (!sf.read_f32(p + ".self_attention.q_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".self_qn", a.data(), dec_head_dim);
            if (!sf.read_f32(p + ".self_attention.k_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".self_kn", a.data(), dec_head_dim);
            if (!sf.read_f32(p + ".self_attention.o_proj.weight", a)) { fail(); return; }
            tl.add_q6(op + ".self_o", a.data(), dec_dim, dec_dim);

            if (!sf.read_f32(p + ".cross_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".cross_norm", a.data(), dec_dim);
            if (!sf.read_f32(p + ".cross_attention.q_proj.weight", a)) { fail(); return; }
            tl.add_q6(op + ".cross_q", a.data(), dec_dim, dec_dim);
            if (!sf.read_f32(p + ".cross_attention.k_proj.weight", a) ||
                !sf.read_f32(p + ".cross_attention.v_proj.weight", b)) { fail(); return; }
            // Algebraic fusion: [dec_dim, dec_dim] @ [dec_dim, enc_dim] -> [dec_dim, enc_dim]
            w_cat.resize(static_cast<size_t>(2 * dec_dim) * enc_dim);
            matmul_f32_nn(a.data(), w_bridge.data(), w_cat.data(), dec_dim, enc_dim, dec_dim);
            matmul_f32_nn(b.data(), w_bridge.data(), w_cat.data() + static_cast<size_t>(dec_dim) * enc_dim, dec_dim, enc_dim, dec_dim);
            tl.add_q8(op + ".cross_kv", w_cat.data(), 2 * dec_dim, enc_dim);
            if (!sf.read_f32(p + ".cross_attention.q_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".cross_qn", a.data(), dec_head_dim);
            if (!sf.read_f32(p + ".cross_attention.k_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".cross_kn", a.data(), dec_head_dim);
            if (!sf.read_f32(p + ".cross_attention.o_proj.weight", a)) { fail(); return; }
            tl.add_q6(op + ".cross_o", a.data(), dec_dim, dec_dim);

            if (!sf.read_f32(p + ".ffn_norm.weight", a)) { fail(); return; }
            tl.add_f32(op + ".ffn_norm", a.data(), dec_dim);
            if (!sf.read_f32(p + ".ffn.gate_proj.weight", a) ||
                !sf.read_f32(p + ".ffn.up_proj.weight", b)) { fail(); return; }
            w_cat.resize(a.size() + b.size());
            std::memcpy(w_cat.data(), a.data(), a.size() * sizeof(float));
            std::memcpy(w_cat.data() + a.size(), b.data(), b.size() * sizeof(float));
            tl.add_q6(op + ".ffn_gu", w_cat.data(), 2 * dec_ffn_dim, dec_dim);
            if (!sf.read_f32(p + ".ffn.down_proj.weight", a)) { fail(); return; }
            tl.add_q6(op + ".ffn_down", a.data(), dec_dim, dec_ffn_dim);
        }
    });
    for (int l = 0; l < dec_layers; ++l) if (!dec_ok[l]) return false;

    // Tail tensors (dec final + tied embed + alignment heads)
    TensorList tail;
    {
        std::vector<float> tmp, tap_buf;
        if (!sf.read_f32("transf_decoder._decoder.final_norm.weight", tmp)) return false;
        tail.add_f32("dec.final_norm", tmp.data(), dec_dim);
        if (!sf.read_f32("transf_decoder._decoder.embedding.token_embedding.weight", tmp)) return false;
        tail.add_q6("dec.embed_proj", tmp.data(), vocab_size, dec_dim);

        // CTC head
        if (!sf.read_f32("aux_ctc.heads.8.net.1.weight", tmp)) return false;
        tail.add_q8("align.ctc", tmp.data(), ctc_vocab, enc_dim);
        if (!sf.read_f32("aux_ctc.heads.8.net.1.bias", tmp)) return false;
        tmp.resize(static_cast<size_t>(ctc_vocab_pad), 0.0f);
        tail.add_f32("align.ctc.b", tmp.data(), ctc_vocab_pad);

        // Boundary head
        if (!sf.read_f32("aux_ctc.boundary_head.enc_proj.weight", tmp)) return false;
        tail.add_q8("align.bh_enc", tmp.data(), bh_dim, enc_dim);
        if (!sf.read_f32("aux_ctc.boundary_head.enc_proj.bias", tmp)) return false;
        tail.add_f32("align.bh_enc.b", tmp.data(), bh_dim);
        if (!sf.read_f32("aux_ctc.boundary_head.sub", tmp)) return false;
        tail.add_f32("align.bh_sub", tmp.data(), sub_factor, bh_dim);

        // mel_proj [bh_dim, n_mel_bins, bh_kernel] -> 5 separate [bh_dim, n_mel_bins] Q8 matrices
        if (!sf.read_f32("aux_ctc.boundary_head.mel_proj.weight", tmp)) return false;
        tap_buf.resize(static_cast<size_t>(bh_dim) * n_mel_bins);
        for (int tap = 0; tap < bh_kernel; ++tap) {
            for (int oc = 0; oc < bh_dim; ++oc) {
                for (int ic = 0; ic < n_mel_bins; ++ic) {
                    tap_buf[static_cast<size_t>(oc) * n_mel_bins + ic] =
                        tmp[(static_cast<size_t>(oc) * n_mel_bins + ic) * bh_kernel + tap];
                }
            }
            tail.add_q8("align.bh_mel." + std::to_string(tap), tap_buf.data(), bh_dim, n_mel_bins);
        }
        if (!sf.read_f32("aux_ctc.boundary_head.mel_proj.bias", tmp)) return false;
        tail.add_f32("align.bh_mel.b", tmp.data(), bh_dim);

        tap_buf.resize(static_cast<size_t>(bh_dim) * bh_dim);
        for (int b = 0; b < bh_blocks; ++b) {
            std::string bp = "aux_ctc.boundary_head.blocks." + std::to_string(b);
            std::string ob = "align.bh." + std::to_string(b);
            if (!sf.read_f32(bp + ".norm.weight", tmp)) return false;
            tail.add_f32(ob + ".nw", tmp.data(), bh_dim);
            if (!sf.read_f32(bp + ".norm.bias", tmp)) return false;
            tail.add_f32(ob + ".nb", tmp.data(), bh_dim);
            if (!sf.read_f32(bp + ".conv.weight", tmp)) return false;
            for (int tap = 0; tap < bh_kernel; ++tap) {
                for (int oc = 0; oc < bh_dim; ++oc) {
                    for (int ic = 0; ic < bh_dim; ++ic) {
                        tap_buf[static_cast<size_t>(oc) * bh_dim + ic] =
                            tmp[(static_cast<size_t>(oc) * bh_dim + ic) * bh_kernel + tap];
                    }
                }
                tail.add_q8(ob + ".c." + std::to_string(tap), tap_buf.data(), bh_dim, bh_dim);
            }
            if (!sf.read_f32(bp + ".conv.bias", tmp)) return false;
            tail.add_f32(ob + ".c.b", tmp.data(), bh_dim);
            if (!sf.read_f32(bp + ".pw.weight", tmp)) return false;
            tail.add_q8(ob + ".pw", tmp.data(), bh_dim, bh_dim);
            if (!sf.read_f32(bp + ".pw.bias", tmp)) return false;
            tail.add_f32(ob + ".pw.b", tmp.data(), bh_dim);
        }

        if (!sf.read_f32("aux_ctc.boundary_head.out.weight", tmp)) return false;
        tail.add_f32("align.bh_out.w", tmp.data(), 2, bh_dim);
        if (!sf.read_f32("aux_ctc.boundary_head.out.bias", tmp)) return false;
        tail.add_f32("align.bh_out.b", tmp.data(), 2);
    }

    // Assemble deterministic tensor list
    all_tensors.clear();
    all_tensors.reserve(1024);
    auto append_list = [&](TensorList &tl) {
        for (auto &e : tl.items) all_tensors.push_back(std::move(e));
        tl.items.clear();
    };
    append_list(prefix);
    for (auto &el : enc_lists) append_list(el);
    {
        TensorList fn;
        fn.add_f32("enc.final_norm", enc_final_norm.data(), enc_dim);
        append_list(fn);
    }
    for (auto &dl : dec_lists) append_list(dl);
    append_list(tail);
    return true;
}

static size_t align64(size_t x) {
    return (x + CT2N_ALIGN - 1) & ~static_cast<size_t>(CT2N_ALIGN - 1);
}

static void prepare_ct2n_layout(
    ct2n_file_header &hdr,
    const std::vector<TensorEntry> &tensors,
    std::vector<ct2n_tensor_desc> &descs,
    size_t &total_size
) {
    const uint32_t n_tensors = static_cast<uint32_t>(tensors.size());
    const size_t table_end = sizeof(ct2n_file_header) + static_cast<size_t>(n_tensors) * sizeof(ct2n_tensor_desc);
    const size_t data_start = align64(table_end);
    hdr.n_tensors = n_tensors;
    hdr.header_bytes = static_cast<uint32_t>(data_start);

    descs.resize(n_tensors);
    size_t cur = data_start;
    for (uint32_t i = 0; i < n_tensors; ++i) {
        ct2n_tensor_desc d{};
        std::strncpy(d.name, tensors[i].name.c_str(), sizeof(d.name) - 1);
        d.dtype = tensors[i].dtype;
        d.ndim = tensors[i].ndim;
        for (int k = 0; k < 4; ++k) d.shape[k] = tensors[i].shape[k];
        d.offset = static_cast<uint64_t>(cur);
        d.nbytes = static_cast<uint64_t>(tensors[i].raw.size());
        descs[i] = d;
        cur = align64(cur + tensors[i].raw.size());
    }
    total_size = align64(cur);
}

static bool serialize_ct2n_arena(
    const ct2n_file_header &hdr,
    const std::vector<ct2n_tensor_desc> &descs,
    std::vector<TensorEntry> &tensors,
    size_t total_size,
    void *&out_ptr,
    size_t &out_size
) {
    void *mem = mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        std::fprintf(stderr, "ct2n: failed to allocate %.1f MiB model arena\n",
                     static_cast<double>(total_size) / (1024.0 * 1024.0));
        return false;
    }
#ifdef MADV_HUGEPAGE
    madvise(mem, total_size, MADV_HUGEPAGE);
#endif
    uint8_t *base = static_cast<uint8_t *>(mem);
    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + sizeof(hdr), descs.data(), descs.size() * sizeof(ct2n_tensor_desc));
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!tensors[i].raw.empty()) {
            std::memcpy(base + descs[i].offset, tensors[i].raw.data(), tensors[i].raw.size());
            std::vector<uint8_t>().swap(tensors[i].raw);
        }
    }
    out_ptr = mem;
    out_size = total_size;
    return true;
}

static bool file_exists(const std::string &p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool dir_exists(const std::string &p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

} // namespace

// ============================================================================
// Public hf_loader entry points
// ============================================================================

bool resolve_hf_model_path(
    const std::string &path,
    std::string &hf_dir_out,
    std::string &sf_path_out
) {
    if (dir_exists(path)) {
        std::string d = path;
        while (d.size() > 1 && d.back() == '/') d.pop_back();
        std::string sf = d + "/model.safetensors";
        if (file_exists(sf) && file_exists(d + "/config.json")) {
            hf_dir_out = d;
            sf_path_out = sf;
            return true;
        }
        return false;
    }
    if (file_exists(path)) {
        // Direct model.safetensors path -> resolve parent directory
        size_t slash = path.find_last_of('/');
        std::string parent = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : path.substr(0, slash));
        if (file_exists(parent + "/config.json") && file_exists(parent + "/tokenizer.json")) {
            hf_dir_out = parent;
            sf_path_out = path;
            return true;
        }
    }
    return false;
}

bool load_hf_model_into_memory(
    const std::string &hf_dir,
    const std::string &sf_path,
    void *&out_arena_ptr,
    size_t &out_arena_size
) {
    out_arena_ptr = nullptr;
    out_arena_size = 0;

    ct2n_file_header hdr{};
    std::vector<TensorEntry> tensors;
    if (!build_ct2n_tensors(hf_dir, sf_path, hdr, tensors)) return false;

    std::vector<ct2n_tensor_desc> descs;
    size_t total_size = 0;
    prepare_ct2n_layout(hdr, tensors, descs, total_size);

    return serialize_ct2n_arena(hdr, descs, tensors, total_size, out_arena_ptr, out_arena_size);
}

} // namespace ct2n
