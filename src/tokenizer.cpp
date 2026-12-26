#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace ct2n {

static const std::string kMetaspace = "\xE2\x96\x81"; // U+2581 '▁'

bool BpeTokenizer::load_from_blob(const uint8_t *blob, size_t nbytes) {
    if (nbytes < 16) return false;
    uint32_t table_sz = 0, n_entries = 0, n_merges = 0, flags = 0;
    std::memcpy(&table_sz, blob + 0, 4);
    std::memcpy(&n_entries, blob + 4, 4);
    std::memcpy(&n_merges, blob + 8, 4);
    std::memcpy(&flags, blob + 12, 4);

    vocab_table_size = static_cast<int32_t>(table_sz);
    is_alignment = (flags & 1u) != 0;
    id_to_piece.assign(table_sz, "");
    is_special.assign(table_sz, 0);
    piece_to_id.clear();
    piece_to_id.reserve(n_entries * 2);
    for (int i = 0; i < 256; ++i) byte_token_ids[i] = -1;

    size_t pos = 16;
    for (uint32_t i = 0; i < n_entries; ++i) {
        if (pos + 7 > nbytes) return false;
        int32_t tid = 0;
        uint8_t sp = 0;
        uint16_t len = 0;
        std::memcpy(&tid, blob + pos, 4);
        sp = blob[pos + 4];
        std::memcpy(&len, blob + pos + 5, 2);
        pos += 7;
        if (pos + len > nbytes) return false;
        std::string piece(reinterpret_cast<const char *>(blob + pos), len);
        pos += len;
        if (tid >= 0 && tid < vocab_table_size) {
            id_to_piece[tid] = piece;
            is_special[tid] = sp;
            piece_to_id[piece] = tid;
            if (len == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
                auto hex = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                    return -1;
                };
                int hi = hex(piece[3]), lo = hex(piece[4]);
                if (hi >= 0 && lo >= 0) byte_token_ids[(hi << 4) | lo] = tid;
            }
        }
    }

    auto uit = piece_to_id.find("<unk>");
    if (uit != piece_to_id.end()) unk_id = uit->second;

    merges.clear();
    merges.reserve(n_merges * 2);
    for (uint32_t i = 0; i < n_merges; ++i) {
        if (pos + 12 > nbytes) return false;
        int32_t a = 0, b = 0, ab = 0;
        std::memcpy(&a, blob + pos, 4);
        std::memcpy(&b, blob + pos + 4, 4);
        std::memcpy(&ab, blob + pos + 8, 4);
        pos += 12;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                       static_cast<uint32_t>(b);
        merges[key] = {static_cast<int32_t>(i), ab};
    }
    return true;
}

static bool parse_byte_token(const std::string &p, uint8_t &out) {
    if (p.size() != 6 || p[0] != '<' || p[1] != '0' || p[2] != 'x' || p[5] != '>') return false;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    int hi = hex(p[3]), lo = hex(p[4]);
    if (hi < 0 || lo < 0) return false;
    out = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

std::string BpeTokenizer::decode(const int32_t *ids, size_t n, bool skip_special) const {
    std::string out;
    out.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) {
        int32_t id = ids[i];
        if (id < 0 || id >= vocab_table_size) continue;
        if (skip_special && is_special[id]) continue;
        const std::string &piece = id_to_piece[id];
        uint8_t byte_val = 0;
        if (parse_byte_token(piece, byte_val)) {
            out.push_back(static_cast<char>(byte_val));
        } else {
            // Replace '▁' (E2 96 81) with ' '
            for (size_t j = 0; j < piece.size();) {
                if (j + 2 < piece.size() &&
                    static_cast<uint8_t>(piece[j]) == 0xE2 &&
                    static_cast<uint8_t>(piece[j + 1]) == 0x96 &&
                    static_cast<uint8_t>(piece[j + 2]) == 0x81) {
                    out.push_back(' ');
                    j += 3;
                } else {
                    out.push_back(piece[j]);
                    ++j;
                }
            }
        }
    }
    // Strip leading/trailing whitespace matching processor.decode(...).strip()
    size_t start = 0;
    while (start < out.size() && (out[start] == ' ' || out[start] == '\t' || out[start] == '\n' || out[start] == '\r')) {
        ++start;
    }
    size_t end = out.size();
    while (end > start && (out[end - 1] == ' ' || out[end - 1] == '\t' || out[end - 1] == '\n' || out[end - 1] == '\r')) {
        --end;
    }
    return out.substr(start, end - start);
}

static size_t utf8_char_len(uint8_t c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

static uint32_t utf8_decode_one(const std::string &s, size_t &i) {
    uint8_t c0 = static_cast<uint8_t>(s[i]);
    if (c0 < 0x80) { ++i; return c0; }
    if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1F) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3F);
        i += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint32_t cp = ((c0 & 0x0F) << 12) |
                      ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(s[i + 2]) & 0x3F);
        i += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint32_t cp = ((c0 & 0x07) << 18) |
                      ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 12) |
                      ((static_cast<uint8_t>(s[i + 2]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(s[i + 3]) & 0x3F);
        i += 4;
        return cp;
    }
    ++i;
    return c0;
}

static void utf8_append(std::string &out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::vector<int32_t> BpeTokenizer::encode_normalized(const std::string &norm_str) const {
    std::vector<int32_t> syms;
    syms.reserve(norm_str.size());

    for (size_t i = 0; i < norm_str.size();) {
        size_t len = utf8_char_len(static_cast<uint8_t>(norm_str[i]));
        if (i + len > norm_str.size()) len = norm_str.size() - i;
        std::string ch = norm_str.substr(i, len);
        auto it = piece_to_id.find(ch);
        if (it != piece_to_id.end()) {
            syms.push_back(it->second);
        } else {
            // Byte fallback
            for (size_t b = 0; b < len; ++b) {
                uint8_t bv = static_cast<uint8_t>(norm_str[i + b]);
                if (byte_token_ids[bv] >= 0) {
                    syms.push_back(byte_token_ids[bv]);
                } else {
                    syms.push_back(unk_id);
                }
            }
        }
        i += len;
    }

    // Standard greedy BPE merge loop (words are short, typically < 20 symbols)
    while (syms.size() >= 2) {
        int32_t best_rank = 0x7FFFFFFF;
        int32_t best_merged = -1;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                           static_cast<uint32_t>(syms[i + 1]);
            auto it = merges.find(key);
            if (it != merges.end() && it->second.first < best_rank) {
                best_rank = it->second.first;
                best_merged = it->second.second;
                best_idx = i;
            }
        }
        if (best_merged < 0) break;
        syms[best_idx] = best_merged;
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }
    return syms;
}

bool TokenizerBundle::load(
    const uint8_t *main_blob, size_t main_sz,
    const uint8_t *align_blob, size_t align_sz,
    const uint8_t *langs_blob, size_t langs_sz
) {
    if (!main_tok.load_from_blob(main_blob, main_sz)) return false;
    if (!align_tok.load_from_blob(align_blob, align_sz)) return false;
    if (langs_sz < 4) return false;
    uint32_t n_langs = 0;
    std::memcpy(&n_langs, langs_blob, 4);
    size_t pos = 4;
    for (uint32_t i = 0; i < n_langs; ++i) {
        if (pos + 8 > langs_sz) return false;
        char code[5] = {0};
        std::memcpy(code, langs_blob + pos, 4);
        int32_t tid = 0;
        std::memcpy(&tid, langs_blob + pos + 4, 4);
        pos += 8;
        lang_to_id[std::string(code)] = tid;
    }
    return true;
}

std::vector<int32_t> TokenizerBundle::build_prompt(
    const ct2n_file_header &hdr, const char *language, int mode
) const {
    int32_t lang_id = hdr.tok_unklang;
    if (language && language[0] != '\0' && std::strcmp(language, "auto") != 0) {
        auto it = lang_to_id.find(language);
        if (it != lang_to_id.end()) {
            lang_id = it->second;
        }
    }
    int32_t mode_id = (mode == 1) ? hdr.tok_clean : hdr.tok_verbatim;
    return {
        hdr.tok_decoder_start,
        hdr.tok_start_context,
        hdr.tok_start_transcript,
        hdr.tok_pnc,
        mode_id,
        lang_id
    };
}

static bool is_cjk_or_kana(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) ||
           (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0x2F800 && cp <= 0x2FA1F) ||
           (cp >= 0x3040 && cp <= 0x30FF) ||
           (cp >= 0x31F0 && cp <= 0x31FF) ||
           (cp >= 0xFF66 && cp <= 0xFF9F);
}

static bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (is_cjk_or_kana(cp)) return true;
    // Latin-1 / Extended, Greek, Cyrillic, Arabic, Hangul, Vietnamese, etc.
    if (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) return true;
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek & Cyrillic
    if (cp >= 0x0600 && cp <= 0x06FF) return true; // Arabic
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true; // Vietnamese Latin Extended Additional
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul Syllables
    return false;
}

bool TokenizerBundle::is_cjk_or_japanese_script(const std::string &utf8) {
    int letters = 0;
    int cjk = 0;
    for (size_t i = 0; i < utf8.size();) {
        uint32_t cp = utf8_decode_one(utf8, i);
        if (is_unicode_letter(cp)) {
            ++letters;
            if (is_cjk_or_kana(cp)) ++cjk;
        }
    }
    return 2 * cjk > letters;
}

static bool is_no_space_lang(const char *language, const std::string &text) {
    if (language && language[0] != '\0' && std::strcmp(language, "auto") != 0) {
        return std::strcmp(language, "zh") == 0 || std::strcmp(language, "ja") == 0;
    }
    return TokenizerBundle::is_cjk_or_japanese_script(text);
}

std::vector<std::string> TokenizerBundle::split_words_for_alignment(
    const std::string &text,
    const std::vector<int32_t> &gen_tokens,
    const char *language
) const {
    std::vector<std::string> words;
    if (is_no_space_lang(language, text)) {
        // For Chinese/Japanese: time token-by-token using main tokenizer pieces!
        // Normalize & BPE-encode with main_tok (matching self.tokenizer.tokenize(text))
        std::string norm = kMetaspace;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == ' ') norm += kMetaspace;
            else norm.push_back(text[i]);
        }
        std::vector<int32_t> toks = gen_tokens.empty() ? main_tok.encode_normalized(norm) : gen_tokens;
        std::string byte_buf;
        for (int32_t tid : toks) {
            if (tid < 0 || tid >= main_tok.vocab_table_size) continue;
            if (main_tok.is_special[tid]) continue;
            const std::string &piece = main_tok.id_to_piece[tid];
            uint8_t bv = 0;
            if (parse_byte_token(piece, bv)) {
                byte_buf.push_back(static_cast<char>(bv));
                // Emit once byte_buf forms a complete UTF-8 sequence
                uint8_t lead = static_cast<uint8_t>(byte_buf[0]);
                size_t need = utf8_char_len(lead);
                if (byte_buf.size() >= need) {
                    words.push_back(byte_buf);
                    byte_buf.clear();
                }
            } else {
                byte_buf.clear();
                std::string s;
                for (size_t j = 0; j < piece.size();) {
                    if (j + 2 < piece.size() &&
                        static_cast<uint8_t>(piece[j]) == 0xE2 &&
                        static_cast<uint8_t>(piece[j + 1]) == 0x96 &&
                        static_cast<uint8_t>(piece[j + 2]) == 0x81) {
                        j += 3; // strip metaspace on individual token
                    } else {
                        s.push_back(piece[j++]);
                    }
                }
                if (!s.empty()) words.push_back(std::move(s));
            }
        }
        return words;
    }

    // Spaced languages: split on ASCII whitespace (matching Metaspace pre-tokenizer)
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
        size_t start = i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\t' && text[i] != '\n' && text[i] != '\r') ++i;
        if (i > start) {
            words.push_back(text.substr(start, i - start));
        }
    }
    return words;
}

// Unicode casefold + punctuation/symbol/control stripping matching alignment_tokenizer normalizer
static bool is_digit_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9') ||
           (cp >= 0x0660 && cp <= 0x0669) || // Arabic-Indic digits
           (cp >= 0x06F0 && cp <= 0x06F9) ||
           (cp >= 0xFF10 && cp <= 0xFF19);   // Fullwidth digits
}

static bool is_punct_or_symbol_or_ctrl(uint32_t cp) {
    if (cp <= 0x1F || (cp >= 0x7F && cp <= 0x9F)) return true;
    if ((cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
        (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E)) return true;
    if ((cp >= 0x00A1 && cp <= 0x00BF) || cp == 0x00D7 || cp == 0x00F7) return true;
    if (cp >= 0x2000 && cp <= 0x206F) return true; // General Punctuation
    if (cp >= 0x20A0 && cp <= 0x2BFF) return true; // Currency, Arrows, Math, Misc Symbols
    if (cp >= 0x3000 && cp <= 0x303F) return true; // CJK Symbols & Punctuation
    if (cp >= 0xFE30 && cp <= 0xFE6F) return true; // CJK Compatibility Forms / Small Form
    if (cp >= 0xFF01 && cp <= 0xFF0F) return true; // Fullwidth punct
    if (cp >= 0xFF1A && cp <= 0xFF20) return true;
    if (cp >= 0xFF3B && cp <= 0xFF40) return true;
    if (cp >= 0xFF5B && cp <= 0xFF65) return true;
    if (cp == 0x060C || cp == 0x061B || cp == 0x061F || cp == 0x066A || cp == 0x066C) return true; // Arabic punct
    return false;
}

static void append_casefolded(std::string &out, uint32_t cp) {
    // Fullwidth ASCII -> ASCII (NFKC)
    if (cp >= 0xFF01 && cp <= 0xFF5E) cp -= 0xFEE0;
    // Basic ASCII uppercase
    if (cp >= 'A' && cp <= 'Z') { utf8_append(out, cp + 32); return; }
    // German ß -> ss (explicitly noted in Cohere processing_cohere_asr_v2.py!)
    if (cp == 0x00DF || cp == 0x1E9E) { out += "ss"; return; }
    // Latin-1 uppercase À..Ö (0xC0..0xD6), Ø..Þ (0xD8..0xDE)
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) {
        utf8_append(out, cp + 32);
        return;
    }
    // Latin Extended-A alternating upper/lower pairs (Polish Ł/ł, Ć/ć, Ę/ę, etc.)
    if (cp >= 0x0100 && cp <= 0x017E) {
        if (cp == 0x0130) { out += "i"; return; } // İ
        if (cp == 0x0178) { utf8_append(out, 0x00FF); return; } // Ÿ -> ÿ
        if ((cp <= 0x0136 && (cp & 1) == 0) ||
            (cp >= 0x0139 && cp <= 0x0147 && (cp & 1) == 1) ||
            (cp >= 0x014A && cp <= 0x0176 && (cp & 1) == 0) ||
            (cp >= 0x0179 && cp <= 0x017D && (cp & 1) == 1)) {
            utf8_append(out, cp + 1);
            return;
        }
    }
    // Greek uppercase Α..Ρ (0x0391..0x03A1), Σ..Ω (0x03A3..0x03AB), accented Ά..Ώ
    if (cp == 0x0386) { utf8_append(out, 0x03AC); return; }
    if (cp >= 0x0388 && cp <= 0x038A) { utf8_append(out, cp + 37); return; }
    if (cp == 0x038C) { utf8_append(out, 0x03CC); return; }
    if (cp == 0x038E || cp == 0x038F) { utf8_append(out, cp + 63); return; }
    if ((cp >= 0x0391 && cp <= 0x03A1) || (cp >= 0x03A3 && cp <= 0x03AB)) {
        utf8_append(out, cp + 32);
        return;
    }
    if (cp == 0x03C2) { utf8_append(out, 0x03C3); return; } // final sigma ς -> σ
    // Vietnamese Latin Extended Additional (0x1E00..0x1EFF): even codepoints are uppercase
    if (cp >= 0x1E00 && cp <= 0x1EFF && (cp & 1) == 0 && cp != 0x1E9E) {
        utf8_append(out, cp + 1);
        return;
    }
    utf8_append(out, cp);
}

std::vector<int32_t> TokenizerBundle::word_to_ctc_labels(
    const std::string &word, int32_t blank_id
) const {
    // 1. Decode to codepoints + NFKC/casefold
    std::string folded;
    folded.reserve(word.size() + 8);
    for (size_t i = 0; i < word.size();) {
        uint32_t cp = utf8_decode_one(word, i);
        append_casefolded(folded, cp);
    }

    // Decode folded to codepoints to apply exact alignment_tokenizer normalizer regexes:
    // - replace Arabic decimal separator U+066B between digits with '.'
    // - remove control/punct/symbol except '.' between two digits
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < folded.size();) {
        cps.push_back(utf8_decode_one(folded, i));
    }

    std::string cleaned;
    cleaned.reserve(folded.size() + 4);
    for (size_t i = 0; i < cps.size(); ++i) {
        uint32_t cp = cps[i];
        bool prev_dig = (i > 0) && is_digit_cp(cps[i - 1]);
        bool next_dig = (i + 1 < cps.size()) && is_digit_cp(cps[i + 1]);
        if ((cp == '.' || cp == 0x066B) && prev_dig && next_dig) {
            cleaned.push_back('.');
            continue;
        }
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || (cp >= 0x1C && cp <= 0x1F)) {
            if (!cleaned.empty() && cleaned.back() != ' ') cleaned.push_back(' ');
            continue;
        }
        if (is_punct_or_symbol_or_ctrl(cp)) continue;
        utf8_append(cleaned, cp);
    }

    // Strip whitespace
    size_t s = 0, e = cleaned.size();
    while (s < e && cleaned[s] == ' ') ++s;
    while (e > s && cleaned[e - 1] == ' ') --e;
    if (s == e) return {};

    // Prepend ▁ and replace ' ' with ▁
    std::string norm = kMetaspace;
    for (size_t i = s; i < e; ++i) {
        if (cleaned[i] == ' ') norm += kMetaspace;
        else norm.push_back(cleaned[i]);
    }

    std::vector<int32_t> ids = align_tok.encode_normalized(norm);
    std::vector<int32_t> labels;
    labels.reserve(ids.size());
    for (int32_t id : ids) {
        if (id != blank_id) labels.push_back(id);
    }
    return labels;
}

} // namespace ct2n
