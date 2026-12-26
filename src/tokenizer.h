#ifndef CT2N_TOKENIZER_H
#define CT2N_TOKENIZER_H

#include "ct2n_format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ct2n {

struct BpeTokenizer {
    int32_t vocab_table_size = 0;
    std::vector<std::string> id_to_piece;
    std::vector<uint8_t> is_special;
    std::unordered_map<std::string, int32_t> piece_to_id;
    // Key: (uint64_t(id_a) << 32) | uint32_t(id_b) -> {rank, merged_id}
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges;
    int32_t byte_token_ids[256];
    int32_t unk_id = 0;
    bool is_alignment = false;

    bool load_from_blob(const uint8_t *blob, size_t nbytes);

    // Decode token IDs to UTF-8 text (skipping special tokens, handling ▁ and <0xHH>)
    std::string decode(const int32_t *ids, size_t n, bool skip_special = true) const;

    // BPE-encode an already-normalized string (with ▁ markers)
    std::vector<int32_t> encode_normalized(const std::string &norm_str) const;
};

struct TokenizerBundle {
    BpeTokenizer main_tok;
    BpeTokenizer align_tok;
    std::unordered_map<std::string, int32_t> lang_to_id;

    bool load(
        const uint8_t *main_blob, size_t main_sz,
        const uint8_t *align_blob, size_t align_sz,
        const uint8_t *langs_blob, size_t langs_sz
    );

    // Build the 6-token decoder prompt matching CohereAsrV2Processor exactly.
    std::vector<int32_t> build_prompt(
        const ct2n_file_header &hdr,
        const char *language, // NULL or "auto" -> unklang
        int mode              // 0=verbatim, 1=clean
    ) const;

    // Detect if text is mostly CJK/Japanese kana (matches _is_chinese_or_japanese_script)
    static bool is_cjk_or_japanese_script(const std::string &utf8);

    // Split text into words for word-level alignment (matches _split_words)
    std::vector<std::string> split_words_for_alignment(
        const std::string &text,
        const std::vector<int32_t> &gen_tokens,
        const char *language
    ) const;

    // Map a single word to alignment_tokenizer CTC labels (matches _map_to_ctc_labels)
    std::vector<int32_t> word_to_ctc_labels(
        const std::string &word,
        int32_t blank_id
    ) const;
};

} // namespace ct2n

#endif /* CT2N_TOKENIZER_H */
