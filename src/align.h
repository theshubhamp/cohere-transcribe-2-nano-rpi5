#ifndef CT2N_ALIGN_H
#define CT2N_ALIGN_H

#include "model.h"
#include "thread_pool.h"
#include "tokenizer.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ct2n {

struct WordTimestamp {
    std::string text;
    float start_s = 0.0f;
    float end_s = 0.0f;
};

struct AlignTimings {
    double ctc_ms = 0.0;
    double boundary_ms = 0.0;
};

struct AlignOutput {
    std::vector<WordTimestamp> words;
    std::string error;
};

// Run CTC word-timestamp head (on enc_h8) + optional word-boundary refinement head (on enc_h18 + mel),
// followed by exact CTC Viterbi forced alignment and 10 ms boundary DP.
AlignOutput run_alignment(
    const Model &model,
    const TokenizerBundle &tok,
    const std::string &transcript,
    const std::vector<int32_t> &gen_tokens,
    const char *language,
    const float *enc_h8,  // [T_enc, 768]
    const float *enc_h18, // [T_enc, 768] (nullable if !use_boundary_head)
    int T_enc,
    const float *mel,     // [T_mel, 128]
    int T_mel,
    bool use_boundary_head,
    AlignTimings *timings,
    ThreadPool *pool
);

} // namespace ct2n

#endif /* CT2N_ALIGN_H */
