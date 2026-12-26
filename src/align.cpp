#include "align.h"
#include "kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace ct2n {

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline double log_sigmoid_f64(float x) {
    double xd = static_cast<double>(x);
    if (xd >= 0.0) {
        return -std::log1p(std::exp(-xd));
    } else {
        return xd - std::log1p(std::exp(xd));
    }
}

// Exact CTC Viterbi forced alignment over compact class log-probabilities.
// log_probs has shape [T, n_classes], targets are mapped indices in [0, n_classes-1], blank_idx = n_classes - 1.
// Returns [start, end) frame span for each target label in targets.
static bool ctc_viterbi_forced_align(
    const float *log_probs, int T, int n_classes,
    const std::vector<int> &targets, int blank_idx,
    std::vector<std::pair<int, int>> &spans_out
) {
    const int L = static_cast<int>(targets.size());
    const int S = 2 * L + 1;
    constexpr float kNegInf = -1e30f;

    std::vector<float> dp_prev(S, kNegInf);
    std::vector<float> dp_cur(S, kNegInf);
    std::vector<int32_t> bp(static_cast<size_t>(T) * S, 0);

    dp_prev[0] = log_probs[blank_idx];
    if (L > 0) dp_prev[1] = log_probs[targets[0]];

    for (int t = 1; t < T; ++t) {
        const float *lp = log_probs + static_cast<size_t>(t) * n_classes;
        int32_t *bpr = bp.data() + static_cast<size_t>(t) * S;
        std::fill(dp_cur.begin(), dp_cur.end(), kNegInf);

        for (int s = 0; s < S; ++s) {
            float best = dp_prev[s];
            int32_t prev = s;

            if (s >= 1 && dp_prev[s - 1] > best) {
                best = dp_prev[s - 1];
                prev = s - 1;
            }
            if ((s & 1) == 1 && s >= 3) {
                int cur_lbl = targets[s >> 1];
                int prev_lbl = targets[(s >> 1) - 1];
                if (cur_lbl != prev_lbl && dp_prev[s - 2] > best) {
                    best = dp_prev[s - 2];
                    prev = s - 2;
                }
            }
            if (best > kNegInf * 0.5f) {
                int cls = ((s & 1) == 0) ? blank_idx : targets[s >> 1];
                dp_cur[s] = best + lp[cls];
                bpr[s] = prev;
            }
        }
        dp_prev.swap(dp_cur);
    }

    int end_s = S - 1;
    if (S >= 2 && dp_prev[S - 2] > dp_prev[S - 1]) {
        end_s = S - 2;
    }
    if (dp_prev[end_s] <= kNegInf * 0.5f) {
        return false;
    }

    std::vector<int> state_path(T);
    int cur = end_s;
    for (int t = T - 1; t >= 0; --t) {
        state_path[t] = cur;
        if (t > 0) cur = bp[static_cast<size_t>(t) * S + cur];
    }

    spans_out.assign(L, {0, 0});
    for (int t = 0; t < T; ++t) {
        int s = state_path[t];
        if ((s & 1) == 1) {
            int li = s >> 1;
            if (spans_out[li].second == 0) {
                spans_out[li].first = t;
            }
            spans_out[li].second = t + 1;
        }
    }
    return true;
}

// Exact word boundary DP matching CohereAsrV2Processor._place_word_boundaries
static bool place_word_boundaries(
    const std::vector<double> &start_scores,
    const std::vector<double> &end_scores,
    const std::vector<std::pair<int, int>> &anchors,
    int window, double penalty, int min_duration,
    std::vector<std::pair<int, int>> &out_bounds
) {
    const int n_words = static_cast<int>(anchors.size());
    if (n_words == 0) {
        out_bounds.clear();
        return true;
    }
    const int n_pos = static_cast<int>(start_scores.size());
    constexpr double kUnreach = -1e18;

    int prev_start = 0;
    std::vector<double> prev_vals;
    std::vector<double> prev_best;
    std::vector<int> prev_best_idx;

    struct BackPtr {
        int start;
        std::vector<int> idx;
    };
    std::vector<BackPtr> backpointers(2 * n_words);

    for (int b = 0; b < 2 * n_words; ++b) {
        double anchor = (b % 2 == 0) ? anchors[b / 2].first : anchors[b / 2].second;
        int low = std::max(0, static_cast<int>(std::floor(anchor - window)));
        int high = std::min(n_pos - 1, static_cast<int>(std::ceil(anchor + window)));
        if (low > high) return false;

        int len = high - low + 1;
        std::vector<double> vals(len, kUnreach);
        const auto &sc = (b % 2 == 0) ? start_scores : end_scores;

        if (b == 0) {
            for (int i = 0; i < len; ++i) {
                int pos = low + i;
                vals[i] = sc[pos] - penalty * std::fabs(pos - anchor);
            }
        } else {
            int gap = (b % 2 == 1) ? min_duration : 0;
            backpointers[b].start = prev_start;
            backpointers[b].idx.assign(len, 0);
            int prev_end = prev_start + static_cast<int>(prev_vals.size()) - 1;
            for (int i = 0; i < len; ++i) {
                int pos = low + i;
                int latest = std::min(pos - gap, prev_end) - prev_start;
                if (latest >= 0 && prev_best[latest] > kUnreach * 0.5) {
                    double s_val = sc[pos] - penalty * std::fabs(pos - anchor);
                    vals[i] = s_val + prev_best[latest];
                    backpointers[b].idx[i] = prev_best_idx[latest];
                }
            }
        }

        double vmax = *std::max_element(vals.begin(), vals.end());
        if (vmax < kUnreach * 0.5) return false;

        prev_start = low;
        prev_vals = std::move(vals);
        prev_best.resize(len);
        prev_best_idx.resize(len);
        double run_max = prev_vals[0];
        int run_idx = 0;
        prev_best[0] = run_max;
        prev_best_idx[0] = 0;
        for (int i = 1; i < len; ++i) {
            if (prev_vals[i] >= run_max) {
                run_max = prev_vals[i];
                run_idx = i;
            }
            prev_best[i] = run_max;
            prev_best_idx[i] = run_idx;
        }
    }

    int best_i = static_cast<int>(std::max_element(prev_vals.begin(), prev_vals.end()) - prev_vals.begin());
    int position = prev_start + best_i;
    std::vector<int> path(2 * n_words);
    path[2 * n_words - 1] = position;
    int win_start = prev_start;
    for (int b = 2 * n_words - 1; b >= 1; --b) {
        int rel = position - win_start;
        position = backpointers[b].start + backpointers[b].idx[rel];
        win_start = backpointers[b].start;
        path[b - 1] = position;
    }

    out_bounds.resize(n_words);
    for (int w = 0; w < n_words; ++w) {
        out_bounds[w] = {path[2 * w], path[2 * w + 1]};
    }
    return true;
}

// GroupNorm(groups=1, C=256) over [T_mel, 256] (unpadded single sequence -> global mean & biased var)
// NEON-vectorized + multithreaded mean/var reduction fused with affine (w, b) and K=128 quantization!
static void groupnorm1_quantize_k128(
    const float *x, const float *w, const float *b,
    int T, int C, float eps,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
) {
    const size_t total = static_cast<size_t>(T) * C;
    const int n_threads = (pool && T >= 32) ? pool->num_threads() : 1;
    double partial_sum[16] = {0.0};
    double partial_sq[16] = {0.0};

    // Single-pass E[x] and E[x^2] via parallel NEON reduction!
    auto stat_work = [&](int tid, int nt) {
        int t0 = (T * tid) / nt;
        int t1 = (T * (tid + 1)) / nt;
        double lsum = 0.0;
        double lsq = 0.0;
        for (int t = t0; t < t1; ++t) {
            const float *xr = x + static_cast<size_t>(t) * C;
#if defined(__aarch64__) || defined(__arm64__)
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t q0 = vdupq_n_f32(0.0f), q1 = vdupq_n_f32(0.0f);
            for (int c = 0; c < C; c += 8) {
                float32x4_t v0 = vld1q_f32(xr + c);
                float32x4_t v1 = vld1q_f32(xr + c + 4);
                s0 = vaddq_f32(s0, v0);
                s1 = vaddq_f32(s1, v1);
                q0 = vfmaq_f32(q0, v0, v0);
                q1 = vfmaq_f32(q1, v1, v1);
            }
            lsum += static_cast<double>(vaddvq_f32(vaddq_f32(s0, s1)));
            lsq += static_cast<double>(vaddvq_f32(vaddq_f32(q0, q1)));
#else
            for (int c = 0; c < C; ++c) {
                double v = xr[c];
                lsum += v;
                lsq += v * v;
            }
#endif
        }
        partial_sum[tid] = lsum;
        partial_sq[tid] = lsq;
    };

    if (n_threads > 1) {
        pool->parallel_for_threads_capped(std::min(n_threads, 16), stat_work);
    } else {
        stat_work(0, 1);
    }

    double sum = 0.0, sq = 0.0;
    int used_t = std::min(n_threads, 16);
    for (int i = 0; i < used_t; ++i) {
        sum += partial_sum[i];
        sq += partial_sq[i];
    }
    double mean = sum / static_cast<double>(total);
    double var = std::max(0.0, sq / static_cast<double>(total) - mean * mean);
    float fmean = static_cast<float>(mean);
    float inv_std = static_cast<float>(1.0 / std::sqrt(var + eps));

    // Precompute affine scale = inv_std * w[c] and offset = b[c] - fmean * scale
    alignas(64) float aff_s[256];
    alignas(64) float aff_b[256];
    for (int c = 0; c < C; ++c) {
        aff_s[c] = inv_std * w[c];
        aff_b[c] = b[c] - fmean * aff_s[c];
    }

    auto work = [&](int t_begin, int t_end) {
        alignas(64) float row_norm[256];
        const int n_groups = C / kActGroup;
        for (int t = t_begin; t < t_end; ++t) {
            const float *xr = x + static_cast<size_t>(t) * C;
#if defined(__aarch64__) || defined(__arm64__)
            for (int c = 0; c < C; c += 8) {
                vst1q_f32(row_norm + c + 0, vfmaq_f32(vld1q_f32(aff_b + c + 0), vld1q_f32(xr + c + 0), vld1q_f32(aff_s + c + 0)));
                vst1q_f32(row_norm + c + 4, vfmaq_f32(vld1q_f32(aff_b + c + 4), vld1q_f32(xr + c + 4), vld1q_f32(aff_s + c + 4)));
            }
#else
            for (int c = 0; c < C; ++c) row_norm[c] = xr[c] * aff_s[c] + aff_b[c];
#endif
            neon::quantize_k128(
                row_norm, 1, C,
                out_q + static_cast<size_t>(t) * C,
                out_s + static_cast<size_t>(t) * n_groups
            );
        }
    };

    if (pool && T >= 32) pool->parallel_for(T, 16, work);
    else work(0, T);
}

// L1D-resident tiled 5-tap dilated Conv1d (k=5, pad=2*dilation) for C_out=256:
// Keeps all 5 taps (320 KB) hot in L2/L3 while accumulating all 5 taps into a 30 KB L1D tile
// [MC=30, 256], eliminating ~150 MB of intermediate DRAM read-modify-writes + 20 barriers!
// If out_q != nullptr, fuses SiLU + K=128 quantization straight out of L1D (no conv_tmp buffer!).
// Otherwise adds directly into out_add[T, 256] (for mel_projection)!
static void conv1d_k5_dilated_tiled_q8(
    const int8_t *in_q, const float *in_s, int T, int C_in,
    const WeightQ8 taps[5], const float *bias,
    int dilation,
    float *out_add,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
) {
    const int n_groups_in = C_in / kActGroup;
    constexpr int C_out = 256;
    constexpr int n_panels_out = C_out / 8; // 32
    WeightQ8 tap2_bias = taps[2];
    tap2_bias.bias = bias;

    auto tile_work = [&](int t_begin, int t_end) {
        constexpr int MC = 30; // 6 exact 5x8 asm tiles; 30 x 256 x 4B = 30 KB in L1D!
        alignas(64) float tile[MC * C_out];

        for (int t0 = t_begin; t0 < t_end; t0 += MC) {
            int mc = std::min(MC, t_end - t0);
            // Tap 2 (shift == 0, covers all mc rows, initializes tile with bias)
            neon::gemm_panels_tile_q8_8x4(
                in_q + static_cast<size_t>(t0) * C_in,
                in_s + static_cast<size_t>(t0) * n_groups_in,
                tap2_bias, 0, n_panels_out, tile, mc, C_out, false
            );
            // Taps 0, 1, 3, 4 accumulated directly into the same 30 KB L1D tile!
            for (int tap = 0; tap < 5; ++tap) {
                if (tap == 2) continue;
                int shift = (tap - 2) * dilation;
                int r0 = std::max(0, -t0 - shift);
                int r1 = std::min(mc, T - t0 - shift);
                if (r1 <= r0) continue;
                int tin = t0 + r0 + shift;
                neon::gemm_panels_tile_q8_8x4(
                    in_q + static_cast<size_t>(tin) * C_in,
                    in_s + static_cast<size_t>(tin) * n_groups_in,
                    taps[tap], 0, n_panels_out,
                    tile + static_cast<size_t>(r0) * C_out, r1 - r0, C_out, true
                );
            }
            if (out_q) {
                neon::silu_inplace_f32(tile, static_cast<size_t>(mc) * C_out);
                neon::quantize_k128(
                    tile, mc, C_out,
                    out_q + static_cast<size_t>(t0) * C_out,
                    out_s + static_cast<size_t>(t0) * (C_out / kActGroup)
                );
            } else if (out_add) {
                neon::add_f32(out_add + static_cast<size_t>(t0) * C_out, tile, static_cast<size_t>(mc) * C_out);
            }
        }
    };

    if (pool && T >= 60) {
        pool->parallel_for(T, 30, tile_work);
    } else {
        tile_work(0, T);
    }
}

static void run_word_boundary_head(
    const Model &model,
    const float *enc_h18, int T_enc,
    const float *mel, int T_mel,
    std::vector<double> &start_scores,
    std::vector<double> &end_scores,
    ThreadPool *pool
) {
    const int D_enc = model.hdr.enc_dim;      // 768
    const int D_bh = model.hdr.align_bh_dim;  // 256
    const int sub_f = model.hdr.sub_factor;   // 8
    const int n_mel = model.hdr.n_mel_bins;   // 128

    // 1. Project encoder block 18 output [T_enc, 768] -> [T_enc, 256]
    std::vector<int8_t> aq(static_cast<size_t>(std::max(T_enc * D_enc, T_mel * D_bh)));
    std::vector<float> as(static_cast<size_t>(std::max(T_enc * (D_enc / kActGroup), T_mel * (D_bh / kActGroup))));
    std::vector<float> enc_proj(static_cast<size_t>(T_enc) * D_bh);

    neon::quantize_k128(enc_h18, T_enc, D_enc, aq.data(), as.data());
    neon::gemm_q8_8x4(aq.data(), as.data(), model.align.bh_enc, enc_proj.data(), T_enc, D_bh, false, pool);

    // 2. Upsample 8x with subframe_embeddings + trim/pad to T_mel
    std::vector<float> h(static_cast<size_t>(T_mel) * D_bh, 0.0f);
    for (int te = 0; te < T_enc; ++te) {
        const float *ep = enc_proj.data() + static_cast<size_t>(te) * D_bh;
        for (int sf = 0; sf < sub_f; ++sf) {
            int tm = te * sub_f + sf;
            if (tm >= T_mel) break;
            float *dst = h.data() + static_cast<size_t>(tm) * D_bh;
            const float *se = model.align.bh_sub + static_cast<size_t>(sf) * D_bh;
#if defined(__aarch64__) || defined(__arm64__)
            for (int c = 0; c < D_bh; c += 16) {
                vst1q_f32(dst + c + 0,  vaddq_f32(vld1q_f32(ep + c + 0),  vld1q_f32(se + c + 0)));
                vst1q_f32(dst + c + 4,  vaddq_f32(vld1q_f32(ep + c + 4),  vld1q_f32(se + c + 4)));
                vst1q_f32(dst + c + 8,  vaddq_f32(vld1q_f32(ep + c + 8),  vld1q_f32(se + c + 8)));
                vst1q_f32(dst + c + 12, vaddq_f32(vld1q_f32(ep + c + 12), vld1q_f32(se + c + 12)));
            }
#else
            for (int c = 0; c < D_bh; ++c) dst[c] = ep[c] + se[c];
#endif
        }
    }

    // 3. Fused L1D-tiled mel_projection(mel) added directly into h (zero 3.2 MB conv_tmp!)
    if (pool && T_mel >= 64) {
        pool->parallel_for(T_mel, 32, [&](int a, int z) {
            neon::quantize_k128(
                mel + static_cast<size_t>(a) * n_mel, z - a, n_mel,
                aq.data() + static_cast<size_t>(a) * n_mel,
                as.data() + static_cast<size_t>(a) * (n_mel / kActGroup)
            );
        });
    } else {
        neon::quantize_k128(mel, T_mel, n_mel, aq.data(), as.data());
    }
    conv1d_k5_dilated_tiled_q8(
        aq.data(), as.data(), T_mel, n_mel,
        model.align.bh_mel_taps, model.align.bh_mel_b,
        1, h.data(), nullptr, nullptr, pool
    );

    // 4. Four dilated residual blocks (dilations = 1, 2, 4, 8):
    //    Fused 5-tap Conv1d + SiLU + K=128 quantize straight out of 30 KB L1D tile!
    std::vector<int8_t> aq2(static_cast<size_t>(T_mel) * D_bh);
    std::vector<float> as2(static_cast<size_t>(T_mel) * (D_bh / kActGroup));
    constexpr int kDilations[4] = {1, 2, 4, 8};
    for (int bi = 0; bi < 4; ++bi) {
        const auto &blk = model.align.bh_blocks[bi];
        groupnorm1_quantize_k128(h.data(), blk.norm_w, blk.norm_b, T_mel, D_bh, 1e-5f, aq.data(), as.data(), pool);
        conv1d_k5_dilated_tiled_q8(
            aq.data(), as.data(), T_mel, D_bh,
            blk.conv_taps, blk.conv_b,
            kDilations[bi], nullptr, aq2.data(), as2.data(), pool
        );
        neon::gemm_q8_8x4(aq2.data(), as2.data(), blk.pw, h.data(), T_mel, D_bh, true, pool);
    }

    // 5. Classifier [T_mel, 256] -> [T_mel + 1, 2] log-sigmoid scores (duplicate last frame!)
    start_scores.resize(T_mel + 1);
    end_scores.resize(T_mel + 1);
    const float *w0 = model.align.bh_out_w;
    const float *w1 = model.align.bh_out_w + D_bh;
    const float b0 = model.align.bh_out_b[0];
    const float b1 = model.align.bh_out_b[1];

    for (int t = 0; t < T_mel; ++t) {
        const float *row = h.data() + static_cast<size_t>(t) * D_bh;
        float s0 = neon::dot_f32_f32(row, w0, D_bh) + b0;
        float s1 = neon::dot_f32_f32(row, w1, D_bh) + b1;
        start_scores[t] = log_sigmoid_f64(s0);
        end_scores[t] = log_sigmoid_f64(s1);
    }
    if (T_mel > 0) {
        start_scores[T_mel] = start_scores[T_mel - 1];
        end_scores[T_mel] = end_scores[T_mel - 1];
    }
}

AlignOutput run_alignment(
    const Model &model,
    const TokenizerBundle &tok,
    const std::string &transcript,
    const std::vector<int32_t> &gen_tokens,
    const char *language,
    const float *enc_h8,
    const float *enc_h18,
    int T_enc,
    const float *mel,
    int T_mel,
    bool use_boundary_head,
    AlignTimings *timings,
    ThreadPool *pool
) {
    AlignOutput out;
    double t0 = now_ms();

    const int blank_id = model.hdr.align_ctc_blank_id;
    const int sub_f = model.hdr.sub_factor; // 8
    const float hop_s = 160.0f / 16000.0f;  // 0.01 s

    // 1. Split words and map to CTC labels
    std::vector<std::string> raw_words = tok.split_words_for_alignment(transcript, gen_tokens, language);
    std::vector<std::pair<std::string, std::vector<int32_t>>> words_labels;
    std::vector<int32_t> flat_labels;
    words_labels.reserve(raw_words.size());

    for (const auto &w : raw_words) {
        auto lbls = tok.word_to_ctc_labels(w, blank_id);
        for (int32_t id : lbls) flat_labels.push_back(id);
        words_labels.push_back({w, std::move(lbls)});
    }
    if (flat_labels.empty() || T_enc <= 0) {
        if (timings) timings->ctc_ms = now_ms() - t0;
        return out;
    }

    int repeats = 0;
    for (size_t i = 1; i < flat_labels.size(); ++i) {
        if (flat_labels[i] == flat_labels[i - 1]) ++repeats;
    }

    int split = 0;
    for (int parts : {1, 2}) {
        if (T_enc * parts >= static_cast<int>(flat_labels.size()) + repeats) {
            split = parts;
            break;
        }
    }
    if (split == 0) {
        out.error = "Too few encoder frames for CTC forced alignment";
        if (timings) timings->ctc_ms = now_ms() - t0;
        return out;
    }

    // 2. FUSED CTC GEMM + Online LogSumExp directly from L1D tiles!
    // Eliminates the 24 MB [T_enc, 14965] logits allocation, page faults, DRAM write & 2nd DRAM read!
    const int D = model.hdr.enc_dim;
    const int V_ctc = model.hdr.align_ctc_vocab;

    std::vector<int8_t> aq(static_cast<size_t>(T_enc) * D);
    std::vector<float> as(static_cast<size_t>(T_enc) * (D / kActGroup));
    if (pool && T_enc >= 24) {
        pool->parallel_for(T_enc, 8, [&](int m0, int m1) {
            neon::quantize_k128(
                enc_h8 + static_cast<size_t>(m0) * D, m1 - m0, D,
                aq.data() + static_cast<size_t>(m0) * D,
                as.data() + static_cast<size_t>(m0) * (D / kActGroup)
            );
        });
    } else {
        neon::quantize_k128(enc_h8, T_enc, D, aq.data(), as.data());
    }

    // Compact class mapping (typically 20-150 unique classes + blank at last index)
    std::vector<int32_t> unique_classes;
    std::unordered_map<int32_t, int> class_to_compact;
    std::vector<int> compact_targets;
    compact_targets.reserve(flat_labels.size());
    for (int32_t lbl : flat_labels) {
        auto it = class_to_compact.find(lbl);
        if (it == class_to_compact.end()) {
            int idx = static_cast<int>(unique_classes.size());
            class_to_compact[lbl] = idx;
            unique_classes.push_back(lbl);
            compact_targets.push_back(idx);
        } else {
            compact_targets.push_back(it->second);
        }
    }
    const int blank_compact = static_cast<int>(unique_classes.size());
    unique_classes.push_back(blank_id);
    const int n_compact = static_cast<int>(unique_classes.size());

    // Pre-index active compact classes per 32-panel (256-col) column chunk
    const int n_panels = (V_ctc + 7) / 8;
    constexpr int kChunkPanels = 32; // 256 cols
    const int n_chunks = (n_panels + kChunkPanels - 1) / kChunkPanels;
    std::vector<std::vector<std::pair<int, int>>> chunk_active(n_chunks);
    for (int c = 0; c < n_compact; ++c) {
        int col = unique_classes[c];
        int ci = col / (kChunkPanels * 8);
        if (ci >= 0 && ci < n_chunks) {
            chunk_active[ci].push_back({col - ci * (kChunkPanels * 8), c});
        }
    }

    const int nt = (pool && pool->num_threads() > 1) ? std::min(pool->num_threads(), 16) : 1;
    std::vector<float> partial_max(static_cast<size_t>(nt) * T_enc, -1e30f);
    std::vector<float> partial_sum(static_cast<size_t>(nt) * T_enc, 0.0f);
    std::vector<float> compact_raw(static_cast<size_t>(T_enc) * n_compact, 0.0f);

    auto ctc_thread_work = [&](int tid, int active) {
        int c_begin = (n_chunks * tid) / active;
        int c_end   = (n_chunks * (tid + 1)) / active;
        float *pmax = partial_max.data() + static_cast<size_t>(tid) * T_enc;
        float *psum = partial_sum.data() + static_cast<size_t>(tid) * T_enc;
        constexpr int MC_STEP = 30;
        constexpr int MC_MAX = 40;
        alignas(64) float tile[MC_MAX * 256]; // 40 KB L1D-resident!

        for (int ci = c_begin; ci < c_end; ++ci) {
            int pb = ci * kChunkPanels;
            int pe = std::min(pb + kChunkPanels, n_panels);
            int ncols = std::min((pe - pb) * 8, V_ctc - pb * 8);
            const auto &act_cols = chunk_active[ci];

            for (int m0 = 0; m0 < T_enc; ) {
                int rem = T_enc - m0;
                int mc = (rem <= MC_MAX) ? rem : MC_STEP;
                neon::gemm_panels_tile_q8_8x4(
                    aq.data() + static_cast<size_t>(m0) * D,
                    as.data() + static_cast<size_t>(m0) * (D / kActGroup),
                    model.align.ctc, pb, pe, tile, mc, 256, false
                );
                for (int r = 0; r < mc; ++r) {
                    int t = m0 + r;
                    const float *row = tile + r * 256;
                    float chunk_lse = neon::logsumexp_f32(row, ncols);
                    if (pmax[t] < -1e29f) {
                        pmax[t] = chunk_lse;
                        psum[t] = 1.0f;
                    } else if (chunk_lse > pmax[t]) {
                        psum[t] = psum[t] * std::exp(pmax[t] - chunk_lse) + 1.0f;
                        pmax[t] = chunk_lse;
                    } else {
                        psum[t] += std::exp(chunk_lse - pmax[t]);
                    }
                    if (!act_cols.empty()) {
                        float *dst = compact_raw.data() + static_cast<size_t>(t) * n_compact;
                        for (const auto &kv : act_cols) {
                            dst[kv.second] = row[kv.first];
                        }
                    }
                }
                m0 += mc;
            }
        }
    };

    if (nt > 1) pool->parallel_for_threads_capped(nt, ctc_thread_work);
    else ctc_thread_work(0, 1);

    // Combine <= 4 threads' online logsumexp per frame -> exact compact_lp
    std::vector<float> compact_lp(static_cast<size_t>(T_enc * split) * n_compact);
    for (int t = 0; t < T_enc; ++t) {
        float gmax = -1e30f;
        for (int tid = 0; tid < nt; ++tid) {
            float m = partial_max[static_cast<size_t>(tid) * T_enc + t];
            if (m > gmax) gmax = m;
        }
        float gsum = 0.0f;
        for (int tid = 0; tid < nt; ++tid) {
            float m = partial_max[static_cast<size_t>(tid) * T_enc + t];
            float s = partial_sum[static_cast<size_t>(tid) * T_enc + t];
            if (m > -1e29f) gsum += s * std::exp(m - gmax);
        }
        float lse = gmax + std::log(gsum);
        const float *raw = compact_raw.data() + static_cast<size_t>(t) * n_compact;
        for (int s = 0; s < split; ++s) {
            float *dst = compact_lp.data() + static_cast<size_t>(t * split + s) * n_compact;
            for (int c = 0; c < n_compact; ++c) {
                dst[c] = raw[c] - lse;
            }
        }
    }

    // 3. Exact CTC Viterbi forced alignment
    std::vector<std::pair<int, int>> label_spans;
    if (!ctc_viterbi_forced_align(compact_lp.data(), T_enc * split, n_compact, compact_targets, blank_compact, label_spans)) {
        out.error = "CTC forced alignment failed";
        if (timings) timings->ctc_ms = now_ms() - t0;
        return out;
    }

    const int step = sub_f / split;
    std::vector<std::string> timed_words;
    std::vector<std::pair<int, int>> word_anchors;
    size_t li = 0;
    for (const auto &wl : words_labels) {
        if (wl.second.empty()) continue;
        int start_f = label_spans[li].first * step;
        int end_f = label_spans[li + wl.second.size() - 1].second * step;
        li += wl.second.size();
        timed_words.push_back(wl.first);
        word_anchors.push_back({start_f, end_f});
    }
    double t1 = now_ms();

    // 4. Optional 10 ms word-boundary refinement head
    bool refined_ok = false;
    std::vector<std::pair<int, int>> final_bounds;
    if (use_boundary_head && enc_h18 && !word_anchors.empty()) {
        std::vector<double> start_sc, end_sc;
        run_word_boundary_head(model, enc_h18, T_enc, mel, T_mel, start_sc, end_sc, pool);
        refined_ok = place_word_boundaries(
            start_sc, end_sc, word_anchors,
            model.hdr.wb_window_frames,
            static_cast<double>(model.hdr.wb_penalty),
            model.hdr.wb_min_dur_frames,
            final_bounds
        );
        if (!refined_ok) {
            out.error = "Infeasible word boundary placement; fell back to CTC times";
        }
    }
    double t2 = now_ms();

    out.words.resize(timed_words.size());
    for (size_t i = 0; i < timed_words.size(); ++i) {
        int sf = refined_ok ? final_bounds[i].first : word_anchors[i].first;
        int ef = refined_ok ? final_bounds[i].second : std::min(word_anchors[i].second, T_mel);
        out.words[i].text = timed_words[i];
        out.words[i].start_s = std::round(sf * hop_s * 100.0f) / 100.0f;
        out.words[i].end_s = std::round(ef * hop_s * 100.0f) / 100.0f;
    }

    if (timings) {
        timings->ctc_ms = t1 - t0;
        timings->boundary_ms = t2 - t1;
    }
    return out;
}

} // namespace ct2n
