#include "audio.h"
#include "kernels.h"
#include "thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace ct2n {

static constexpr int kSampleRate = 16000;
static constexpr int kNfft = 512;
static constexpr int kNfftBins = kNfft / 2 + 1; // 257
static constexpr int kWinLength = 400;
static constexpr int kHopLength = 160;
static constexpr int kNMels = 128;
static constexpr float kLogZeroGuard = 5.9604644775390625e-8f; // 2^-24
static constexpr float kNormEps = 1e-5f;

bool load_wav_16k(const std::string &path, std::vector<float> &pcm_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "ct2n: cannot open wav %s\n", path.c_str());
        return false;
    }
    char riff[12];
    f.read(riff, 12);
    if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        std::fprintf(stderr, "ct2n: invalid WAV header in %s\n", path.c_str());
        return false;
    }

    uint16_t audio_fmt = 0, n_channels = 0, bits_per_sample = 0;
    uint32_t sample_rate = 0;
    std::vector<uint8_t> raw_data;

    while (f) {
        char chunk_id[4];
        uint32_t chunk_size = 0;
        f.read(chunk_id, 4);
        f.read(reinterpret_cast<char *>(&chunk_size), 4);
        if (!f) break;

        if (std::memcmp(chunk_id, "fmt ", 4) == 0 && chunk_size >= 16) {
            std::vector<uint8_t> fmt(chunk_size);
            f.read(reinterpret_cast<char *>(fmt.data()), chunk_size);
            std::memcpy(&audio_fmt, fmt.data() + 0, 2);
            std::memcpy(&n_channels, fmt.data() + 2, 2);
            std::memcpy(&sample_rate, fmt.data() + 4, 4);
            std::memcpy(&bits_per_sample, fmt.data() + 14, 2);
            if (audio_fmt == 0xFFFE && chunk_size >= 40) {
                std::memcpy(&audio_fmt, fmt.data() + 24, 2);
            }
        } else if (std::memcmp(chunk_id, "data", 4) == 0) {
            raw_data.resize(chunk_size);
            f.read(reinterpret_cast<char *>(raw_data.data()), chunk_size);
            break;
        } else {
            f.seekg(chunk_size + (chunk_size & 1), std::ios::cur);
        }
    }

    if (raw_data.empty() || n_channels == 0 || sample_rate == 0) {
        std::fprintf(stderr, "ct2n: missing audio data in %s\n", path.c_str());
        return false;
    }

    const size_t bytes_per_sample = bits_per_sample / 8;
    const size_t frame_bytes = bytes_per_sample * n_channels;
    const size_t n_frames = raw_data.size() / frame_bytes;
    std::vector<float> mono(n_frames);

    for (size_t i = 0; i < n_frames; ++i) {
        double acc = 0.0;
        for (int c = 0; c < n_channels; ++c) {
            const uint8_t *p = raw_data.data() + i * frame_bytes + c * bytes_per_sample;
            float s = 0.0f;
            if (audio_fmt == 1 && bits_per_sample == 16) {
                int16_t v;
                std::memcpy(&v, p, 2);
                s = static_cast<float>(v) / 32768.0f;
            } else if (audio_fmt == 1 && bits_per_sample == 24) {
                int32_t v = (static_cast<int32_t>(p[0])) |
                            (static_cast<int32_t>(p[1]) << 8) |
                            (static_cast<int32_t>(static_cast<int8_t>(p[2])) << 16);
                s = static_cast<float>(v) / 8388608.0f;
            } else if (audio_fmt == 1 && bits_per_sample == 32) {
                int32_t v;
                std::memcpy(&v, p, 4);
                s = static_cast<float>(v) / 2147483648.0f;
            } else if (audio_fmt == 3 && bits_per_sample == 32) {
                std::memcpy(&s, p, 4);
            } else {
                std::fprintf(stderr, "ct2n: unsupported WAV fmt=%u bits=%u\n", audio_fmt, bits_per_sample);
                return false;
            }
            acc += s;
        }
        mono[i] = static_cast<float>(acc / n_channels);
    }

    if (sample_rate == static_cast<uint32_t>(kSampleRate)) {
        pcm_out = std::move(mono);
    } else {
        // High-quality linear-resampling fallback for non-16kHz WAVs
        size_t n_out = static_cast<size_t>(std::llround(
            static_cast<double>(n_frames) * kSampleRate / sample_rate));
        pcm_out.resize(n_out);
        double ratio = static_cast<double>(sample_rate) / kSampleRate;
        for (size_t i = 0; i < n_out; ++i) {
            double src = i * ratio;
            size_t idx = static_cast<size_t>(src);
            double frac = src - idx;
            float a = mono[std::min(idx, n_frames - 1)];
            float b = mono[std::min(idx + 1, n_frames - 1)];
            pcm_out[i] = static_cast<float>(a + frac * (b - a));
        }
    }
    return true;
}

static size_t find_split_point_energy(
    const float *pcm, size_t start_idx, size_t end_idx, int win_samples
) {
    size_t seg_len = end_idx - start_idx;
    if (seg_len <= static_cast<size_t>(win_samples)) {
        return (start_idx + end_idx) / 2;
    }
    double min_e = 1e30;
    size_t quietest = start_idx;
    size_t upper = seg_len - static_cast<size_t>(win_samples);
    for (size_t i = 0; i < upper; i += static_cast<size_t>(win_samples)) {
        double ss = 0.0;
        const float *w = pcm + start_idx + i;
        for (int j = 0; j < win_samples; ++j) ss += static_cast<double>(w[j]) * w[j];
        double e = std::sqrt(ss / win_samples);
        if (e < min_e) {
            min_e = e;
            quietest = start_idx + i;
        }
    }
    return quietest;
}

std::vector<std::pair<size_t, size_t>> split_audio_chunks_energy(
    const float *pcm, size_t n_samples,
    float max_audio_clip_s, float overlap_chunk_second, int min_energy_window_samples
) {
    double dur_s = static_cast<double>(n_samples) / kSampleRate;
    double fast_thresh = std::max(0.0, static_cast<double>(max_audio_clip_s - overlap_chunk_second));
    if (dur_s <= fast_thresh) {
        return {{0, n_samples}};
    }
    size_t chunk_size = std::max<size_t>(1, static_cast<size_t>(std::llround(max_audio_clip_s * kSampleRate)));
    size_t boundary_ctx = std::max<size_t>(1, static_cast<size_t>(std::llround(overlap_chunk_second * kSampleRate)));
    if (n_samples <= chunk_size) {
        return {{0, n_samples}};
    }

    std::vector<std::pair<size_t, size_t>> chunks;
    size_t idx = 0;
    while (idx < n_samples) {
        if (idx + chunk_size >= n_samples) {
            chunks.push_back({idx, n_samples});
            break;
        }
        size_t search_start = (idx + chunk_size > boundary_ctx) ? (idx + chunk_size - boundary_ctx) : idx;
        if (search_start < idx) search_start = idx;
        size_t search_end = std::min(idx + chunk_size, n_samples);
        size_t split = (search_end <= search_start)
            ? (idx + chunk_size)
            : find_split_point_energy(pcm, search_start, search_end, min_energy_window_samples);
        split = std::max(idx + 1, std::min(split, n_samples));
        chunks.push_back({idx, split});
        idx = split;
    }
    return chunks;
}

// Precomputed 256-point complex FFT -> 512-point real FFT tables (2x faster than 512-pt complex!)
struct Fft512Tables {
    static constexpr int kHalf = kNfft / 2; // 256
    uint16_t bitrev[kHalf];
    float tw_re[kHalf / 2];
    float tw_im[kHalf / 2];
    float rfft_re[kHalf / 2 + 1]; // cos(-2*pi*k/512) for k=0..128
    float rfft_im[kHalf / 2 + 1]; // sin(-2*pi*k/512) for k=0..128
    float hann_512[kNfft]; // 400-sample periodic=False Hann window centered in 512

    Fft512Tables() {
        for (int i = 0; i < kHalf; ++i) {
            int r = 0;
            for (int b = 0; b < 8; ++b) {
                if (i & (1 << b)) r |= (1 << (7 - b));
            }
            bitrev[i] = static_cast<uint16_t>(r);
        }
        constexpr double kPi = 3.14159265358979323846;
        for (int k = 0; k < kHalf / 2; ++k) {
            double ang = -2.0 * kPi * k / kHalf;
            tw_re[k] = static_cast<float>(std::cos(ang));
            tw_im[k] = static_cast<float>(std::sin(ang));
        }
        for (int k = 0; k <= kHalf / 2; ++k) {
            double ang = -2.0 * kPi * k / kNfft;
            rfft_re[k] = static_cast<float>(std::cos(ang));
            rfft_im[k] = static_cast<float>(std::sin(ang));
        }
        std::memset(hann_512, 0, sizeof(hann_512));
        // torch.stft centers win_length=400 inside n_fft=512: left pad = (512 - 400) / 2 = 56
        // torch.hann_window(400, periodic=False): 0.5 * (1 - cos(2*pi*n / (400 - 1)))
        const int left = (kNfft - kWinLength) / 2;
        for (int n = 0; n < kWinLength; ++n) {
            hann_512[left + n] = static_cast<float>(
                0.5 * (1.0 - std::cos(2.0 * kPi * n / (kWinLength - 1)))
            );
        }
    }
};

static const Fft512Tables &fft_tables() {
    static const Fft512Tables tbl;
    return tbl;
}

static inline void fft512_power(const float *frame, float *power_257) {
    const auto &tbl = fft_tables();
    constexpr int H = kNfft / 2; // 256
    alignas(64) float re[H];
    alignas(64) float im[H];

    // Pack real 512-point windowed frame into 256 complex samples: z[n] = x[2n] + i*x[2n+1]
    for (int i = 0; i < H; ++i) {
        int j = tbl.bitrev[i];
        re[i] = frame[2 * j]     * tbl.hann_512[2 * j];
        im[i] = frame[2 * j + 1] * tbl.hann_512[2 * j + 1];
    }

    // 256-point radix-2 FFT
    for (int len = 2; len <= H; len <<= 1) {
        int half = len >> 1;
        int step = H / len;
        for (int i = 0; i < H; i += len) {
            for (int j = 0; j < half; ++j) {
                float wr = tbl.tw_re[j * step];
                float wi = tbl.tw_im[j * step];
                float ur = re[i + j];
                float ui = im[i + j];
                float vr = re[i + j + half];
                float vi = im[i + j + half];
                float tr = wr * vr - wi * vi;
                float ti = wr * vi + wi * vr;
                re[i + j] = ur + tr;
                im[i + j] = ui + ti;
                re[i + j + half] = ur - tr;
                im[i + j + half] = ui - ti;
            }
        }
    }

    // Unpack 256-pt complex DFT Z[k] -> 257-bin real DFT power |X[k]|^2
    float dc = re[0] + im[0];
    float nyq = re[0] - im[0];
    power_257[0] = dc * dc;
    power_257[H] = nyq * nyq;

    // For k = 1..127 and mirror m = 256 - k:
    // E = 0.5 * (Z[k] + conj(Z[m])), O = -0.5i * (Z[k] - conj(Z[m]))
    // X[k] = E + W^k * O, X[m] = conj(E - W^k * O)
    for (int k = 1; k < H / 2; ++k) {
        int m = H - k;
        float er = 0.5f * (re[k] + re[m]);
        float ei = 0.5f * (im[k] - im[m]);
        float or_ = 0.5f * (im[k] + im[m]);
        float oi = 0.5f * (re[m] - re[k]);

        float wr = tbl.rfft_re[k];
        float wi = tbl.rfft_im[k];
        float tr = wr * or_ - wi * oi;
        float ti = wr * oi + wi * or_;

        float xkr = er + tr, xki = ei + ti;
        float xmr = er - tr, xmi = -(ei - ti);
        power_257[k] = xkr * xkr + xki * xki;
        power_257[m] = xmr * xmr + xmi * xmi;
    }
    // k = 128 (H/2): Z[128] = re[128] + i*im[128], W^128 = -i
    {
        float xkr = re[H / 2];
        float xki = -im[H / 2];
        power_257[H / 2] = xkr * xkr + xki * xki;
    }
}

int extract_log_mel(
    const float *pcm, size_t n_samples,
    const float *mel_filters,
    float preemphasis,
    float dither,
    std::vector<float> &mel_out,
    ThreadPool *pool
) {
    if (n_samples < 2 || n_samples > (1ULL << 29)) return 0;

    // 1. Copy + optional fast deterministic Gaussian dither + pre-emphasis, zero-padded by n_fft/2=256
    const int pad = kNfft / 2;
    std::vector<float> sig(n_samples + 2 * pad, 0.0f);
    float *s = sig.data() + pad;
    std::copy_n(pcm, n_samples, s);

    if (dither > 0.0f) {
        // Fast deterministic xorshift32 + Box-Muller Gaussian dither (~0.5 ms vs 231 ms libstdc++ on Clang!)
        uint32_t state = static_cast<uint32_t>(n_samples) ^ 0x9E3779B9u;
        if (state == 0) state = 1;
        auto next_u32 = [&]() -> uint32_t {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        constexpr float kInv24 = 1.0f / 16777216.0f;
        constexpr float kTwoPi = 6.2831853071795864769f;
        size_t i = 0;
        for (; i + 1 < n_samples; i += 2) {
            float u1 = (static_cast<float>(next_u32() >> 8) + 0.5f) * kInv24;
            float u2 = (static_cast<float>(next_u32() >> 8) + 0.5f) * kInv24;
            float mag = dither * std::sqrt(-2.0f * std::log(u1));
            float ang = kTwoPi * u2;
            s[i]     += mag * std::cos(ang);
            s[i + 1] += mag * std::sin(ang);
        }
        if (i < n_samples) {
            float u1 = (static_cast<float>(next_u32() >> 8) + 0.5f) * kInv24;
            float u2 = (static_cast<float>(next_u32() >> 8) + 0.5f) * kInv24;
            s[i] += dither * std::sqrt(-2.0f * std::log(u1)) * std::cos(kTwoPi * u2);
        }
    }

    if (preemphasis > 0.0f) {
        for (size_t i = n_samples - 1; i >= 1; --i) {
            s[i] = s[i] - preemphasis * s[i - 1];
        }
    }

    // Valid frames matching CohereAsrFeatureExtractor:
    // features_lengths = (audio_lengths + 2*(n_fft//2) - n_fft) // hop_length = n_samples // 160
    const int T_mel = static_cast<int>(n_samples / kHopLength);
    if (T_mel <= 0) return 0;

    mel_out.resize(static_cast<size_t>(T_mel) * kNMels);

    // Precompute nonzero [k_lo, k_hi) spans for the triangular Slaney mel filterbank (~25x fewer MACs!)
    int k_lo[kNMels];
    int k_hi[kNMels];
    for (int m = 0; m < kNMels; ++m) {
        const float *fb = mel_filters + static_cast<size_t>(m) * kNfftBins;
        int lo = 0;
        while (lo < kNfftBins && fb[lo] == 0.0f) ++lo;
        int hi = kNfftBins;
        while (hi > lo && fb[hi - 1] == 0.0f) --hi;
        k_lo[m] = lo;
        k_hi[m] = hi;
    }

    // 2. Parallel STFT + Sparse Slaney Mel filterbank + log
    auto frame_work = [&](int t_begin, int t_end) {
        alignas(64) float power[kNfftBins + 3];
        power[257] = power[258] = power[259] = 0.0f;
        for (int t = t_begin; t < t_end; ++t) {
            const float *frame = sig.data() + static_cast<size_t>(t) * kHopLength;
            fft512_power(frame, power);

            float *out_row = mel_out.data() + static_cast<size_t>(t) * kNMels;
            for (int m = 0; m < kNMels; ++m) {
                const float *fb = mel_filters + static_cast<size_t>(m) * kNfftBins;
                int lo = k_lo[m], hi = k_hi[m];
                float val = 0.0f;
                int k = lo;
#if defined(__aarch64__) || defined(__arm64__)
                if (hi - lo >= 4) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (; k + 4 <= hi; k += 4) {
                        acc = vfmaq_f32(acc, vld1q_f32(fb + k), vld1q_f32(power + k));
                    }
                    val = vaddvq_f32(acc);
                }
#endif
                for (; k < hi; ++k) val += fb[k] * power[k];
                out_row[m] = std::log(val + kLogZeroGuard);
            }
        }
    };

    if (pool && T_mel >= 64) {
        pool->parallel_for(T_mel, 32, frame_work);
    } else {
        frame_work(0, T_mel);
    }

    // 3. Per-feature normalization (unbiased variance ddof=1 over valid T_mel frames, NEON-vectorized!)
    alignas(64) double mean[kNMels] = {0.0};
    alignas(64) double var[kNMels] = {0.0};
    for (int t = 0; t < T_mel; ++t) {
        const float *row = mel_out.data() + static_cast<size_t>(t) * kNMels;
        for (int m = 0; m < kNMels; ++m) mean[m] += row[m];
    }
    for (int m = 0; m < kNMels; ++m) mean[m] /= static_cast<double>(T_mel);

    for (int t = 0; t < T_mel; ++t) {
        const float *row = mel_out.data() + static_cast<size_t>(t) * kNMels;
        for (int m = 0; m < kNMels; ++m) {
            double d = row[m] - mean[m];
            var[m] += d * d;
        }
    }
    alignas(64) float fmean[kNMels];
    alignas(64) float finv_std[kNMels];
    double denom = (T_mel > 1) ? static_cast<double>(T_mel - 1) : 1.0;
    for (int m = 0; m < kNMels; ++m) {
        fmean[m] = static_cast<float>(mean[m]);
        float sd = static_cast<float>(std::sqrt(var[m] / denom));
        finv_std[m] = 1.0f / (sd + kNormEps);
    }

    auto norm_work = [&](int t_begin, int t_end) {
        for (int t = t_begin; t < t_end; ++t) {
            float *row = mel_out.data() + static_cast<size_t>(t) * kNMels;
#if defined(__aarch64__) || defined(__arm64__)
            for (int m = 0; m < kNMels; m += 8) {
                float32x4_t v0 = vsubq_f32(vld1q_f32(row + m + 0), vld1q_f32(fmean + m + 0));
                float32x4_t v1 = vsubq_f32(vld1q_f32(row + m + 4), vld1q_f32(fmean + m + 4));
                vst1q_f32(row + m + 0, vmulq_f32(v0, vld1q_f32(finv_std + m + 0)));
                vst1q_f32(row + m + 4, vmulq_f32(v1, vld1q_f32(finv_std + m + 4)));
            }
#else
            for (int m = 0; m < kNMels; ++m) {
                row[m] = (row[m] - fmean[m]) * finv_std[m];
            }
#endif
        }
    };
    if (pool && T_mel >= 256) pool->parallel_for(T_mel, 64, norm_work);
    else norm_work(0, T_mel);

    return T_mel;
}

} // namespace ct2n
