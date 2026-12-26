#ifndef CT2N_AUDIO_H
#define CT2N_AUDIO_H

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace ct2n {

class ThreadPool;

// Load a WAV file (16-bit PCM, 24-bit PCM, 32-bit float; mono or multi-channel)
// and convert to 16 kHz mono float32 in [-1, 1].
bool load_wav_16k(const std::string &path, std::vector<float> &pcm_out);

// Energy-based long-audio splitter matching CohereAsrFeatureExtractor exactly:
// Clips <= 30.0s (max_audio_clip_s - overlap_chunk_second) return a single chunk [(0, N)].
// Longer audio splits at minimum RMS energy within 1600-sample windows in trailing 5s.
std::vector<std::pair<size_t, size_t>> split_audio_chunks_energy(
    const float *pcm, size_t n_samples,
    float max_audio_clip_s = 35.0f,
    float overlap_chunk_second = 5.0f,
    int min_energy_window_samples = 1600
);

// Extract normalized log-Mel spectrogram [T_mel, 128] matching CohereAsrFeatureExtractor.
// mel_filters has shape [128, 257] (Slaney filterbank generated from HF config).
// Returns T_mel (number of valid frames).
int extract_log_mel(
    const float *pcm, size_t n_samples,
    const float *mel_filters,
    float preemphasis,
    float dither,
    std::vector<float> &mel_out,
    ThreadPool *pool
);

} // namespace ct2n

#endif /* CT2N_AUDIO_H */
