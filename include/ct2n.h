#ifndef CT2N_H
#define CT2N_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ct2n_model ct2n_model;
typedef struct ct2n_context ct2n_context;

typedef enum ct2n_transcript_mode {
    CT2N_MODE_VERBATIM = 0,
    CT2N_MODE_CLEAN = 1,
} ct2n_transcript_mode;

typedef struct ct2n_params {
    const char *language;            /* ISO-639-1 code ("en", "ja", ...) or NULL/"auto" */
    ct2n_transcript_mode mode;       /* CT2N_MODE_VERBATIM or CT2N_MODE_CLEAN */
    int timestamps;                  /* 1 = compute word-level timestamps (CTC + boundary head), 0 = text only */
    int boundary_refinement;         /* 1 = refine CTC anchors with 10ms boundary head (default 1 when timestamps=1) */
    int n_threads;                   /* number of worker threads (default 4) */
    int decode_threads;              /* threads for memory-bound M=1 decode (0 = auto: 1 on RPi5, n_threads otherwise) */
    int max_tokens;                  /* max decoder tokens per chunk (default 512) */
    int dither;                      /* 1 = deterministic length-seeded dither (1e-5), 0 = off */
} ct2n_params;

typedef struct ct2n_word {
    char *text;                      /* UTF-8 word string (owned by ct2n_result) */
    float start_s;                   /* start time in seconds (10 ms resolution) */
    float end_s;                     /* end time in seconds (10 ms resolution) */
} ct2n_word;

typedef struct ct2n_timings {
    double audio_s;                  /* input audio duration in seconds */
    double frontend_ms;              /* mel spectrogram extraction */
    double encoder_ms;               /* subsampler + 24 Conformer blocks + cross-KV proj */
    double decoder_prefill_ms;       /* batched 6-token prompt prefill */
    double decoder_decode_ms;        /* autoregressive token generation */
    double align_ctc_ms;             /* CTC word-timestamp head + forced alignment */
    double align_boundary_ms;        /* word-boundary refinement head + DP */
    double total_ms;                 /* end-to-end wall time */
    int n_mel_frames;
    int n_enc_frames;
    int n_tokens_generated;
    int n_chunks;
} ct2n_timings;

typedef struct ct2n_result {
    char *text;                      /* full UTF-8 transcript */
    ct2n_word *words;                /* array of timed words (NULL if timestamps=0) */
    size_t n_words;
    int32_t *token_ids;              /* generated token IDs (excluding prompt) */
    size_t n_tokens;
    ct2n_timings timings;
    char *alignment_error;           /* NULL on success */
} ct2n_result;

/* Returns default parameters (language="en", mode=VERBATIM, timestamps=1, n_threads=4). */
ct2n_params ct2n_default_params(void);

/* Load a standard Hugging Face model directory or model.safetensors path directly into memory.
 * Packs & fuses weights in parallel C++20 into a page-aligned RAM arena (writes zero cache files). */
ct2n_model *ct2n_load_model(const char *path);
void ct2n_free_model(ct2n_model *model);

/* Create a reusable inference context (owns thread pool and scratch arena). */
ct2n_context *ct2n_create_context(const ct2n_model *model, int n_threads);
void ct2n_free_context(ct2n_context *ctx);

/* Transcribe 16 kHz mono float32 PCM samples in [-1, 1]. Returns 0 on success. */
int ct2n_transcribe_pcm(
    ct2n_context *ctx,
    const float *pcm,
    size_t n_samples,
    const ct2n_params *params,
    ct2n_result *out_result
);

/* Convenience wrapper: load a 16-bit/32-bit PCM WAV file and transcribe. Returns 0 on success. */
int ct2n_transcribe_wav(
    ct2n_context *ctx,
    const char *wav_path,
    const ct2n_params *params,
    ct2n_result *out_result
);

void ct2n_free_result(ct2n_result *result);

#ifdef __cplusplus
}
#endif

#endif /* CT2N_H */
