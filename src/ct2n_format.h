#ifndef CT2N_FORMAT_H
#define CT2N_FORMAT_H

#include <stdint.h>

#define CT2N_MAGIC   0x4E325443u /* "CT2N" little-endian */
#define CT2N_VERSION 1u
#define CT2N_ALIGN   64u

/* Quantization / storage types */
typedef enum ct2n_dtype {
    CT2N_DTYPE_F32        = 0, /* raw float32 */
    CT2N_DTYPE_Q8_8X4     = 1, /* per-channel int8 packed in [N/8, K/4, 8, 4] (NR=8, KR=4); scales in separate F32 tensor */
    CT2N_DTYPE_I32        = 2, /* raw int32 */
    CT2N_DTYPE_U8         = 3, /* raw uint8 / UTF-8 blobs */
    CT2N_DTYPE_Q6_8X128   = 4, /* symmetric int6 (Q6_sym_G128, 6.125 bpw) packed in [N/8, K/128] blocks of 784B (16x48B nib+hi2 + 16B FP16 scales) */
} ct2n_dtype;

/* Activation group size for W8A8 SDOT kernels (must divide every K). */
#define CT2N_ACT_GROUP_SIZE 128

typedef struct ct2n_file_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t header_bytes;

    /* Model architecture hyperparameters */
    int32_t n_mel_bins;          /* 128 */
    int32_t enc_layers;          /* 24 */
    int32_t enc_dim;             /* 768 */
    int32_t enc_heads;           /* 8 */
    int32_t enc_head_dim;        /* 96 */
    int32_t enc_ffn_dim;         /* 2304 */
    int32_t enc_conv_kernel;     /* 9 */
    int32_t sub_channels;        /* 256 */
    int32_t sub_factor;          /* 8 */

    int32_t dec_layers;          /* 4 */
    int32_t dec_dim;             /* 1024 */
    int32_t dec_heads;           /* 8 */
    int32_t dec_kv_heads;        /* 4 */
    int32_t dec_head_dim;        /* 128 */
    int32_t dec_ffn_dim;         /* 3072 */
    int32_t vocab_size;          /* 16384 */

    int32_t align_ctc_layer;     /* 8 */
    int32_t align_ctc_vocab;     /* 14965 */
    int32_t align_ctc_vocab_pad; /* 14968 */
    int32_t align_ctc_blank_id;  /* 14964 */
    int32_t align_bh_layer;      /* 18 */
    int32_t align_bh_dim;        /* 256 */
    int32_t align_bh_kernel;     /* 5 */
    int32_t align_bh_blocks;     /* 4 */

    /* Special token IDs */
    int32_t tok_decoder_start;   /* 13764 (▁) */
    int32_t tok_start_context;   /* 7 */
    int32_t tok_start_transcript;/* 4 */
    int32_t tok_pnc;             /* 5 */
    int32_t tok_verbatim;        /* 221 */
    int32_t tok_clean;           /* 222 */
    int32_t tok_unklang;         /* 21 */
    int32_t tok_eos;             /* 3 */
    int32_t tok_pad;             /* 2 */

    float rms_norm_eps;          /* 2^-32 */
    float rope_theta;            /* 10000.0 */
    float preemphasis;           /* 0.97 */
    float dither;                /* 1e-5 */
    int32_t wb_window_frames;    /* 48 */
    float wb_penalty;            /* 0.05 */
    int32_t wb_min_dur_frames;   /* 6 */
    uint32_t reserved[5];
} ct2n_file_header;

typedef struct ct2n_tensor_desc {
    char name[64];
    uint32_t dtype;
    uint32_t ndim;
    int32_t shape[4];
    uint64_t offset;             /* byte offset from start of file (64-byte aligned) */
    uint64_t nbytes;
} ct2n_tensor_desc;

#endif /* CT2N_FORMAT_H */
