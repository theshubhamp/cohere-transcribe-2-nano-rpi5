#ifndef CT2N_KERNELS_H
#define CT2N_KERNELS_H

#include <cstddef>
#include <cstdint>

namespace ct2n {

class ThreadPool;

static constexpr int kActGroup = 128;

// Quantized activation matrix in K=128 block format.
// For row m and group g in [0, K/128):
//   real(m, 128*g + j) ~= q[m*K + 128*g + j] * scales[m*(K/128) + g]
struct ActQ8 {
    int8_t *q;
    float *scales;
    int M;
    int K;
};

// Packed weight matrix in [N_pad/8, K/4, 8, 4] format (NR=8, KR=4).
struct WeightQ8 {
    const int8_t *q;      // [N_pad/8, K/4, 8, 4]
    const float *scales;  // [N_pad]
    const float *bias;    // [N_pad] or nullptr
    int N;                // logical output channels (N_pad = (N+7)&~7)
    int K;                // input channels (multiple of 128)
};

// Packed symmetric 6-bit weight matrix (Q6_sym_G128, 6.125 bits/weight):
// [N_pad/8, K/128] contiguous 784-byte blocks (1:1 aligned with K=128 activation groups!):
//   bytes [  0..767]: 16 pairs x 48B: [16B nib_a][16B nib_b][16B hi2_ab]
//                     Each stored weight is unsigned u = q + 32 in [1..63] (zero SUB in inner loop!)
//   bytes [768..783]: 8x FP16 scales
struct WeightQ6 {
    const uint8_t *blocks; // [N_pad/8, K/128, 784]
    const float *bias;     // [N_pad] or nullptr
    int N;
    int K;                 // multiple of 128
};

// ---- Reference kernels (portable scalar C++, used for unit-test verification) ----
namespace ref {

void quantize_k128(const float *x, int M, int K, int8_t *q, float *scales);

void rmsnorm_f32(const float *x, const float *w, float *out, int M, int D, float eps);

void gemm_q8_8x4(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    float *c, int M, int ldc,
    bool accumulate
);

void dequant_row_q8_8x4(const WeightQ8 &W, int row, float *out);

} // namespace ref

// ---- Optimized ARMv8.2-A NEON (SDOT + FP16) kernels ----
namespace neon {

// Quantize [M, K] FP32 -> INT8 + per-128-element scales
void quantize_k128(const float *x, int M, int K, int8_t *q, float *scales);

// Quantize [M, K] FP32 -> INT8 + 1 scale per row (enables zero-break pure-INT32 8x8 SDOT!)
void quantize_row(const float *x, int M, int K, int8_t *q, float *scales);

// Fused RMSNorm(x, w, eps) -> quantize_k128 directly (no FP32 round-trip)
void rmsnorm_quantize_k128(
    const float *x, const float *w, int M, int K, float eps,
    int8_t *q, float *scales
);

// Fused RMSNorm(x, w, eps) -> per-row INT8 directly
void rmsnorm_quantize_row(
    const float *x, const float *w, int M, int K, float eps,
    int8_t *q, float *scales
);

// Fused SwiGLU(gate, up) = silu(gate) * up -> quantize_k128 directly.
// Input gu is [M, 2*H] where row m has gate at [0..H-1] and up at [H..2H-1].
void swiglu_quantize_k128(
    const float *gu, int M, int H,
    int8_t *q, float *scales
);

// Standard RMSNorm [M, D] -> FP32
void rmsnorm_f32(const float *x, const float *w, float *out, int M, int D, float eps);

// In-place per-head QK RMSNorm + half-split RoPE for a single [T, n_heads * head_dim] tensor.
// cos_table, sin_table have shape [max_pos, head_dim/2] (positions start at pos_offset).
void qk_norm_rope_f32(
    float *x, const float *norm_w,
    const float *cos_table, const float *sin_table,
    int T, int n_heads, int head_dim, int pos_offset, float eps
);

// Per-head RMSNorm without RoPE (for decoder cross-attention Q and K).
void head_rmsnorm_f32(
    float *x, const float *norm_w,
    int T, int n_heads, int head_dim, float eps
);

// GLU on [T, 2*C] -> [T, C]: out[c] = a[c] * sigmoid(b[c])
void glu_f32(const float *in, float *out, int T, int C);

// Conformer depthwise Conv1d (channel-last [T, C], kernel_size=9, pad=4, folded BN weights [9, C])
// fused with SiLU + K=128 INT8 quantization!
void dwconv1d_k9_silu_quantize_k128(
    const float *in, const float *w_kc, const float *bias,
    int T, int C,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
);

void dwconv1d_k9_silu_quantize_row(
    const float *in, const float *w_kc, const float *bias,
    int T, int C,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
);

// Main W8A8_K128 GEMM / GEMV dispatcher (multithreaded via pool).
// max_threads <= 0 uses all threads in pool.
void gemm_q8_8x4(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    float *c, int M, int ldc,
    bool accumulate,
    ThreadPool *pool,
    int max_threads = 0
);

// Pure-INT32 8x8 SDOT GEMM for per-row quantized activations (zero K=128 scale breaks, >525 GOPS on Pi 5!)
void gemm_q8_row(
    const int8_t *a_q, const float *a_s_row,
    const WeightQ8 &W,
    float *c, int M, int ldc,
    bool accumulate,
    ThreadPool *pool,
    int max_threads = 0
);

// Explicit M=1 GEMV variants for benchmarking 1-stream (1x8) vs 2-stream (1x16) DRAM bandwidth.
void gemv_q8_8x4_1x8(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    float *c, bool accumulate,
    ThreadPool *pool, int max_threads = 0
);
void gemv_q8_8x4_1x16(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    float *c, bool accumulate,
    ThreadPool *pool, int max_threads = 0
);

// Fused M=1 LM-head GEMV + argmax (zero 64 KB logits write/read round-trip!)
int32_t gemv_argmax_q8_8x4(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    ThreadPool *pool, int max_threads = 0
);

// Fused M=1 Decoder FFN Gate+Up GEMV -> SwiGLU -> K=128 INT8 quantize (L1D-resident, zero 24 KB temp!)
void fused_dec_ffn_gu_swiglu_q8(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W_gu,
    int H,
    int8_t *out_q, float *out_s,
    ThreadPool *pool, int max_threads = 0
);

// Symmetric 6-bit (Q6_sym_G128, 6.125 bpw) decoder GEMM/GEMV, fused SwiGLU, fused argmax & row dequant!
void gemm_q6_8x128(
    const int8_t *a_q, const float *a_s,
    const WeightQ6 &W,
    float *c, int M, int ldc,
    bool accumulate,
    ThreadPool *pool,
    int max_threads = 0
);

void fused_dec_ffn_gu_swiglu_q6(
    const int8_t *a_q, const float *a_s,
    const WeightQ6 &W_gu,
    int H,
    int8_t *out_q, float *out_s,
    ThreadPool *pool, int max_threads = 0
);

int32_t gemv_argmax_q6_8x128(
    const int8_t *a_q, const float *a_s,
    const WeightQ6 &W,
    ThreadPool *pool, int max_threads = 0
);

void dequant_row_q6_8x128(const WeightQ6 &W, int row, float *out);

// L1D-resident fused FFN Gate+Up GEMM -> SwiGLU -> K=128 INT8 quantize!
// Eliminates materializing the large [M, 2*H] FP32 intermediate buffer (5.9 MB at 25s).
// W_gu has shape [2*H, K] where rows [0..H-1] are gate_proj and [H..2*H-1] are up_proj.
// Writes quantized SwiGLU output directly into out_q [M, H] and out_s [M, H/128].
void fused_ffn_gu_swiglu_quantize_k128(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W_gu,
    int M, int H,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
);

// Per-row INT8 input (pure-INT32 8x8 SDOT!) -> L1D SwiGLU -> K=128 INT8 output for ffn_down!
void fused_ffn_gu_swiglu_row_to_k128(
    const int8_t *a_q, const float *a_s_row,
    const WeightQ8 &W_gu,
    int M, int H,
    int8_t *out_q, float *out_s,
    ThreadPool *pool
);

// L1D-resident fused Conformer conv_pw1 GEMM [M, 2*D] -> GLU [M, D] (zero [M, 2*D] buffer!).
// D must be a multiple of 64.
void fused_conv_pw1_glu(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W_pw1,
    int M, int D,
    float *out,
    ThreadPool *pool
);

void fused_conv_pw1_glu_row(
    const int8_t *a_q, const float *a_s_row,
    const WeightQ8 &W_pw1,
    int M, int D,
    float *out,
    ThreadPool *pool
);

// Single-thread tiled GEMM over a contiguous slice of 8-col weight panels [p_begin, p_end)
// into a local L1D tile dst[M, ldc] (panel p writes columns (p - p_begin)*8 .. +7).
// Used by fused per-head QKV+SDPA, fused CTC+logsumexp, and tiled 5-tap dilated conv!
void gemm_panels_tile_q8_8x4(
    const int8_t *a_q, const float *a_s,
    const WeightQ8 &W,
    int p_begin, int p_end,
    float *dst, int M, int ldc,
    bool accumulate
);

void gemm_panels_tile_q8_row(
    const int8_t *a_q, const float *a_s_row,
    const WeightQ8 &W,
    int p_begin, int p_end,
    float *dst, int M, int ldc,
    bool accumulate
);

// Fused 4-row softmax + interleaved FP16 packing pw[tk*4 + 0..3] for encoder 4x4 SDPA!
void softmax_4x_pack_f16(
    float *s0, float *s1, float *s2, float *s3,
    int T, uint16_t *pw_f16
);

// Extract single row `row` from packed WeightQ8 (used for tied embed_tokens lookup).
void dequant_row_q8_8x4(const WeightQ8 &W, int row, float *out);

// Vectorized residual add: dst[i] += src[i]
void add_f32(float *dst, const float *src, size_t n);

// Vectorized SiLU in-place: x = x / (1 + exp(-x))
void silu_inplace_f32(float *x, size_t n);

// Vectorized softmax in-place over length n
void softmax_inplace_f32(float *x, int n);

// Fast FP32 -> FP16 and FP16 -> FP32 conversion (for decoder KV cache)
void f32_to_f16(const float *src, uint16_t *dst, size_t n);
void f16_to_f32(const uint16_t *src, float *dst, size_t n);

// Dot product: FP32 query [D] dot FP16 key [D] -> float
float dot_f32_f16(const float *q, const uint16_t *k, int D);

// Axpy: dst[0..D-1] += alpha * fp16_to_f32(v[0..D-1])
void axpy_f32_f16(float *dst, const uint16_t *v, float alpha, int D);

// Dot product: FP32 query [D] dot FP32 key [D] -> float
float dot_f32_f32(const float *q, const float *k, int D);

// Axpy: dst[0..D-1] += alpha * v[0..D-1]
void axpy_f32_f32(float *dst, const float *v, float alpha, int D);

// Register-resident FP16 single-head attention (D=128):
// Computes out[128] = softmax((q[128] @ K[T, 128]^T) * scale) @ V[T, 128]
// using native ARMv8.2-A vfmaq_f16 with zero heap allocation.
void attn_head_f16_d128(
    const float *q_f32, const uint16_t *k_f16, const uint16_t *v_f16,
    int T, float scale, float *scores_scratch, float *out_f32
);

// L3-resident INT8-K + Sparse-FP16-V single-head cross-attention (D=128):
// k_packed has shape [T_pad/4, 32, 4, 4] (4 keys packed per 16B SDOT block), k_scales has [T_pad].
void pack_k4_i8_d128(
    const float *k_rows, int n_valid,
    int8_t *k_packed_out, float *k_scales_out
);
void attn_head_k8_v16_d128(
    const float *q_f32,
    const int8_t *k_packed, const float *k_scales,
    const uint16_t *v_f16,
    int T, float scale, float *scores_scratch, float *out_f32
);

// Fast NEON logsumexp over n floats
float logsumexp_f32(const float *x, int n);

// Fast NEON argmax over n floats
int32_t argmax_f32(const float *x, int n);

} // namespace neon
} // namespace ct2n

#endif /* CT2N_KERNELS_H */
