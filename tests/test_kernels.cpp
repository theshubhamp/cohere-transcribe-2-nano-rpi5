#include "kernels.h"
#include "thread_pool.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <tuple>
#include <vector>

using namespace ct2n;

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void make_packed_weight(
    const std::vector<float> &w_f32, int N, int K,
    std::vector<int8_t> &packed, std::vector<float> &scales
) {
    int N_pad = (N + 7) & ~7;
    packed.assign(static_cast<size_t>(N_pad) * K, 0);
    scales.assign(N_pad, 1.0f);
    std::vector<int8_t> q(static_cast<size_t>(N_pad) * K, 0);

    for (int n = 0; n < N; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(w_f32[n * K + k]));
        float s = amax > 1e-12f ? amax / 127.0f : 1.0f;
        float inv = amax > 1e-12f ? 127.0f / amax : 0.0f;
        scales[n] = s;
        for (int k = 0; k < K; ++k) {
            int v = static_cast<int>(std::nearbyintf(w_f32[n * K + k] * inv));
            q[n * K + k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
    int n_panels = N_pad / 8;
    int k_chunks = K / 4;
    for (int p = 0; p < n_panels; ++p) {
        for (int k4 = 0; k4 < k_chunks; ++k4) {
            for (int r = 0; r < 8; ++r) {
                for (int j = 0; j < 4; ++j) {
                    packed[(static_cast<size_t>(p) * k_chunks + k4) * 32 + r * 4 + j] =
                        q[(p * 8 + r) * K + k4 * 4 + j];
                }
            }
        }
    }
}

static void test_gemm_correctness(ThreadPool &pool, int M, int N, int K, bool accumulate) {
    std::mt19937 rng(42 + M + N + K);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> a_f32(static_cast<size_t>(M) * K);
    std::vector<float> w_f32(static_cast<size_t>(N) * K);
    std::vector<float> bias(N);
    for (auto &v : a_f32) v = dist(rng);
    for (auto &v : w_f32) v = dist(rng);
    for (auto &v : bias) v = dist(rng);

    std::vector<int8_t> aq_ref(a_f32.size()), aq_neon(a_f32.size());
    std::vector<float> as_ref(M * (K / 128)), as_neon(M * (K / 128));
    ref::quantize_k128(a_f32.data(), M, K, aq_ref.data(), as_ref.data());
    neon::quantize_k128(a_f32.data(), M, K, aq_neon.data(), as_neon.data());

    int q_diffs = 0;
    for (size_t i = 0; i < aq_ref.size(); ++i) {
        if (std::abs(int(aq_ref[i]) - int(aq_neon[i])) > 1) ++q_diffs;
    }
    if (q_diffs > 0) {
        std::fprintf(stderr, "FAIL quantize_k128 diffs=%d\n", q_diffs);
        std::exit(1);
    }

    std::vector<int8_t> wq;
    std::vector<float> ws;
    make_packed_weight(w_f32, N, K, wq, ws);
    WeightQ8 W{wq.data(), ws.data(), bias.data(), N, K};

    std::vector<float> c_ref(static_cast<size_t>(M) * N, 0.5f);
    std::vector<float> c_neon(static_cast<size_t>(M) * N, 0.5f);

    ref::gemm_q8_8x4(aq_ref.data(), as_ref.data(), W, c_ref.data(), M, N, accumulate);
    neon::gemm_q8_8x4(aq_ref.data(), as_ref.data(), W, c_neon.data(), M, N, accumulate, &pool);

    float max_err = 0.0f;
    for (size_t i = 0; i < c_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(c_ref[i] - c_neon[i]));
    }
    if (max_err > 1e-4f) {
        std::fprintf(stderr, "FAIL gemm M=%d N=%d K=%d acc=%d max_err=%g\n", M, N, K, accumulate, max_err);
        std::exit(1);
    }
    std::printf("PASS gemm M=%3d N=%5d K=%4d acc=%d max_err=%.2e\n", M, N, K, accumulate, max_err);
}

static void bench_gemm(ThreadPool &pool, const char *label, int M, int N, int K, int iters, int max_threads = 0) {
    std::vector<int8_t> aq(static_cast<size_t>(M) * K, 17);
    std::vector<float> as(static_cast<size_t>(M) * (K / 128), 0.01f);
    int N_pad = (N + 7) & ~7;
    std::vector<int8_t> wq(static_cast<size_t>(N_pad) * K, 23);
    std::vector<float> ws(N_pad, 0.01f);
    std::vector<float> bias(N_pad, 0.0f);
    std::vector<float> c(static_cast<size_t>(M) * N, 0.0f);
    WeightQ8 W{wq.data(), ws.data(), bias.data(), N, K};

    // Warmup
    for (int i = 0; i < 5; ++i) {
        neon::gemm_q8_8x4(aq.data(), as.data(), W, c.data(), M, N, false, &pool, max_threads);
    }
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) {
        neon::gemm_q8_8x4(aq.data(), as.data(), W, c.data(), M, N, false, &pool, max_threads);
    }
    double ms = (now_ms() - t0) / iters;
    double gops = (2.0 * M * N * K) / (ms * 1e6);
    double gbps = (static_cast<double>(N_pad) * K + static_cast<double>(M) * K) / (ms * 1e6);
    std::printf("BENCH %-22s M=%3d N=%5d K=%4d | %6.3f ms | %6.1f GOPS | %5.1f GB/s\n",
                label, M, N, K, ms, gops, gbps);
}

static void bench_gemv_variant(
    ThreadPool &pool, const char *label, int N, int K, int iters, int max_threads, bool use_1x8
) {
    std::vector<int8_t> aq(static_cast<size_t>(K), 17);
    std::vector<float> as(static_cast<size_t>(K / 128), 0.01f);
    int N_pad = (N + 7) & ~7;
    std::vector<int8_t> wq(static_cast<size_t>(N_pad) * K, 23);
    std::vector<float> ws(N_pad, 0.01f);
    std::vector<float> bias(N_pad, 0.0f);
    std::vector<float> c(static_cast<size_t>(N), 0.0f);
    WeightQ8 W{wq.data(), ws.data(), bias.data(), N, K};

    auto run_once = [&]() {
        if (use_1x8) neon::gemv_q8_8x4_1x8(aq.data(), as.data(), W, c.data(), false, &pool, max_threads);
        else neon::gemv_q8_8x4_1x16(aq.data(), as.data(), W, c.data(), false, &pool, max_threads);
    };
    for (int i = 0; i < 5; ++i) run_once();
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) run_once();
    double ms = (now_ms() - t0) / iters;
    double gops = (2.0 * N * K) / (ms * 1e6);
    double gbps = (static_cast<double>(N_pad) * K + static_cast<double>(K)) / (ms * 1e6);
    std::printf("BENCH %-22s M=  1 N=%5d K=%4d | %6.3f ms | %6.1f GOPS | %5.1f GB/s\n",
                label, N, K, ms, gops, gbps);
}

static void bench_fused_ffn(ThreadPool &pool, const char *label, int M, int H, int K, int iters) {
    std::vector<int8_t> aq(static_cast<size_t>(M) * K, 17);
    std::vector<float> as(static_cast<size_t>(M) * (K / 128), 0.01f);
    int N = 2 * H;
    std::vector<int8_t> wq(static_cast<size_t>(N) * K, 23);
    std::vector<float> ws(N, 0.01f);
    std::vector<float> bias(N, 0.0f);
    std::vector<int8_t> out_q(static_cast<size_t>(M) * H, 0);
    std::vector<float> out_s(static_cast<size_t>(M) * (H / 128), 0.0f);
    WeightQ8 W{wq.data(), ws.data(), bias.data(), N, K};

    for (int i = 0; i < 5; ++i) {
        neon::fused_ffn_gu_swiglu_quantize_k128(aq.data(), as.data(), W, M, H, out_q.data(), out_s.data(), &pool);
    }
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) {
        neon::fused_ffn_gu_swiglu_quantize_k128(aq.data(), as.data(), W, M, H, out_q.data(), out_s.data(), &pool);
    }
    double ms = (now_ms() - t0) / iters;
    double gops = (2.0 * M * N * K) / (ms * 1e6);
    std::printf("BENCH %-22s M=%3d N=%5d K=%4d | %6.3f ms | %6.1f GOPS | (fused SwiGLU+Q8)\n",
                label, M, N, K, ms, gops);
}

int main() {
    ThreadPool pool(4);

    // Correctness tests including non-multiple-of-8 N (14965) and all M%8 tails (1, 6, 11, 13, 17, 31, 138)
    test_gemm_correctness(pool, 1, 1024, 1024, false);
    test_gemm_correctness(pool, 1, 16384, 1024, false);
    test_gemm_correctness(pool, 6, 6144, 1024, false);
    test_gemm_correctness(pool, 11, 2304, 768, false);
    test_gemm_correctness(pool, 13, 768, 2304, true);
    test_gemm_correctness(pool, 31, 4608, 768, false);
    test_gemm_correctness(pool, 138, 4608, 768, false);
    test_gemm_correctness(pool, 17, 14965, 768, false);

    // Fused RMSNorm + quantize check
    {
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        int M = 16, K = 768;
        std::vector<float> x(M * K), w(K), y_ref(M * K);
        for (auto &v : x) v = dist(rng);
        for (auto &v : w) v = dist(rng);
        ref::rmsnorm_f32(x.data(), w.data(), y_ref.data(), M, K, 1e-10f);
        std::vector<int8_t> q_ref(M * K), q_fused(M * K);
        std::vector<float> s_ref(M * (K / 128)), s_fused(M * (K / 128));
        ref::quantize_k128(y_ref.data(), M, K, q_ref.data(), s_ref.data());
        neon::rmsnorm_quantize_k128(x.data(), w.data(), M, K, 1e-10f, q_fused.data(), s_fused.data());
        int bad = 0;
        for (size_t i = 0; i < q_ref.size(); ++i) {
            if (std::abs(int(q_ref[i]) - int(q_fused[i])) > 1) ++bad;
        }
        if (bad > 0) {
            std::fprintf(stderr, "FAIL rmsnorm_quantize_k128 bad=%d\n", bad);
            return 1;
        }
        std::printf("PASS rmsnorm_quantize_k128\n");
    }

    // Fused FFN Gate+Up + SwiGLU + quantize_k128 correctness check
    {
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        int M = 37, K = 768, H = 2304;
        std::vector<float> a_f32(static_cast<size_t>(M) * K);
        std::vector<float> w_f32(static_cast<size_t>(2 * H) * K);
        std::vector<float> bias(2 * H);
        for (auto &v : a_f32) v = dist(rng);
        for (auto &v : w_f32) v = dist(rng);
        for (auto &v : bias) v = dist(rng);

        std::vector<int8_t> aq(a_f32.size());
        std::vector<float> as(M * (K / 128));
        neon::quantize_k128(a_f32.data(), M, K, aq.data(), as.data());

        std::vector<int8_t> wq;
        std::vector<float> ws;
        make_packed_weight(w_f32, 2 * H, K, wq, ws);
        WeightQ8 W{wq.data(), ws.data(), bias.data(), 2 * H, K};

        std::vector<float> gu_ref(static_cast<size_t>(M) * 2 * H);
        neon::gemm_q8_8x4(aq.data(), as.data(), W, gu_ref.data(), M, 2 * H, false, &pool);
        std::vector<int8_t> q_ref(static_cast<size_t>(M) * H), q_fused(static_cast<size_t>(M) * H);
        std::vector<float> s_ref(static_cast<size_t>(M) * (H / 128)), s_fused(static_cast<size_t>(M) * (H / 128));
        neon::swiglu_quantize_k128(gu_ref.data(), M, H, q_ref.data(), s_ref.data());
        neon::fused_ffn_gu_swiglu_quantize_k128(aq.data(), as.data(), W, M, H, q_fused.data(), s_fused.data(), &pool);

        int bad = 0;
        for (size_t i = 0; i < q_ref.size(); ++i) {
            if (std::abs(int(q_ref[i]) - int(q_fused[i])) > 1) ++bad;
        }
        if (bad > 0) {
            std::fprintf(stderr, "FAIL fused_ffn_gu_swiglu_quantize_k128 bad=%d\n", bad);
            return 1;
        }
        std::printf("PASS fused_ffn_gu_swiglu_quantize_k128\n");
    }

    // Fused conv_pw1 + GLU correctness check
    {
        std::mt19937 rng(888);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        int M = 37, K = 768, D = 768;
        std::vector<float> a_f32(static_cast<size_t>(M) * K);
        std::vector<float> w_f32(static_cast<size_t>(2 * D) * K);
        std::vector<float> bias(2 * D);
        for (auto &v : a_f32) v = dist(rng);
        for (auto &v : w_f32) v = dist(rng);
        for (auto &v : bias) v = dist(rng);

        std::vector<int8_t> aq(a_f32.size());
        std::vector<float> as(M * (K / 128));
        neon::quantize_k128(a_f32.data(), M, K, aq.data(), as.data());

        std::vector<int8_t> wq;
        std::vector<float> ws;
        make_packed_weight(w_f32, 2 * D, K, wq, ws);
        WeightQ8 W{wq.data(), ws.data(), bias.data(), 2 * D, K};

        std::vector<float> pw1(static_cast<size_t>(M) * 2 * D);
        neon::gemm_q8_8x4(aq.data(), as.data(), W, pw1.data(), M, 2 * D, false, &pool);
        std::vector<float> out_ref(static_cast<size_t>(M) * D), out_fused(static_cast<size_t>(M) * D);
        neon::glu_f32(pw1.data(), out_ref.data(), M, D);
        neon::fused_conv_pw1_glu(aq.data(), as.data(), W, M, D, out_fused.data(), &pool);

        float max_err = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(out_ref[i] - out_fused[i]));
        }
        if (max_err > 1e-4f) {
            std::fprintf(stderr, "FAIL fused_conv_pw1_glu max_err=%g\n", max_err);
            return 1;
        }
        std::printf("PASS fused_conv_pw1_glu max_err=%.2e\n", max_err);
    }

    // Per-row pure-INT32 8x8 SDOT GEMM correctness check (all M%8 tails + accumulate + non-mult-8 N)
    for (auto [M, N, K, acc] : std::vector<std::tuple<int,int,int,bool>>{
             {11, 2304, 768, false}, {13, 768, 256, true}, {32, 4608, 768, false},
             {39, 768, 768, true}, {17, 14965, 768, false}}) {
        std::mt19937 rng(314 + M + N + K);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> a_f32(static_cast<size_t>(M) * K), w_f32(static_cast<size_t>(N) * K), bias(N);
        for (auto &v : a_f32) v = dist(rng);
        for (auto &v : w_f32) v = dist(rng);
        for (auto &v : bias) v = dist(rng);
        std::vector<int8_t> aq(a_f32.size());
        std::vector<float> as_row(M);
        neon::quantize_row(a_f32.data(), M, K, aq.data(), as_row.data());
        // Broadcast as_row to K/128 groups so ref::gemm_q8_8x4 computes the exact reference!
        int ng = K / 128;
        std::vector<float> as_k128(static_cast<size_t>(M) * ng);
        for (int m = 0; m < M; ++m)
            for (int g = 0; g < ng; ++g) as_k128[m * ng + g] = as_row[m];
        std::vector<int8_t> wq;
        std::vector<float> ws;
        make_packed_weight(w_f32, N, K, wq, ws);
        WeightQ8 W{wq.data(), ws.data(), bias.data(), N, K};
        std::vector<float> c_ref(static_cast<size_t>(M) * N, 0.5f);
        std::vector<float> c_row(static_cast<size_t>(M) * N, 0.5f);
        ref::gemm_q8_8x4(aq.data(), as_k128.data(), W, c_ref.data(), M, N, acc);
        neon::gemm_q8_row(aq.data(), as_row.data(), W, c_row.data(), M, N, acc, &pool);
        float max_err = 0.0f;
        for (size_t i = 0; i < c_ref.size(); ++i) max_err = std::max(max_err, std::fabs(c_ref[i] - c_row[i]));
        if (max_err > 1e-4f) {
            std::fprintf(stderr, "FAIL gemm_row M=%d N=%d K=%d acc=%d max_err=%g\n", M, N, K, acc, max_err);
            return 1;
        }
        std::printf("PASS gemm_row M=%3d N=%5d K=%4d acc=%d max_err=%.2e\n", M, N, K, acc, max_err);
    }

    // Explicit 1x8 vs 1x16 GEMV correctness check
    {
        std::mt19937 rng(999);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        int N = 6144, K = 1024;
        std::vector<float> a_f32(K), w_f32(static_cast<size_t>(N) * K), bias(N);
        for (auto &v : a_f32) v = dist(rng);
        for (auto &v : w_f32) v = dist(rng);
        for (auto &v : bias) v = dist(rng);
        std::vector<int8_t> aq(K);
        std::vector<float> as(K / 128);
        neon::quantize_k128(a_f32.data(), 1, K, aq.data(), as.data());
        std::vector<int8_t> wq;
        std::vector<float> ws;
        make_packed_weight(w_f32, N, K, wq, ws);
        WeightQ8 W{wq.data(), ws.data(), bias.data(), N, K};
        std::vector<float> c_ref(N, 0.0f), c_1x8(N, 0.0f), c_1x16(N, 0.0f);
        ref::gemm_q8_8x4(aq.data(), as.data(), W, c_ref.data(), 1, N, false);
        neon::gemv_q8_8x4_1x8(aq.data(), as.data(), W, c_1x8.data(), false, &pool, 2);
        neon::gemv_q8_8x4_1x16(aq.data(), as.data(), W, c_1x16.data(), false, &pool, 2);
        float e8 = 0.0f, e16 = 0.0f;
        for (int i = 0; i < N; ++i) {
            e8 = std::max(e8, std::fabs(c_ref[i] - c_1x8[i]));
            e16 = std::max(e16, std::fabs(c_ref[i] - c_1x16[i]));
        }
        if (e8 > 1e-4f || e16 > 1e-4f) {
            std::fprintf(stderr, "FAIL gemv_1x8/1x16 e8=%g e16=%g\n", e8, e16);
            return 1;
        }
        std::printf("PASS gemv_1x8/1x16 max_err=%.2e/%.2e\n", e8, e16);
    }

    // Symmetric 6-bit (Q6_sym_G128, 6.125 bpw) GEMM/GEMV + fused SwiGLU + argmax + dequant check + bench
    auto make_packed_q6 = [](const std::vector<float> &w_f32, int N, int K,
                             std::vector<uint8_t> &blocks, std::vector<float> &w_deq) {
        int N_pad = (N + 7) & ~7;
        int n_panels = N_pad / 8;
        int n_g128 = K / 128;
        blocks.assign(static_cast<size_t>(n_panels) * n_g128 * 784, 0);
        w_deq.assign(static_cast<size_t>(N) * K, 0.0f);
        for (int p = 0; p < n_panels; ++p) {
            for (int g = 0; g < n_g128; ++g) {
                uint8_t *blk = blocks.data() + (static_cast<size_t>(p) * n_g128 + g) * 784;
                uint8_t u8r[8][128];
                uint16_t sc16[8];
                for (int r = 0; r < 8; ++r) {
                    int n = p * 8 + r;
                    if (n >= N) { std::memset(u8r[r], 32, 128); sc16[r] = 0; continue; }
                    const float *row = w_f32.data() + static_cast<size_t>(n) * K + g * 128;
                    float amax = 0.0f;
                    for (int k = 0; k < 128; ++k) amax = std::max(amax, std::fabs(row[k]));
                    __fp16 hs = static_cast<__fp16>((amax > 1e-12f) ? (amax / 31.0f) : 0.0f);
                    std::memcpy(&sc16[r], &hs, 2);
                    float sf = static_cast<float>(hs);
                    float inv = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;
                    for (int k = 0; k < 128; ++k) {
                        int v = std::max(-31, std::min(31, static_cast<int>(std::nearbyintf(row[k] * inv))));
                        u8r[r][k] = static_cast<uint8_t>(v + 32);
                        w_deq[static_cast<size_t>(n) * K + g * 128 + k] = static_cast<float>(v) * sf;
                    }
                }
                for (int pr = 0; pr < 16; ++pr) {
                    uint8_t *dst = blk + pr * 48;
                    int ka = pr * 8, kb = ka + 4;
                    for (int r = 0; r < 4; ++r) {
                        for (int j = 0; j < 4; ++j) {
                            uint8_t ua_lo = u8r[r][ka + j], ua_hi = u8r[r + 4][ka + j];
                            uint8_t ub_lo = u8r[r][kb + j], ub_hi = u8r[r + 4][kb + j];
                            dst[ 0 + r * 4 + j] = static_cast<uint8_t>((ua_lo & 0x0F) | ((ua_hi & 0x0F) << 4));
                            dst[16 + r * 4 + j] = static_cast<uint8_t>((ub_lo & 0x0F) | ((ub_hi & 0x0F) << 4));
                            dst[32 + r * 4 + j] = static_cast<uint8_t>(
                                (((ua_hi >> 4) & 3) << 6) | (((ua_lo >> 4) & 3) << 4) |
                                (((ub_lo >> 4) & 3) << 2) | ((ub_hi >> 4) & 3)
                            );
                        }
                    }
                }
                std::memcpy(blk + 768, sc16, 16);
            }
        }
    };

    for (auto [M, N, K, acc] : std::vector<std::tuple<int,int,int,bool>>{
             {1, 6144, 1024, false}, {1, 1024, 3072, true}, {6, 1024, 3072, false}, {1, 16384, 1024, false}}) {
        std::mt19937 rng(777 + M + N + K);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> a_f32(static_cast<size_t>(M) * K), w_f32(static_cast<size_t>(N) * K), bias(N);
        for (auto &v : a_f32) v = dist(rng);
        for (auto &v : w_f32) v = dist(rng);
        for (auto &v : bias) v = dist(rng);
        std::vector<int8_t> aq(a_f32.size());
        std::vector<float> as(static_cast<size_t>(M) * (K / 128));
        neon::quantize_k128(a_f32.data(), M, K, aq.data(), as.data());
        std::vector<uint8_t> q6_blocks;
        std::vector<float> w_deq;
        make_packed_q6(w_f32, N, K, q6_blocks, w_deq);
        WeightQ6 W{q6_blocks.data(), bias.data(), N, K};
        std::vector<float> c_ref(static_cast<size_t>(M) * N, 0.25f);
        std::vector<float> c_q6(static_cast<size_t>(M) * N, 0.25f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc_v = 0.0;
                for (int k = 0; k < K; ++k) {
                    float a_deq = static_cast<float>(aq[static_cast<size_t>(m) * K + k]) * as[m * (K / 128) + k / 128];
                    acc_v += static_cast<double>(a_deq) * static_cast<double>(w_deq[static_cast<size_t>(n) * K + k]);
                }
                float res = static_cast<float>(acc_v) + bias[n];
                if (acc) c_ref[static_cast<size_t>(m) * N + n] += res;
                else c_ref[static_cast<size_t>(m) * N + n] = res;
            }
        }
        neon::gemm_q6_8x128(aq.data(), as.data(), W, c_q6.data(), M, N, acc, &pool, 2);
        float max_err = 0.0f;
        for (size_t i = 0; i < c_ref.size(); ++i) max_err = std::max(max_err, std::fabs(c_ref[i] - c_q6[i]));
        if (max_err > 1e-4f) {
            std::fprintf(stderr, "FAIL gemm_q6 M=%d N=%d K=%d acc=%d max_err=%g\n", M, N, K, acc, max_err);
            return 1;
        }
        if (M == 1 && !acc && N == 16384) {
            int32_t ref_arg = static_cast<int32_t>(std::max_element(c_ref.begin(), c_ref.end()) - c_ref.begin());
            int32_t q6_arg = neon::gemv_argmax_q6_8x128(aq.data(), as.data(), W, &pool, 2);
            if (ref_arg != q6_arg) {
                std::fprintf(stderr, "FAIL gemv_argmax_q6 ref=%d got=%d\n", ref_arg, q6_arg);
                return 1;
            }
            // Verify dequant_row_q6_8x128 on both lo (r<4) and hi (r>=4) rows!
            std::vector<float> row_out(K);
            for (int r : {0, 3, 4, 7, 13764}) {
                neon::dequant_row_q6_8x128(W, r, row_out.data());
                float de = 0.0f;
                for (int k = 0; k < K; ++k) de = std::max(de, std::fabs(row_out[k] - w_deq[static_cast<size_t>(r) * K + k]));
                if (de > 1e-6f) {
                    std::fprintf(stderr, "FAIL dequant_row_q6 row=%d err=%g\n", r, de);
                    return 1;
                }
            }
            std::printf("PASS gemv_argmax_q6 + dequant_row_q6\n");
        }
        std::printf("PASS gemm_q6 M=%d N=%5d K=%4d acc=%d max_err=%.2e\n", M, N, K, acc, max_err);
    }

    // Fused decoder Q6 gate+up+SwiGLU+quantize correctness check
    {
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        int K = 1024, H = 3072;
        std::vector<float> a_f32(K), w_f32(static_cast<size_t>(2 * H) * K), bias(2 * H);
        for (auto &v : a_f32) v = dist(rng);
        for (auto &v : w_f32) v = dist(rng);
        for (auto &v : bias) v = dist(rng);
        std::vector<int8_t> aq(K);
        std::vector<float> as(K / 128);
        neon::quantize_k128(a_f32.data(), 1, K, aq.data(), as.data());
        std::vector<uint8_t> q6_blocks;
        std::vector<float> w_deq;
        make_packed_q6(w_f32, 2 * H, K, q6_blocks, w_deq);
        WeightQ6 W{q6_blocks.data(), bias.data(), 2 * H, K};

        std::vector<float> gu(2 * H);
        neon::gemm_q6_8x128(aq.data(), as.data(), W, gu.data(), 1, 2 * H, false, &pool, 2);
        std::vector<float> act_ref(H);
        for (int i = 0; i < H; ++i) {
            float g = gu[i];
            act_ref[i] = (g / (1.0f + std::exp(-g))) * gu[H + i];
        }
        std::vector<int8_t> oq_ref(H), oq_fused(H);
        std::vector<float> os_ref(H / 128), os_fused(H / 128);
        neon::quantize_k128(act_ref.data(), 1, H, oq_ref.data(), os_ref.data());
        neon::fused_dec_ffn_gu_swiglu_q6(aq.data(), as.data(), W, H, oq_fused.data(), os_fused.data(), &pool, 2);
        float max_err = 0.0f;
        for (int i = 0; i < H; ++i) {
            float r = oq_ref[i] * os_ref[i / 128];
            float f = oq_fused[i] * os_fused[i / 128];
            max_err = std::max(max_err, std::fabs(r - f));
        }
        if (max_err > 1e-3f) {
            std::fprintf(stderr, "FAIL fused_dec_ffn_gu_swiglu_q6 max_err=%g\n", max_err);
            return 1;
        }
        std::printf("PASS fused_dec_ffn_gu_swiglu_q6 max_err=%.2e\n", max_err);
    }

    auto bench_q6_gemv = [&](const char *label, int N, int K, int iters, int mt) {
        std::vector<float> w_f32(static_cast<size_t>(N) * K, 0.05f);
        std::vector<uint8_t> q6_blocks;
        std::vector<float> w_deq;
        make_packed_q6(w_f32, N, K, q6_blocks, w_deq);
        std::vector<int8_t> aq(K, 3);
        std::vector<float> as(K / 128, 0.01f);
        std::vector<float> c(N, 0.0f);
        WeightQ6 W{q6_blocks.data(), nullptr, N, K};
        for (int i = 0; i < 5; ++i) neon::gemm_q6_8x128(aq.data(), as.data(), W, c.data(), 1, N, false, &pool, mt);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) neon::gemm_q6_8x128(aq.data(), as.data(), W, c.data(), 1, N, false, &pool, mt);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        double raw_bytes = static_cast<double>(q6_blocks.size());
        double w8_eq_bytes = static_cast<double>(N) * K;
        std::printf("  %-22s  N=%5d K=%4d  %6.3f ms  %5.2f GB/s (raw)  %5.2f GB/s (W8-eq)\n",
                    label, N, K, ms, (raw_bytes / 1e9) / (ms / 1e3), (w8_eq_bytes / 1e9) / (ms / 1e3));
    };

    // Microbenchmarks on actual Cohere Transcribe 2 Nano shapes (short + long + GEMV sweep)
    std::printf("\n--- Microbenchmarks (ARMv8.2-A NEON SDOT) ---\n");
    bench_fused_ffn(pool, "enc_ffn_fused_0.85s", 11, 2304, 768, 200);
    bench_fused_ffn(pool, "enc_ffn_fused_2.5s",  31, 2304, 768, 100);
    bench_gemm(pool, "enc_ffn_gu_11s",      138, 4608,  768, 50);
    bench_fused_ffn(pool, "enc_ffn_fused_11s", 138, 2304, 768, 50);
    bench_gemm(pool, "enc_ffn_down_11s",    138,  768, 2304, 50);
    bench_gemm(pool, "enc_qkv_25s",         320, 2304,  768, 30);
    bench_gemm(pool, "enc_ffn_gu_25s",      320, 4608,  768, 30);
    bench_fused_ffn(pool, "enc_ffn_fused_25s", 320, 2304, 768, 30);
    bench_gemm(pool, "dec_prefill_gu",        6, 6144, 1024, 100);
    bench_gemv_variant(pool, "dec_gu_1x8_2T",     6144, 1024, 200, 2, true);
    bench_q6_gemv("dec_gu_q6_1T",     6144, 1024, 200, 1);
    bench_q6_gemv("dec_gu_q6_2T",     6144, 1024, 200, 2);
    bench_q6_gemv("dec_gu_q6_4T",     6144, 1024, 200, 4);
    bench_q6_gemv("dec_dn_q6_1T",     1024, 3072, 200, 1);
    bench_q6_gemv("dec_dn_q6_2T",     1024, 3072, 200, 2);
    bench_q6_gemv("dec_dn_q6_4T",     1024, 3072, 200, 4);
    bench_q6_gemv("dec_lmh_q6_1T",   16384, 1024, 100, 1);
    bench_q6_gemv("dec_lmh_q6_2T",   16384, 1024, 100, 2);
    bench_q6_gemv("dec_lmh_q6_4T",   16384, 1024, 100, 4);
    bench_gemv_variant(pool, "dec_lmh_1x8_2T",   16384, 1024, 100, 2, true);
    return 0;
}
