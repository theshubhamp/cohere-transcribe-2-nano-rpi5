#include "kernels.h"
#include "thread_pool.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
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
    bench_gemv_variant(pool, "dec_gu_1x16_4T",    6144, 1024, 200, 4, false);
    bench_gemv_variant(pool, "dec_gu_1x16_3T",    6144, 1024, 200, 3, false);
    bench_gemv_variant(pool, "dec_gu_1x16_2T",    6144, 1024, 200, 2, false);
    bench_gemv_variant(pool, "dec_gu_1x8_4T",     6144, 1024, 200, 4, true);
    bench_gemv_variant(pool, "dec_gu_1x8_3T",     6144, 1024, 200, 3, true);
    bench_gemv_variant(pool, "dec_gu_1x8_2T",     6144, 1024, 200, 2, true);
    bench_gemv_variant(pool, "dec_lmh_1x16_4T",  16384, 1024, 100, 4, false);
    bench_gemv_variant(pool, "dec_lmh_1x16_3T",  16384, 1024, 100, 3, false);
    bench_gemv_variant(pool, "dec_lmh_1x16_2T",  16384, 1024, 100, 2, false);
    bench_gemv_variant(pool, "dec_lmh_1x8_4T",   16384, 1024, 100, 4, true);
    bench_gemv_variant(pool, "dec_lmh_1x8_3T",   16384, 1024, 100, 3, true);
    bench_gemv_variant(pool, "dec_lmh_1x8_2T",   16384, 1024, 100, 2, true);
    return 0;
}
