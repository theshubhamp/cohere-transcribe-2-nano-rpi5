# Benchmarks & Parity Report

All benchmarks compare end-to-end CPU inference on identical audio clips, verified against the official Hugging Face PyTorch FP32 reference (`CohereLabs/cohere-transcribe-2.0-nano`).

---

## 1. Raspberry Pi 5 (4x Arm Cortex-A76 @ 2.4 GHz, Linux 6.12.116-v8-16k)

Measured on-device (`TARGET=rpi5`, GCC 13.3, `governor=ondemand`, 50–70 °C) loading the standard Hugging Face `safetensors` checkpoint directly into a `436.8 MiB` anonymous `mmap` RAM arena (`MADV_HUGEPAGE`, zero disk cache files written; Clang 18.1 within ~1% of GCC 13.3 across every clip).

### 4 Threads (median of 5 warm runs)

| Clip | Audio | Timestamps | `v3` | `v5` | `v6` | **Current (`v7`)** | **RTFx** | vs `v5` | vs `v3` |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `short_0p85s` | 0.85 s | off | — | — | 80.7 ms | **74.6 ms** | **11.39x** | — | — |
| `short_2p50s` | 2.50 s | off | — | — | 144.0 ms | **128.5 ms** | **19.45x** | — | — |
| `ko_3p25s` | 3.25 s | off | — | — | 226.1 ms | **197.0 ms** | **16.52x** | — | — |
| `jfk_en_11s` | 11.00 s | off | 734.0 ms | 602.7 ms | 539.4 ms | **461.8 ms** | **23.82x** | **+30.5%** | **+58.9%** |
| `jfk_en_11s` | 11.00 s | **on** | 780.9 ms | 653.9 ms | 565.5 ms | **480.7 ms** | **22.88x** | **+36.0%** | **+62.5%** |
| `fleurs_en_25s` | 25.68 s | off | 1,792.7 ms | 1,491.0 ms | 1,336.9 ms | **1,131.5 ms** | **22.70x** | **+31.8%** | **+58.4%** |
| `fleurs_en_25s` | 25.68 s | **on** | 1,917.1 ms | 1,585.4 ms | 1,397.5 ms | **1,178.7 ms** | **21.79x** | **+34.5%** | **+62.6%** |
| `fleurs_zh_25s` | 25.02 s | off | 2,209.1 ms | 1,763.9 ms | 1,607.4 ms | **1,338.6 ms** | **18.69x** | **+31.8%** | **+65.0%** |
| `fleurs_zh_25s` | 25.02 s | **on** | 2,304.7 ms | 1,869.3 ms | 1,670.8 ms | **1,394.3 ms** | **17.94x** | **+34.1%** | **+65.3%** |
| `multispeaker_en_31s` | 31.50 s | off | 2,398.1 ms | 1,948.6 ms | 1,742.8 ms | **1,467.6 ms** | **21.46x** | **+32.8%** | **+63.4%** |
| `multispeaker_en_31s` | 31.50 s | **on** | 2,591.9 ms | 2,070.7 ms | 1,813.5 ms | **1,536.1 ms** | **20.51x** | **+34.8%** | **+68.7%** |

### 2 Threads (`--no-timestamps`, median of 3 warm runs)

| Clip | Audio | `v5` (2T) | **Current (2T)** | **RTFx** | vs `v5` |
|---|---:|---:|---:|---:|---:|
| `short_0p85s` | 0.85 s | — | **74.9 ms** | **11.35x** | — |
| `short_2p50s` | 2.50 s | — | **175.9 ms** | **14.21x** | — |
| `jfk_en_11s` | 11.00 s | 830 ms | **692.3 ms** | **15.89x** | **+19.9%** |
| `fleurs_en_25s` | 25.68 s | 1,979 ms | **1,696.2 ms** | **15.14x** | **+16.7%** |
| `fleurs_zh_25s` | 25.02 s | 2,290 ms | **1,900.6 ms** | **13.16x** | **+20.5%** |
| `multispeaker_en_31s` | 31.50 s | 2,598 ms | **2,189.9 ms** | **14.38x** | **+18.6%** |

### Stage Breakdown on Raspberry Pi 5 (`multispeaker_en_31s`, 4T, with timestamps)

| Stage | Latency | Share | Key Hardware Limit / Optimization |
|---|---:|---:|---|
| Mel frontend | 12.2 ms | 0.8% | 256-pt real FFT + sparse Slaney spans + fast Box-Muller dither |
| Encoder subsampler | 52.6 ms | 3.4% | Per-thread L2-resident 3-row ring buffers (zero 129 MB scratch) |
| Encoder 24 Conformer blocks | 828.2 ms | 53.9% | Zero-stack `5x8` `SDOT` asm (**416–482 GOPS**) + fused per-head QKV/SDPA + fused FFN/conv |
| Decoder prefill (`M=6`) | 9.5 ms | 0.6% | Batched 6-token prompt GEMM |
| Decoder decode (`M=1`, 90 tok) | 571.8 ms | 37.2% | `1T` `1x8` `LDNP+pf256` (**13.43 GB/s** on real 64 MiB `mmap`), fused LM-head/argmax & FFN, sparse-V cross-attn (`6.35 ms/tok`) |
| Alignment CTC + 10 ms boundary | 23.4 + 37.4 ms | 4.0% | Fused CTC + online `logsumexp` (no 24 MB logits buffer) + L1D-tiled 5-tap dilated conv |
| **Total** | **1,536.1 ms** | **100%** | **20.51x realtime** |

---

## 2. ARM64 Host Comparison vs CrispASR & Sherpa-ONNX (Apple M4 Max, CPU-Only, 4 Threads)

> **ISA constraint**: `ct2n` compiles strictly with `-march=armv8.2-a+dotprod+fp16` (exact Cortex-A76 instruction set — zero Apple AMX / Accelerate BLAS / GPU). CrispASR's macOS CPU build links Apple Accelerate BLAS (`cpu_blas=1`), giving CrispASR an extra macOS-only advantage not present on Raspberry Pi 5.

### Text-Only (`--no-timestamps`, median of 5 warm runs)

| Clip | Audio | HF PyTorch FP32 | Sherpa-ONNX INT8 | CrispASR Q8_0 CPU | **ct2n W8A8_K128** | Speedup vs CrispASR / Sherpa |
|---|---:|---:|---:|---:|---:|---:|
| `jfk_en_11s` | 11.00 s | 524.0 ms (21.0x) | 181.4 ms (60.7x) | 170.0 ms (64.7x) | **77.4 ms (142.2x)** | **2.20x / 2.34x** |
| `fleurs_en_25s` | 25.68 s | — | 424.5 ms (60.5x) | 410.0 ms (62.6x) | **190.0 ms (135.2x)** | **2.16x / 2.23x** |
| `fleurs_zh_25s` | 25.02 s | — | 549.8 ms (45.5x) | 440.0 ms (56.9x) | **201.5 ms (124.2x)** | **2.18x / 2.73x** |
| `multispeaker_en_31s` | 31.50 s | — | 558.3 ms (56.4x) | 510.0 ms (61.8x) | **247.2 ms (127.4x)** | **2.06x / 2.26x** |

### Full Parity With Word-Level Timestamps (CTC + 10 ms Boundary Head, median of 5 warm runs)

| Clip | Audio | HF PyTorch FP32 | CrispASR Q8_0 CPU | **ct2n W8A8_K128** | Speedup vs CrispASR |
|---|---:|---:|---:|---:|---:|
| `jfk_en_11s` | 11.00 s | 528.4 ms (20.8x) | 190.0 ms (57.9x) | **83.3 ms (132.1x)** | **2.28x** |
| `fleurs_en_25s` | 25.68 s | — | 460.0 ms (55.8x) | **203.4 ms (126.3x)** | **2.26x** |
| `fleurs_zh_25s` | 25.02 s | — | 480.0 ms (52.1x) | **215.6 ms (116.0x)** | **2.23x** |
| `multispeaker_en_31s` | 31.50 s | — | 570.0 ms (55.3x) | **261.8 ms (120.3x)** | **2.18x** |

### Model Format & Runtime Footprint

| Metric | Sherpa-ONNX INT8 | CrispASR Q8_0 | **ct2n (Direct HF `safetensors`)** |
|---|---:|---:|---:|
| Source format | Custom ONNX (594 MiB) | GGUF Q8_0 (481 MiB) | **Standard HF `safetensors` (870 MiB, zero conversion/cache)** |
| Packed RAM footprint | ~600 MiB | ~481 MiB | **436.8 MiB** (page-aligned anonymous `mmap` + `MADV_HUGEPAGE`) |
| Alignment heads included | No | Yes | **Yes (CTC + 10 ms boundary)** |

---

## 3. Optimization Progression (4 Threads, With Timestamps)

| Iteration | Key Engine Changes | M4 Max `jfk_en_11s` | M4 Max `multispeaker_31s` | Pi 5 `jfk_en_11s` | Pi 5 `multispeaker_31s` |
|---|---|---:|---:|---:|---:|
| **v1** | `4x8` SDOT GEMM, `1x16` GEMV, BN folding, `encoder_bridge` fusion, fused QKV & Gate+Up, FP32 SDPA | 107.9 ms | 383.6 ms | — | — |
| **v2** | `8x8` SDOT GEMM, `4x4` FP16 tiled encoder SDPA (`vfmaq_f16`), parallel subsampler | 106.9 ms | 326.6 ms | — | — |
| **v3** | B-panel-outer L1D cache blocking, register-resident FP16 decoder attn, NEON `argmax`/`logsumexp`, parallel boundary head | 97.7 ms | 294.4 ms | 780.9 ms | 2,591.9 ms |
| **v4** | L1D-fused `ffn_gu + SwiGLU + quantize_k128`, 2-level `NC=16 × MC=64` blocking, `--decode-threads` (2T RPi5), parallel `GroupNorm` | 97.5 ms | 293.0 ms | 642.2 ms | 2,119.2 ms |
| **v5** | Inline `asm` `6x8` `SDOT`, L1D-fused `conv_pw1 + GLU`, 2-pass `vfmaq_lane_f16` encoder SDPA | 94.9 ms | 291.1 ms | 653.9 ms | 2,070.7 ms |
| **v6** | Zero-spill full-`K` inline `asm` `8x8` `SDOT` + `3x8`/`1x8` L1D tails, `MC_MAX=40` single-pass short-clip tiles, `T>=24` threshold | 96.1 ms | 291.7 ms | 565.5 ms | 1,813.5 ms |
| **v7** | Zero-stack `5x8` `SDOT` asm, `1T` `1x8` `LDNP+pf256` decode + fused LM-head/FFN + sparse-V cross-attn, L2 streaming subsampler, fused per-head QKV+SDPA, fused CTC/boundary, fast mel & per-worker `ThreadPool` | **83.3 ms (132.1x)** | **261.8 ms (120.3x)** | **480.7 ms (22.9x)** | **1,536.1 ms (20.5x)** |

---

## 4. Full 14-Language Golden Parity (`tests/test_parity.py`)

Evaluated against Cohere's official 56-case golden test suite (`tests/samples.json`: 14 languages × 2 clips × `verbatim`/`clean` modes):

- **Aggregate CER**: **0.0785%** (8 characters differing out of 10,194 total characters across 14 languages)
- **Word timestamps**: **1,536 matched words** across all 12 spaced languages with **2.00 ms MAE** (0.20 spectrogram frames) + clean UTF-8 byte-fallback character alignment for Chinese & Japanese
- **Kernel unit tests (`./build/test_kernels`)**: **12 / 12 PASS**, `max_err = 0.00e+00` on both Raspberry Pi 5 (GCC 13 & Clang 18) and Apple Silicon
