# Benchmarks & Parity Report

All benchmarks compare end-to-end CPU inference on identical audio clips, verified against the official Hugging Face PyTorch FP32 reference (`CohereLabs/cohere-transcribe-2.0-nano`).

---

## 1. Raspberry Pi 5 (4x Arm Cortex-A76 @ 2.4 GHz, Linux 6.12.116-v8-16k)

Measured on-device (`TARGET=rpi5`, GCC 13.3, `governor=ondemand`, matched 63–69 °C) loading the standard Hugging Face `safetensors` checkpoint directly into a `419.6 MiB` anonymous `mmap` RAM arena (`MADV_HUGEPAGE`, zero disk cache files written; Clang 18.1 within ~1% of GCC 13.3 across every clip).

### 4 Threads (warm `min` latency, matched temperature)

| Clip | Audio | Timestamps | `v3` | `v5` | `v7` (W8) | **Current (`v8`)** | **RTFx** | vs `v7` | vs `v3` |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `short_0p85s` | 0.85 s | off | — | — | 76.5 ms | **70.9 ms** | **11.94x** | **−7.3%** | — |
| `short_2p50s` | 2.50 s | off | — | — | 130.3 ms | **116.4 ms** | **21.36x** | **−10.7%** | — |
| `ko_3p25s` | 3.25 s | off | — | — | 198.5 ms | **175.3 ms** | **18.54x** | **−11.7%** | — |
| `jfk_en_11s` | 11.00 s | off | 734.0 ms | 602.7 ms | 470.2 ms | **416.1 ms** | **26.44x** | **−11.5%** | **+76.4%** |
| `jfk_en_11s` | 11.00 s | **on** | 780.9 ms | 653.9 ms | 527.2 ms | **476.0 ms** | **23.11x** | **−9.7%** | **+64.1%** |
| `fleurs_en_25s` | 25.68 s | off | 1,792.7 ms | 1,491.0 ms | 1,337.5 ms | **1,192.9 ms** | **21.53x** | **−10.8%** | **+50.3%** |
| `fleurs_en_25s` | 25.68 s | **on** | 1,917.1 ms | 1,585.4 ms | 1,426.5 ms | **1,237.6 ms** | **20.75x** | **−13.2%** | **+54.9%** |
| `fleurs_zh_25s` | 25.02 s | off | 2,209.1 ms | 1,763.9 ms | 1,560.0 ms | **1,443.9 ms** | **17.33x** | **−7.4%** | **+53.0%** |
| `fleurs_zh_25s` | 25.02 s | **on** | 2,304.7 ms | 1,869.3 ms | 1,712.5 ms | **1,411.0 ms** | **17.73x** | **−17.6%** | **+63.3%** |
| `multispeaker_en_31s` | 31.50 s | off | 2,398.1 ms | 1,948.6 ms | 1,743.6 ms | **1,446.7 ms** | **21.77x** | **−17.0%** | **+65.8%** |
| `multispeaker_en_31s` | 31.50 s | **on** *(cool 2.4 GHz)* | 2,591.9 ms | 2,070.7 ms | 1,536.6 ms | **1,319.0 ms** | **23.88x** | **−14.2%** | **+96.5%** |

### 2 Threads (`--no-timestamps`, warm `min` latency)

| Clip | Audio | `v5` (2T) | `v7` (2T) | **Current (`v8`, 2T)** | **RTFx** | vs `v7` |
|---|---:|---:|---:|---:|---:|---:|
| `short_0p85s` | 0.85 s | — | 76.4 ms | **70.1 ms** | **12.10x** | **−8.2%** |
| `short_2p50s` | 2.50 s | — | 178.8 ms | **158.8 ms** | **15.73x** | **−11.2%** |
| `jfk_en_11s` | 11.00 s | 830 ms | 701.2 ms | **628.0 ms** | **17.51x** | **−10.4%** |

### Stage Breakdown on Raspberry Pi 5 (`multispeaker_en_31s`, 4T, with timestamps, cool 2.4 GHz)

| Stage | `v7` | **Current (`v8`)** | Share | Key Hardware Limit / Optimization |
|---|---:|---:|---:|---|
| Mel frontend | 12.2 ms | **12.2 ms** | 0.9% | 256-pt real FFT + sparse Slaney spans + fast Box-Muller dither |
| Encoder subsampler | 53.7 ms | **45.7 ms** | 3.5% | FP16 L2-resident 3-row ring buffers (`144 KB`) + NEON 4×4 transpose + pure-INT32 `conv3/6` |
| Encoder 24 Conformer blocks | 808.2 ms | **728.7 ms** | 55.2% | Pure-INT32 `8x8` `SDOT` (72–77% of 614.4 GOPS), 4×4 INT8 `SDOT` `Q@K^T` (`15.3 ms`, `2.57x` faster), FP16 `P@V` (`85%` peak) |
| Decoder prefill (`M=6`) | 10.6 ms | **8.0 ms** | 0.6% | Batched `gemm_mrx8_q6_panel_neon<6>` (unpacks each Q6 block once across 6 tokens) |
| Decoder decode (`M=1`, 90 tok) | 574.7 ms | **474.0 ms** | 35.9% | `1T` `Q6_sym_G128` `LDNP` (**16.1–20.8 GB/s W8-eq**, `5.27 ms/tok`), L3-resident INT8 `cross_k8` (`34.1 ms`, −28.8%), fused LM-head/FFN |
| Alignment CTC + 10 ms boundary | 23.2 + 37.5 ms | **0.9 + 34.6 ms** | 2.7% | Active-only CTC Viterbi panels (**25.8x faster**) + pure-INT32 `8x8` boundary head |
| **Total** | **1,536.6 ms** | **1,319.0 ms** | **100%** | **23.88x realtime** |

---

## 2. ARM64 Host Comparison vs CrispASR & Sherpa-ONNX (Apple M4 Max, CPU-Only, 4 Threads)

> **ISA constraint**: `ct2n` compiles strictly with `-march=armv8.2-a+dotprod+fp16` (exact Cortex-A76 instruction set — zero Apple AMX / Accelerate BLAS / GPU). CrispASR's macOS CPU build links Apple Accelerate BLAS (`cpu_blas=1`), giving CrispASR an extra macOS-only advantage not present on Raspberry Pi 5.

### Text-Only (`--no-timestamps`, warm `min` of 3 runs)

| Clip | Audio | HF PyTorch FP32 | Sherpa-ONNX INT8 | CrispASR Q8_0 CPU | **ct2n (`v8`)** | Speedup vs CrispASR / Sherpa |
|---|---:|---:|---:|---:|---:|---:|
| `jfk_en_11s` | 11.00 s | 524.0 ms (21.0x) | 181.4 ms (60.7x) | 170.0 ms (64.7x) | **80.8 ms (136.1x)** | **2.10x / 2.25x** |
| `fleurs_en_25s` | 25.68 s | — | 424.5 ms (60.5x) | 410.0 ms (62.6x) | **191.2 ms (134.3x)** | **2.14x / 2.22x** |
| `fleurs_zh_25s` | 25.02 s | — | 549.8 ms (45.5x) | 440.0 ms (56.9x) | **200.4 ms (124.9x)** | **2.20x / 2.74x** |
| `multispeaker_en_31s` | 31.50 s | — | 558.3 ms (56.4x) | 510.0 ms (61.8x) | **239.5 ms (131.5x)** | **2.13x / 2.33x** |

### Full Parity With Word-Level Timestamps (CTC + 10 ms Boundary Head)

| Clip | Audio | HF PyTorch FP32 | CrispASR Q8_0 CPU | **ct2n (`v8`)** | Speedup vs CrispASR |
|---|---:|---:|---:|---:|---:|
| `jfk_en_11s` | 11.00 s | 528.4 ms (20.8x) | 190.0 ms (57.9x) | **83.7 ms (131.4x)** | **2.27x** |
| `fleurs_en_25s` | 25.68 s | — | 460.0 ms (55.8x) | **196.2 ms (130.9x)** | **2.34x** |
| `fleurs_zh_25s` | 25.02 s | — | 480.0 ms (52.1x) | **209.9 ms (119.2x)** | **2.29x** |
| `multispeaker_en_31s` | 31.50 s | — | 570.0 ms (55.3x) | **248.7 ms (126.7x)** | **2.29x** |

### Model Format & Runtime Footprint

| Metric | Sherpa-ONNX INT8 | CrispASR Q8_0 | **ct2n (Direct HF `safetensors`)** |
|---|---:|---:|---:|
| Source format | Custom ONNX (594 MiB) | GGUF Q8_0 (481 MiB) | **Standard HF `safetensors` (870 MiB, zero conversion/cache)** |
| Packed RAM footprint | ~600 MiB | ~481 MiB | **419.6 MiB** (page-aligned anonymous `mmap` + `MADV_HUGEPAGE`) |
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
| **v7** | Zero-stack `5x8` `SDOT` asm, `1T` `1x8` `LDNP+pf256` decode + fused LM-head/FFN + sparse-V cross-attn, L2 streaming subsampler, fused per-head QKV+SDPA, fused CTC/boundary, fast mel & per-worker `ThreadPool` | 83.3 ms (132.1x) | 261.8 ms (120.3x) | 480.7 ms (22.9x) | 1,536.1 ms (20.5x) |
| **v8** | `Q6_sym_G128` decoder (`BIT #0x30` + V0 `ADD` offload + batched `M=6` prefill), pure-INT32 `8x8` encoder/boundary `SDOT`, 4×4 INT8 `SDOT` encoder `Q@K^T` & L3-resident INT8 `cross_k8`, FP16 subsampler rings, active-only CTC | **83.7 ms (131.4x)** | **248.7 ms (126.7x)** | **476.0 ms (23.1x)** | **1,319.0 ms (23.9x)** |

---

## 4. Full 14-Language Golden Parity (`tests/test_parity.py`)

Evaluated against Cohere's official 56-case golden test suite (`tests/samples.json`: 14 languages × 2 clips × `verbatim`/`clean` modes):

- **Exact transcripts**: **51 / 56 (91.1%)**
- **Aggregate CER**: **0.0687%** (7 characters differing out of 10,194 total characters across 14 languages)
- **Word timestamps**: **1,536 matched words** across all 12 spaced languages with **1.82 ms MAE** (max 130 ms) + clean UTF-8 byte-fallback character alignment for Chinese & Japanese
- **Kernel unit tests (`./build/test_kernels`)**: **23 / 23 PASS** on both Raspberry Pi 5 (GCC 13 `-mcpu=cortex-a76`) and Apple Silicon with zero compiler warnings
