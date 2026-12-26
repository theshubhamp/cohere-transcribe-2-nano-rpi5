# Cohere Transcribe 2 Nano for Raspberry Pi 5

A zero-dependency C/C++20 ARM64 NEON (`SDOT` + `FP16`) inference runtime (`ct2n`) for [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M parameters), purpose-built for **Raspberry Pi 5** (quad-core Cortex-A76). It loads standard Hugging Face `safetensors` checkpoints directly into memory with no conversion step, no disk cache, and full 14-language + 10 ms word-timestamp parity (`0.0785%` CER, `2.00 ms` MAE).

Runs at **18–24x realtime on Raspberry Pi 5** (`20.5–22.9x` with 10 ms word timestamps) — **2.1–2.3x faster than CrispASR** and **2.2–2.7x faster than Sherpa-ONNX** on ARM64 CPU (`-march=armv8.2-a+dotprod+fp16`, no BLAS/AMX/GPU).

---

## Quick Start

### 1. Build

Requires a C++20 compiler (`g++` or `clang++`) on an AArch64 CPU with `dotprod` + `fp16` (`ARMv8.2-A`, e.g., Raspberry Pi 5 or Apple Silicon).

```bash
# On Raspberry Pi 5 (Cortex-A76 tuning + LPDDR4X single-core decode auto-cap)
make TARGET=rpi5 CXX=g++ -j4

# On macOS Apple Silicon or generic Linux AArch64
make -j4

# Run kernel correctness tests & SDOT microbenchmarks
make test
# (on Raspberry Pi 5: make TARGET=rpi5 CXX=g++ test)
```

### 2. Download the Model (Standard Hugging Face Checkpoint)

No conversion step is required — download [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) or point directly at your own `save_pretrained()` fine-tuned checkpoint:

```bash
# Option A: Hugging Face CLI
hf download CohereLabs/cohere-transcribe-2.0-nano \
    --local-dir models/cohere-transcribe-2.0-nano \
    --exclude "assets/*"

# Option B: git-lfs
git clone https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano models/cohere-transcribe-2.0-nano
```

`ct2n` reads the standard Hugging Face files directly (`model.safetensors`, `config.json`, `processor_config.json`, `tokenizer.json`, `alignment_tokenizer/tokenizer.json`), supporting both Hub and `save_pretrained()` tensor layouts across `BF16`, `F16`, and `F32` weights.

### 3. Run Transcription

Pass either the **HF model directory** or **`model.safetensors`** directly to `-m`:

```bash
# English verbatim with 10 ms word-level timestamps (4 threads)
./build/ct2n-cli -m models/cohere-transcribe-2.0-nano -l en --mode verbatim -t 4 audio.wav

# Or pass model.safetensors directly
./build/ct2n-cli -m models/cohere-transcribe-2.0-nano/model.safetensors -l en -t 4 audio.wav

# Auto language detection, clean mode, text-only (fastest)
./build/ct2n-cli -m models/cohere-transcribe-2.0-nano -l auto --mode clean --no-timestamps -t 4 audio.wav

# Structured JSON output with per-stage timings and word timestamps
./build/ct2n-cli -m models/cohere-transcribe-2.0-nano -l en -t 4 --json audio.wav

# Benchmark (1 warmup + 5 timed runs)
./build/ct2n-cli -m models/cohere-transcribe-2.0-nano -l en -t 4 --runs 5 audio.wav

# Optional: dump encoder & decoder sub-stage profiling to stderr
CT2N_PROFILE=1 ./build/ct2n-cli -m models/cohere-transcribe-2.0-nano -l en -t 4 audio.wav
```

#### CLI Options & Environment Variables

| Flag / Env | Description | Default |
|---|---|---|
| `-m, --model PATH` | Hugging Face model directory or `model.safetensors` path (required) | — |
| `-l, --lang CODE` | `ar,de,el,en,es,fr,it,ja,ko,nl,pl,pt,vi,zh,auto` | `en` |
| `--mode MODE` | `verbatim` or `clean` | `verbatim` |
| `-t, --threads N` | Worker threads for encoder, prefill, and alignment | `4` |
| `--decode-threads N` | Threads for `M=1` decode (`0` = auto: `1` on `TARGET=rpi5`, `N` otherwise) | `0` |
| `--no-timestamps` | Skip both alignment heads (text-only) | off |
| `--no-boundary` | Run CTC timestamps only (skip 10 ms boundary head) | off |
| `--no-dither` | Disable input dither | off |
| `--runs N` | Timed runs (adds 1 warmup run when `N > 1`) | `1` |
| `--json` | Emit structured JSON output with timing breakdown | off |
| `CT2N_PROFILE=1` | Print encoder & decoder sub-stage timing breakdown to stderr | off |

### 4. Embed via C API

Link against the objects in `src/` and include [include/ct2n.h](include/ct2n.h):

```c
#include "ct2n.h"

// Accepts a Hugging Face model directory or direct model.safetensors path
ct2n_model *model = ct2n_load_model("models/cohere-transcribe-2.0-nano");
ct2n_context *ctx = ct2n_create_context(model, 4);

ct2n_params params = ct2n_default_params();
params.language = "en";
params.n_threads = 4;

ct2n_result res = {0};
ct2n_transcribe_pcm(ctx, pcm_16khz_f32, n_samples, &params, &res);
printf("%s\n", res.text);

ct2n_free_result(&res);
ct2n_free_context(ctx);
ct2n_free_model(model);
```

---

## Benchmarks

See [docs/benchmarks.md](docs/benchmarks.md) for full tables, stage breakdowns, optimization progression, and 56-case multilingual parity results.

### Raspberry Pi 5 (4x Cortex-A76 @ 2.4 GHz, Linux 6.12, GCC 13, 4 Threads)

| Clip | Audio | Text-Only (`--no-timestamps`) | With 10 ms Word Timestamps |
|---|---:|---:|---:|
| `short_0p85s` | 0.85 s | **74.6 ms (11.4x)** | — |
| `short_2p50s` | 2.50 s | **128.5 ms (19.5x)** | — |
| `jfk_en_11s` | 11.00 s | **461.8 ms (23.8x)** | **480.7 ms (22.9x)** |
| `fleurs_en_25s` | 25.68 s | **1,131.5 ms (22.7x)** | **1,178.7 ms (21.8x)** |
| `fleurs_zh_25s` | 25.02 s | **1,338.6 ms (18.7x)** | **1,394.3 ms (17.9x)** |
| `multispeaker_en_31s` | 31.50 s | **1,467.6 ms (21.5x)** | **1,536.1 ms (20.5x)** |

*Median of 5 warm runs (`governor=ondemand`). Clang 18 is within ~1% of GCC 13.*

### CPU Comparison vs CrispASR & Sherpa-ONNX (ARM64 Host, 4 Threads)

| Clip | Audio | Sherpa-ONNX INT8 (no-ts) | CrispASR Q8_0 (no-ts / with-ts) | **ct2n W8A8_K128 (no-ts / with-ts)** | Speedup vs CrispASR / Sherpa |
|---|---:|---:|---:|---:|---:|
| `jfk_en_11s` | 11.00 s | 181.4 ms (60.7x) | 170.0 / 190.0 ms | **77.4 ms (142.2x) / 83.3 ms (132.1x)** | **2.20–2.28x / 2.34x** |
| `fleurs_en_25s` | 25.68 s | 424.5 ms (60.5x) | 410.0 / 460.0 ms | **190.0 ms (135.2x) / 203.4 ms (126.3x)** | **2.16–2.26x / 2.23x** |
| `fleurs_zh_25s` | 25.02 s | 549.8 ms (45.5x) | 440.0 / 480.0 ms | **201.5 ms (124.2x) / 215.6 ms (116.0x)** | **2.18–2.23x / 2.73x** |
| `multispeaker_en_31s` | 31.50 s | 558.3 ms (56.4x) | 510.0 / 570.0 ms | **247.2 ms (127.4x) / 261.8 ms (120.3x)** | **2.06–2.18x / 2.26x** |

*Apple M4 Max, CPU-only, median of 5 warm runs. `ct2n` compiles strictly with `-march=armv8.2-a+dotprod+fp16` (no AMX/BLAS/GPU); CrispASR's macOS CPU build links Apple Accelerate BLAS.*

---

## Architecture

See [docs/architecture.md](docs/architecture.md) for the complete model specification, quantization scheme, and math details.

1. **Direct In-Memory `safetensors` Loader** ([src/hf_loader.cpp](src/hf_loader.cpp)): Parses `config.json`, `processor_config.json`, `tokenizer.json`, and `model.safetensors` directly in C++20; generates exact Slaney FP32 mel filters; folds `BatchNorm1d` (in FP64), Macaron `0.5` scales, and `multi_modal_projector` (`W_k/W_v @ W_bridge`); fuses QKV / SwiGLU Gate+Up; and packs 64B-aligned `[N/8, K/4, 8, 4]` `SDOT` panels in parallel straight into a page-aligned anonymous `mmap` RAM arena (`436.8 MiB`, `MADV_HUGEPAGE` on Linux) — zero disk cache files written.
2. **Strict `W8A8_K128` Quantization**: Per-output-channel symmetric INT8 weights paired with dynamic `K=128` block-quantized INT8 activations handle encoder `down_proj` outliers (`max/rms` up to `48x`) with zero extra weight storage and `<0.08%` CER across 14 languages.
3. **Zero-Stack `5x8` Inline `asm` `SDOT` Microkernel** ([src/kernels_neon.cpp](src/kernels_neon.cpp)): Keeps all 10 FP32 accumulators (`v10..v19`) and 10 INT32 accumulators (`v20..v29`) resident in NEON registers across the full `K` reduction with double-buffered `B` (`v5..v8`), overlapped `LD1` scale loads, and fused scale/bias/residual epilogue — hitting **482 GOPS** (`K=2304`) / **416 GOPS** (`K=768`) on Pi 5 Cortex-A76, paired with `MC=60` and `MC_STEP=30, MC_MAX=40` cache blocking.
4. **L2-Resident Streaming Subsampler & Fused Per-Head `QKV + SDPA`** ([src/encoder.cpp](src/encoder.cpp)): Eliminates ~400 MB of subsampler DRAM traffic via per-thread 3-row L2 ring buffers (`360 KB < 512 KB` L2) and fuses per-head `att_qkv + QK-RMSNorm + RoPE + FP16 + 4x4 SDPA` (with fused 4-row `softmax_4x_pack_f16` and zero-spill `vfmaq_lane_f16`), alongside L1D-resident `fused_ffn_gu_swiglu_quantize_k128` and `fused_conv_pw1_glu`.
5. **Single-Core `LDNP` Decode Tuned for Pi 5 LPDDR4X** ([src/kernels_neon.cpp](src/kernels_neon.cpp), [src/decoder.cpp](src/decoder.cpp)): Hand-scheduled `1x8` non-temporal `LDNP + PRFM PLDL1STRM #256` GEMV saturates BCM2712's single 32-bit LPDDR4X-4267 channel at **13.43 GB/s on 1 core** without evicting KV caches from the 2 MiB L3 — paired with `1T` RPi5 auto-decode (zero futex wakeups or DRAM row-buffer contention), fused `LM-head + argmax`, contiguous 2-pass `M=1` `FFN + SwiGLU`, and sparse-V FP16 cross-attention (`6.35 ms/tok`).
6. **Zero-Allocation Alignment, Fast Frontend & Per-Worker `ThreadPool`** ([src/align.cpp](src/align.cpp), [src/audio.cpp](src/audio.cpp), [src/thread_pool.cpp](src/thread_pool.cpp)): Fused CTC GEMM + online `logsumexp` (no 24 MB logits buffer), L1D-tiled 5-tap dilated Conv1d + fused `SiLU + quantize_k128` for the 10 ms boundary head, 256-pt real FFT + sparse Slaney mel spans + fast Box-Muller dither, and per-worker wake slots so capped dispatches never wake idle cores.

## License

Code in this repository is licensed under the [Apache License 2.0](LICENSE). Model weights from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) are governed by their upstream license on Hugging Face.
