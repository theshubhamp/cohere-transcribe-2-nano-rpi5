# Cohere Transcribe 2 Nano for Raspberry Pi 5

A zero-dependency C/C++20 ARM64 NEON (`SDOT` + `FP16`) inference runtime (`ct2n`) for [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M parameters), purpose-built for **Raspberry Pi 5** (quad-core Cortex-A76). It loads standard Hugging Face `safetensors` checkpoints directly into memory with no conversion step, no disk cache, and full 14-language + 10 ms word-timestamp parity (`0.0687%` CER, `1.82 ms` MAE).

Runs at **17–26x realtime on Raspberry Pi 5** (`21–24x` on English with 10 ms word timestamps) — **2.1–2.3x faster than CrispASR** and **2.2–2.7x faster than Sherpa-ONNX** on ARM64 CPU (`-march=armv8.2-a+dotprod+fp16`, no BLAS/AMX/GPU).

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
| `short_0p85s` | 0.85 s | **70.9 ms (11.9x)** *(2T: 70.1 ms)* | — |
| `short_2p50s` | 2.50 s | **116.4 ms (21.4x)** | — |
| `jfk_en_11s` | 11.00 s | **416.1 ms (26.4x)** | **476.0 ms (23.1x)** |
| `fleurs_en_25s` | 25.68 s | **1,192.9 ms (21.5x)** | **1,237.6 ms (20.8x)** |
| `fleurs_zh_25s` | 25.02 s | **1,443.9 ms (17.3x)** | **1,411.0 ms (17.7x)** |
| `multispeaker_en_31s` | 31.50 s | **1,446.7 ms (21.8x)** | **1,319.0 ms (23.9x)** *(cool 2.4 GHz)* |

*Warm `min` inference latency at 63–69 °C (`governor=ondemand`). Clang 18 is within ~1% of GCC 13.*

### CPU Comparison vs CrispASR & Sherpa-ONNX (ARM64 Host, 4 Threads)

| Clip | Audio | Sherpa-ONNX INT8 (no-ts) | CrispASR Q8_0 (no-ts / with-ts) | **ct2n (no-ts / with-ts)** | Speedup vs CrispASR / Sherpa |
|---|---:|---:|---:|---:|---:|
| `jfk_en_11s` | 11.00 s | 181.4 ms (60.7x) | 170.0 / 190.0 ms | **80.8 ms (136.1x) / 83.7 ms (131.4x)** | **2.10–2.27x / 2.25x** |
| `fleurs_en_25s` | 25.68 s | 424.5 ms (60.5x) | 410.0 / 460.0 ms | **191.2 ms (134.3x) / 196.2 ms (130.9x)** | **2.14–2.34x / 2.22x** |
| `fleurs_zh_25s` | 25.02 s | 549.8 ms (45.5x) | 440.0 / 480.0 ms | **200.4 ms (124.9x) / 209.9 ms (119.2x)** | **2.20–2.29x / 2.74x** |
| `multispeaker_en_31s` | 31.50 s | 558.3 ms (56.4x) | 510.0 / 570.0 ms | **239.5 ms (131.5x) / 248.7 ms (126.7x)** | **2.13–2.29x / 2.33x** |

*Apple M4 Max, CPU-only, median of 5 warm runs. `ct2n` compiles strictly with `-march=armv8.2-a+dotprod+fp16` (no AMX/BLAS/GPU); CrispASR's macOS CPU build links Apple Accelerate BLAS.*

---

## Architecture

See [docs/architecture.md](docs/architecture.md) for the complete model specification, quantization scheme, and math details.

1. **Direct In-Memory `safetensors` Loader** ([src/hf_loader.cpp](src/hf_loader.cpp)): Parses `config.json`, `processor_config.json`, `tokenizer.json`, and `model.safetensors` directly in C++20; generates exact Slaney FP32 mel filters; folds `BatchNorm1d` (in FP64), Macaron `0.5` scales, and `multi_modal_projector` (`W_k/W_v @ W_bridge`); fuses QKV / SwiGLU Gate+Up; and packs `Q8_8x4` encoder/alignment panels and `Q6_sym_G128` decoder blocks in parallel straight into a page-aligned anonymous `mmap` RAM arena (`419.6 MiB`, `MADV_HUGEPAGE` on Linux) — zero disk cache files written.
2. **Mixed-Precision `W8A8` Encoder + `Q6_sym_G128` Decoder**: Per-row pure-INT32 `W8A8` on encoder projections (`ffn_gu`, `att_qkv`, `att_out`, `conv_pw1`, `conv_pw2`, `sub.conv3/6`, `cross_kv`, `boundary_head`) with `K=128` block-quantized activations retained where SwiGLU/CTC outliers require it (`ffn_down`, `sub.out`, `align.ctc`), paired with symmetric 6-bit (`Q6_sym_G128`, 6.125 bpw) across all 7 decoder projections (`-23.4%` DRAM traffic) — achieving **0.0687% CER** and **1.82 ms** timestamp MAE across 14 languages.
3. **Pure-INT32 `8x8` & Zero-Stack `5x8` Inline `asm` `SDOT` Microkernels** ([src/kernels_neon.cpp](src/kernels_neon.cpp)): Eliminates `K=128` FP32 breaks across per-row encoder projections via a 16-accumulator pure-INT32 `8x8` `SDOT` microkernel (up to **538 GOPS** peak / **444–474 GOPS** sustained end-to-end on Pi 5 Cortex-A76), paired with the zero-stack `5x8` `K=128` kernel (`460 GOPS`) for `ffn_down`.
4. **FP16 Streaming Subsampler & INT8 `SDOT` Encoder/Decoder Attention** ([src/encoder.cpp](src/encoder.cpp), [src/decoder.cpp](src/decoder.cpp)): Uses FP16 L2-resident 3-row subsampler ring buffers (`144 KB` vs `288 KB` FP32) + NEON 4×4 transpose; fuses per-head `QKV + QK-RMSNorm + RoPE + INT8` with 4×4 INT8 `SDOT` `Q@K^T` (`38 KB/head` fits in L1D, `2.57x` faster) and FP16 `vfmaq_lane_f16` `P@V` (`85%` of Pi 5 FP16 peak); and runs a single-barrier 32-task `prepare_cross_kv` packing `1.61 MiB` L3-resident 4-key INT8 `cross_k8`.
5. **Single-Core `Q6_sym_G128` `LDNP` Decode Tuned for Pi 5 LPDDR4X** ([src/kernels_neon.cpp](src/kernels_neon.cpp), [src/decoder.cpp](src/decoder.cpp)): 784-byte `8×128` blocks aligned 1:1 with `K=128` activation groups using unsigned shifted storage (`u = q + 32`), ARM64 `BIT #0x30` high-bit insertion, Cortex-A76 Pipe-V0 `ADD` shift offload, non-temporal `LDNP + PRFM #768–896`, batched `M=6` prompt prefill, fused `LM-head + argmax`, and contiguous 2-pass `M=1` `FFN + SwiGLU` — achieving **16.1–20.8 GB/s W8-equivalent** bandwidth (`5.27 ms/tok` on 1 core).
6. **Active-Only CTC Forced Alignment, Fast Frontend & Per-Worker `ThreadPool`** ([src/align.cpp](src/align.cpp), [src/audio.cpp](src/audio.cpp), [src/thread_pool.cpp](src/thread_pool.cpp)): Drops the unused 14,965-class `logsumexp` projection in CTC Viterbi alignment (`25.8x` faster: `23.2 → 0.9 ms`), uses pure-INT32 `8x8` L1D-tiled 5-tap dilated Conv1d for the 10 ms boundary head, 256-pt real FFT + sparse Slaney mel spans, and per-worker wake slots.

## License

Code in this repository is licensed under the [Apache License 2.0](LICENSE). Model weights from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) are governed by their upstream license on Hugging Face.
