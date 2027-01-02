# Cohere Transcribe 2 Nano — Architecture & Optimization Spec

Reference model: `CohereLabs/cohere-transcribe-2.0-nano` (`CohereAsrV2ForConditionalGeneration`, ~456M params, BF16 Hugging Face `safetensors` = 870 MiB, packed `Q8_8x4` + `Q6_sym_G128` in-memory arena = 419.6 MiB).

## 1. Audio Frontend (`CohereAsrFeatureExtractor`)

- Input: 16 kHz mono float32 waveform (`[-1, 1]`).
- Long audio chunking: clips > 30 s (`max_audio_clip_s=35`, `overlap_chunk_second=5`) split at minimum RMS energy in 1600-sample windows inside the trailing 5 s window.
- Deterministic dither: `1e-5 * N(0, 1)` (optional / seeded by length; negligible impact, verifiable against reference).
- Pre-emphasis: `x[t] = x[t] - 0.97 * x[t-1]` for `t >= 1`, `x[0]` unchanged.
- STFT: `n_fft=512`, `win_length=400`, `hop_length=160`, periodic=False Hann window, centered zero-padding (`pad = n_fft // 2 = 256` on both sides).
- Power spectrogram: `|STFT|^2` (257 bins).
- Mel filterbank: 128 Slaney-normalized Slaney-scale mel filters `[0, 8000 Hz]`.
- Log: `log(mel + 2^-24)`.
- Valid frames: `T_mel = floor((N_samples + 2*(n_fft//2) - n_fft) / hop_length) = floor(N_samples / 160)`.
- Per-feature normalization over valid frames:
  - `mean[f] = sum_t mel[t, f] / T_mel`
  - `var[f] = sum_t (mel[t, f] - mean[f])^2 / (T_mel - 1)` (unbiased, `ddof=1`)
  - `out[t, f] = (mel[t, f] - mean[f]) / (sqrt(var[f]) + 1e-5)`

## 2. Encoder (`CohereAsrV2Encoder`)

### 2.1 Subsampler (`subsampling_factor = 8`)
- Input: `(T_mel, 128)` -> unsqueezed `(1, T_mel, 128)`.
- `Conv2d(1 -> 256, k=3x3, s=2, p=1)` + `SiLU`
- `DWConv2d(256, k=3x3, s=2, p=1)` + `PWConv2d(256 -> 256, k=1)` + `SiLU`
- `DWConv2d(256, k=3x3, s=2, p=1)` + `PWConv2d(256 -> 256, k=1)` + `SiLU`
- Transpose & flatten `(T_enc, 256 * 16 = 4096)` -> `Linear(4096 -> 768, bias=True)`.
- Output frames: `T_enc` after 3 stride-2 `k=3, p=1` convolutions: `L -> floor((L - 1) / 2) + 1` applied 3 times.

### 2.2 24 Conformer Blocks (`d = 768`, `heads = 8`, `head_dim = 96`, `ffn = 2304`, `eps = 2^-32`)
Each block executes:
1. **Macaron SwiGLU FFN 1**: `x += 0.5 * down_proj(silu(gate_proj(norm(x))) * up_proj(norm(x)))` (all with bias; `0.5` folded into `down_proj` offline).
2. **Bidirectional Self-Attention**:
   - `h = norm(x)`
   - `Q, K, V = q_proj(h), k_proj(h), v_proj(h)` (no bias; fused QKV matmul `768 -> 2304`)
   - Per-head `RMSNorm(head_dim=96)` on `Q` and `K`
   - Standard half-split RoPE (`theta = 10000.0`) on `Q` and `K`
   - Scaled dot-product attention (`scale = 1 / sqrt(96)`)
   - `x += o_proj(attn_out)` (with bias)
3. **Conformer Convolution Module** (kept in `(T_enc, 768)` layout — zero transposes!):
   - `h = norm(x)`
   - `pw1 = pointwise_conv1(h)` (`768 -> 1536`, with bias) -> `GLU` (`a * sigmoid(b)`) -> `(T_enc, 768)`
   - `dw = depthwise_conv1d(k=9, pad=4)` with **folded `BatchNorm1d`** -> `SiLU`
   - `x += pointwise_conv2(dw)` (`768 -> 768`, with bias)
4. **Macaron SwiGLU FFN 2**: `x += 0.5 * down_proj(silu(gate_proj(norm(x))) * up_proj(norm(x)))` (`0.5` folded offline).

Hidden-state taps (before `out_norm`, 0-indexed block outputs):
- Block 8 output -> `alignment_head.word_timestamp_head` (CTC head)
- Block 18 output -> `alignment_head.projector` -> `word_boundary_head`

Final encoder norm: `out_norm = RMSNorm(768, eps=2^-32)`.

### 2.3 Multi-Modal Projector Fusion
`multi_modal_projector.linear` (`768 -> 1024`, no bias) feeds ONLY `decoder.layers[l].encoder_attn.{k_proj, v_proj}` (no norm or nonlinearity between them). At model load time, we algebraically fuse `W_k_fused = W_k @ W_proj` and `W_v_fused = W_v @ W_proj` (`768 -> 1024`) for each of the 4 decoder layers.

## 3. Decoder (`CohereAsrV2Decoder`, 4 layers)

- `d = 1024`, `intermediate = 3072`, `vocab = 16384` (tied `embed_tokens` & `proj_out`).
- Self-attention: GQA (`8` Q heads, `4` KV heads, `head_dim = 128`, no bias, per-head QK RMSNorm before RoPE, `theta = 10000.0`).
- Cross-attention: MHA (`8` Q heads, `8` KV heads, `head_dim = 128`, no bias, per-head QK RMSNorm, NO RoPE). Cross-K and Cross-V are precomputed once per utterance.
- SwiGLU MLP: `gate_proj`, `up_proj`, `down_proj` (`1024 <-> 3072`, no bias).
- Final `RMSNorm(1024, eps=2^-32)` -> `proj_out` (`1024 -> 16384`, tied with `embed_tokens`).
- Prompt template (6 tokens, prefilled as a single `M=6` GEMM):
  `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{verbatim|clean}|>", "<|{lang|unklang}|>"]`
- Stop token: `<|endoftext|>` (ID 3), `max_length = 512`.

## 4. Alignment Heads & Word Timestamps

1. **Word Timestamp Head (CTC, 80 ms resolution)**:
   - Taps encoder block 8 (`T_enc, 768`) -> `Linear(768 -> 14965, bias=True)` -> `log_softmax`.
   - Words are normalized (`NFKC` + `casefold`) and encoded with `alignment_tokenizer` (`▁` = blank ID).
   - Exact Viterbi CTC forced alignment (with automatic 2x frame split for fast speech) yields coarse `(start, end)` spectrogram-frame anchors.
2. **Word Boundary Refinement Head (10 ms resolution)**:
   - Taps encoder block 18 (`T_enc, 768`) -> `Linear(768 -> 256, bias=True)` + `subframe_embeddings(8, 256)` upsampled 8x, trimmed/padded to `T_mel` + `Conv1d(128 -> 256, k=5, p=2)` on log-mel features.
   - 4 dilated residual blocks (`dilations = [1, 2, 4, 8]`, `k = 5`):
     `MaskedGroupNorm(groups=1, C=256)` -> `Conv1d(256 -> 256, k=5, d=dilation)` -> `SiLU` -> `Conv1d(256 -> 256, k=1)` + residual.
   - `Conv1d(256 -> 2, k=1)` -> `log_sigmoid` -> `[start_score, end_score]` per 10 ms frame.
   - Exact DP (`window=48`, `penalty=0.05`, `min_duration=6`) snaps each word boundary to 10 ms precision.

## 5. Raspberry Pi 5 (Cortex-A76) Target Profile

- CPU: 4x Arm Cortex-A76 @ 2.4 GHz (ARMv8.2-A: `asimd`, `asimddp` (`SDOT`/`UDOT`), `asimdhp` (`FP16`), no `i8mm` / no `bf16`).
- Peak INT8 throughput: 2x 128-bit `SDOT` / cycle / core = 32 MACs/cycle/core = 307.2 GMAC/s (614.4 GOPS) across 4 cores.
- Caches: 64 KB L1D per core, 512 KB L2 per core, 2 MB shared L3.
- Memory: LPDDR4X-4267 (~17 GB/s peak; **13.80 GB/s** bare-metal single-core `LDNP` ceiling; **16.1–20.8 GB/s W8-equivalent** achieved on `Q6_sym_G128` decoder projections).
