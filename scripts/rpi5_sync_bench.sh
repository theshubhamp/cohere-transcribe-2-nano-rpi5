#!/usr/bin/env bash
# Sync ct2n source, Hugging Face model checkpoint, and benchmark audio to a Raspberry Pi 5 over SSH,
# compile natively for Cortex-A76 (ARMv8.2-A+dotprod+fp16), and run benchmarks.
#
# Usage:
#   ./scripts/rpi5_sync_bench.sh <user@host> [remote_dir] [--with-baselines]

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <user@rpi5-host> [remote_dir] [--with-baselines]"
    exit 1
fi

HOST="$1"
REMOTE_DIR="${2:-~/ct2n-rpi5}"
WITH_BASELINES=0
for arg in "$@"; do
    if [[ "$arg" == "--with-baselines" ]]; then
        WITH_BASELINES=1
    fi
done

echo "==> Syncing source, scripts, and tests to ${HOST}:${REMOTE_DIR} ..."
ssh "${HOST}" "mkdir -p ${REMOTE_DIR}/models/cohere-transcribe-2.0-nano ${REMOTE_DIR}/data ${REMOTE_DIR}/baselines"
rsync -avz --delete \
    --exclude '.git' \
    --exclude '.venv' \
    --exclude 'build' \
    --exclude 'models' \
    --exclude 'data' \
    --exclude 'baselines' \
    --exclude 'bench_results' \
    ./ "${HOST}:${REMOTE_DIR}/"

if [[ -f models/cohere-transcribe-2.0-nano/model.safetensors ]]; then
    echo "==> Syncing Hugging Face checkpoint (models/cohere-transcribe-2.0-nano) ..."
    rsync -avz --progress \
        --exclude 'tests' \
        --exclude 'fp8_scales.safetensors' \
        models/cohere-transcribe-2.0-nano/ "${HOST}:${REMOTE_DIR}/models/cohere-transcribe-2.0-nano/"
fi

echo "==> Syncing benchmark WAV clips ..."
for wav in \
    data/jfk.wav \
    data/multispeaker.wav \
    models/cohere-transcribe-2.0-nano/tests/audio/en_us-1852__row_000300.wav \
    models/cohere-transcribe-2.0-nano/tests/audio/cmn_hans_cn-1759__row_000709.wav; do
    if [[ -f "${wav}" ]]; then
        rsync -avz "${wav}" "${HOST}:${REMOTE_DIR}/data/$(basename "${wav}")"
    fi
done

if [[ "${WITH_BASELINES}" -eq 1 ]]; then
    echo "==> Syncing baseline weights (GGUF Q8_0 + Sherpa-ONNX INT8) ..."
    if [[ -f baselines/models/crispasr/cohere-transcribe-2-nano-q8_0.gguf ]]; then
        rsync -avz --progress baselines/models/crispasr/cohere-transcribe-2-nano-q8_0.gguf "${HOST}:${REMOTE_DIR}/baselines/"
    fi
    if [[ -d baselines/models/sherpa-onnx ]]; then
        rsync -avz --progress baselines/models/sherpa-onnx/ "${HOST}:${REMOTE_DIR}/baselines/sherpa-onnx/"
    fi
fi

echo "==> Building and benchmarking on Raspberry Pi 5 (${HOST}) ..."
ssh "${HOST}" bash -s "${REMOTE_DIR}" "${WITH_BASELINES}" << 'REMOTE_EOF'
set -euo pipefail
REMOTE_DIR="$1"
WITH_BASELINES="$2"
cd "${REMOTE_DIR}"

echo "--- Hardware Info ---"
lscpu | grep -E "Model name|CPU\(s\)|Flags|MHz" || uname -a
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true

CXX_BIN="g++"
if command -v clang++ >/dev/null 2>&1; then
    CXX_BIN="clang++"
fi
echo "--- Building ct2n with ${CXX_BIN} (TARGET=rpi5) ---"
make clean
make TARGET=rpi5 CXX="${CXX_BIN}" -j4
make TARGET=rpi5 CXX="${CXX_BIN}" test

echo "--- Benchmarking ct2n (4 threads, text-only) ---"
for pair in \
    "en:data/jfk.wav" \
    "en:data/en_us-1852__row_000300.wav" \
    "zh:data/cmn_hans_cn-1759__row_000709.wav" \
    "en:data/multispeaker.wav"; do
    lang="${pair%%:*}"
    wav="${pair#*:}"
    [[ -f "${wav}" ]] || continue
    echo ">>> [no-ts] ${wav} (${lang})"
    ./build/ct2n-cli -m models/cohere-transcribe-2.0-nano -t 4 -l "${lang}" --no-timestamps --runs 3 "${wav}" >/dev/null
done

echo "--- Benchmarking ct2n (4 threads, WITH word timestamps) ---"
for pair in \
    "en:data/jfk.wav" \
    "en:data/en_us-1852__row_000300.wav" \
    "zh:data/cmn_hans_cn-1759__row_000709.wav" \
    "en:data/multispeaker.wav"; do
    lang="${pair%%:*}"
    wav="${pair#*:}"
    [[ -f "${wav}" ]] || continue
    echo ">>> [with-ts] ${wav} (${lang})"
    ./build/ct2n-cli -m models/cohere-transcribe-2.0-nano -t 4 -l "${lang}" --runs 3 "${wav}" >/dev/null
done

if [[ "${WITH_BASELINES}" -eq 1 ]]; then
    if [[ ! -x baselines/crispasr-linux-arm64/crispasr ]]; then
        echo "--- Downloading CrispASR linux-arm64 release ---"
        curl -fsSL https://github.com/CrispStrobe/CrispASR/releases/download/v0.8.58/crispasr-linux-arm64.tar.gz -o baselines/crispasr-linux-arm64.tar.gz
        tar -xzf baselines/crispasr-linux-arm64.tar.gz -C baselines/
    fi
    if [[ -x baselines/crispasr-linux-arm64/crispasr && -f baselines/cohere-transcribe-2-nano-q8_0.gguf ]]; then
        echo "--- Benchmarking CrispASR linux-arm64 (4 threads) ---"
        for pair in "en:data/jfk.wav" "en:data/en_us-1852__row_000300.wav" "zh:data/cmn_hans_cn-1759__row_000709.wav" "en:data/multispeaker.wav"; do
            lang="${pair%%:*}"
            wav="${pair#*:}"
            [[ -f "${wav}" ]] || continue
            echo ">>> [CrispASR no-ts] ${wav}"
            ./baselines/crispasr-linux-arm64/crispasr -m baselines/cohere-transcribe-2-nano-q8_0.gguf -ng --gpu-backend cpu -t 4 -l "${lang}" -nt "${wav}" 2>&1 | grep -E "transcribed "
            echo ">>> [CrispASR with-ts] ${wav}"
            ./baselines/crispasr-linux-arm64/crispasr -m baselines/cohere-transcribe-2-nano-q8_0.gguf -ng --gpu-backend cpu -t 4 -l "${lang}" -ojf -of /tmp/crisp_out "${wav}" 2>&1 | grep -E "transcribed "
        done
    fi
fi
REMOTE_EOF
