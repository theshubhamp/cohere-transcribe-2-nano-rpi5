#!/usr/bin/env python3
"""Reproducible CPU benchmark suite for Cohere Transcribe 2 Nano.

Compares:
  - HF PyTorch FP32 reference
  - CrispASR (ggml Q8_0, CPU-only)
  - Sherpa-ONNX (ONNX Runtime INT8, CPU-only)
  - ct2n (our custom ARMv8.2-A NEON SDOT runtime)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf


DEFAULT_CLIPS = [
    ("jfk_en_11s", "data/jfk.wav", "en"),
    ("fleurs_en_25s", "models/cohere-transcribe-2.0-nano/tests/audio/en_us-1852__row_000300.wav", "en"),
    ("fleurs_zh_25s", "models/cohere-transcribe-2.0-nano/tests/audio/cmn_hans_cn-1759__row_000709.wav", "zh"),
    ("multispeaker_en_31s", "data/multispeaker.wav", "en"),
]


def wav_duration(path: str) -> float:
    info = sf.info(path)
    return info.frames / float(info.samplerate)


def bench_crispasr(
    clip_path: str, lang: str, threads: int, runs: int, timestamps: bool,
    crispasr_bin: str, gguf_path: str
) -> dict:
    cmd = [
        crispasr_bin,
        "-m", gguf_path,
        "-ng", "--gpu-backend", "cpu",
        "-t", str(threads),
        "-l", lang,
        "--transcript-mode", "verbatim",
    ]
    if not timestamps:
        cmd.append("-nt")
    else:
        cmd.append("-ojf")
        cmd.extend(["-of", "/tmp/crispasr_bench_out"])
    cmd.append(clip_path)

    # Note: CrispASR prints "transcribed Xs audio in Ys (Zx realtime)" on stderr,
    # which excludes model load/repack time. We capture both wall time and reported infer time.
    infer_ms_list = []
    wall_ms_list = []
    transcript = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        wall_ms_list.append(wall_ms)
        transcript = proc.stdout.strip()
        infer_ms = wall_ms
        for line in proc.stderr.splitlines():
            if "transcribed " in line and " audio in " in line:
                # e.g. crispasr: transcribed 11.0s audio in 0.19s (58.5x realtime)
                try:
                    part = line.split(" audio in ")[1].split("s ")[0]
                    infer_ms = float(part) * 1000.0
                except Exception:
                    pass
        infer_ms_list.append(infer_ms)

    return {
        "infer_ms_median": sorted(infer_ms_list)[len(infer_ms_list) // 2],
        "infer_ms_min": min(infer_ms_list),
        "wall_ms_median": sorted(wall_ms_list)[len(wall_ms_list) // 2],
        "transcript": transcript,
    }


def bench_sherpa(clips: list[tuple[str, str, str]], threads: int, runs: int, model_dir: str) -> dict[str, dict]:
    import sherpa_onnx

    results = {}
    # Group by language because sherpa-onnx takes language in recognizer config
    by_lang: dict[str, list[tuple[str, str]]] = {}
    for name, path, lang in clips:
        by_lang.setdefault(lang, []).append((name, path))

    for lang, items in by_lang.items():
        t0 = time.perf_counter()
        rec = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=os.path.join(model_dir, "encoder.int8.onnx"),
            decoder=os.path.join(model_dir, "decoder.int8.onnx"),
            tokens=os.path.join(model_dir, "tokens.txt"),
            num_threads=threads,
            language=lang,
            provider="cpu",
        )
        load_ms = (time.perf_counter() - t0) * 1000.0
        for name, path in items:
            audio, sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=-1)
            times = []
            text = ""
            # Warmup 1 run
            s = rec.create_stream()
            s.accept_waveform(sr, audio)
            rec.decode_stream(s)
            for _ in range(runs):
                ts = time.perf_counter()
                s = rec.create_stream()
                s.accept_waveform(sr, audio)
                rec.decode_stream(s)
                times.append((time.perf_counter() - ts) * 1000.0)
                text = s.result.text.strip()
            results[name] = {
                "load_ms": load_ms,
                "infer_ms_median": sorted(times)[len(times) // 2],
                "infer_ms_min": min(times),
                "transcript": text,
            }
    return results


def bench_ct2n(
    clips: list[tuple[str, str, str]], threads: int, runs: int, timestamps: bool,
    ct2n_bin: str, model_path: str
) -> dict[str, dict]:
    results = {}
    for name, path, lang in clips:
        cmd = [
            ct2n_bin,
            "-m", model_path,
            "-t", str(threads),
            "-l", lang,
            "--mode", "verbatim",
            "--runs", str(runs),
            "--json",
        ]
        if not timestamps:
            cmd.append("--no-timestamps")
        cmd.append(path)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(proc.stdout)
        results[name] = data
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Cohere Transcribe 2 Nano runtimes")
    parser.add_argument("--engines", default="crispasr,sherpa", help="Comma-separated: crispasr,sherpa,ct2n")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timestamps", action="store_true", help="Enable word timestamps where supported")
    parser.add_argument("--crispasr-bin", default="baselines/crispasr/crispasr-macos-arm64/crispasr")
    parser.add_argument("--crispasr-model", default="baselines/models/crispasr/cohere-transcribe-2-nano-q8_0.gguf")
    parser.add_argument("--sherpa-dir", default="baselines/models/sherpa-onnx")
    parser.add_argument("--ct2n-bin", default="build/ct2n-cli")
    parser.add_argument("--ct2n-model", default="models/cohere-transcribe-2.0-nano")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    clips = [(n, p, l) for (n, p, l) in DEFAULT_CLIPS if os.path.exists(p)]

    summary = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threads": args.threads,
        "runs": args.runs,
        "timestamps": args.timestamps,
        "clips": {n: {"path": p, "lang": l, "duration_s": wav_duration(p)} for n, p, l in clips},
        "results": {},
    }

    if "crispasr" in engines and os.path.exists(args.crispasr_bin):
        summary["results"]["crispasr"] = {}
        for name, path, lang in clips:
            r = bench_crispasr(path, lang, args.threads, args.runs, args.timestamps, args.crispasr_bin, args.crispasr_model)
            dur = summary["clips"][name]["duration_s"]
            r["rtfx"] = dur / (r["infer_ms_median"] / 1000.0)
            summary["results"]["crispasr"][name] = r
            print(f"[CrispASR]    {name:20s} ({dur:5.2f}s) infer={r['infer_ms_median']:6.1f}ms (wall={r['wall_ms_median']:6.1f}ms) RTFx={r['rtfx']:6.2f}x")

    if "sherpa" in engines and os.path.exists(args.sherpa_dir):
        sherpa_res = bench_sherpa(clips, args.threads, args.runs, args.sherpa_dir)
        summary["results"]["sherpa"] = sherpa_res
        for name, path, _ in clips:
            r = sherpa_res[name]
            dur = summary["clips"][name]["duration_s"]
            r["rtfx"] = dur / (r["infer_ms_median"] / 1000.0)
            print(f"[Sherpa-ONNX] {name:20s} ({dur:5.2f}s) infer={r['infer_ms_median']:6.1f}ms (min={r['infer_ms_min']:6.1f}ms) RTFx={r['rtfx']:6.2f}x")

    if "ct2n" in engines and os.path.exists(args.ct2n_bin) and os.path.exists(args.ct2n_model):
        ct2n_res = bench_ct2n(clips, args.threads, args.runs, args.timestamps, args.ct2n_bin, args.ct2n_model)
        summary["results"]["ct2n"] = ct2n_res
        for name, path, _ in clips:
            r = ct2n_res[name]
            dur = summary["clips"][name]["duration_s"]
            infer_ms = r["infer_ms_median"]
            r["rtfx"] = dur / (infer_ms / 1000.0)
            print(f"[ct2n]        {name:20s} ({dur:5.2f}s) infer={infer_ms:6.1f}ms (min={r['infer_ms_min']:6.1f}ms) RTFx={r['rtfx']:6.2f}x")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved benchmark results to {args.out}")


if __name__ == "__main__":
    main()
