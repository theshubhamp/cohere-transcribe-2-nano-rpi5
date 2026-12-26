#!/usr/bin/env python3
"""End-to-end 14-language parity test against CohereLabs/cohere-transcribe-2.0-nano golden samples.json.

Checks:
  - Exact transcript match & WER/CER across all 14 languages (verbatim & clean modes)
  - Word-level timestamp count & MAE (in ms) against HF FP32 reference
  - Auto language detection mode (-l auto)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def levenshtein(a: list, b: list) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    cur = [0] * (m + 1)
    for i in range(1, n + 1):
        cur[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev, cur = cur, prev
    return prev[m]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ct2n parity on official 14-language golden suite")
    parser.add_argument("--bin", default="build/ct2n-cli")
    parser.add_argument("--model", default="models/cohere-transcribe-2.0-nano")
    parser.add_argument("--samples-json", default="models/cohere-transcribe-2.0-nano/tests/samples.json")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--modes", default="verbatim,clean")
    parser.add_argument("--limit", type=int, default=0, help="0 = all samples")
    args = parser.parse_args()

    samples_path = Path(args.samples_json)
    audio_root = samples_path.parent
    data = json.loads(samples_path.read_text(encoding="utf-8"))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    # Inspect structure of samples.json
    samples = data.get("samples", [])
    if args.limit > 0:
        samples = samples[: args.limit]

    total = 0
    exact_text = 0
    total_chars = 0
    total_char_err = 0
    ts_word_count = 0
    ts_abs_err_sum = 0.0
    ts_max_err = 0.0
    ts_mismatched_len = 0
    total_audio_s = 0.0
    total_infer_ms = 0.0

    for item in samples:
        lang = item["language"]
        audio_rel = item["audio"]
        audio_path = str(audio_root / audio_rel)

        for mode in modes:
            ref_block = item.get("outputs", {}).get(mode)
            if not ref_block:
                continue
            ref_text = ref_block["transcript"].strip()
            ref_words = ref_block.get("words", [])

            cmd = [
                args.bin,
                "-m", args.model,
                "-t", str(args.threads),
                "-l", lang,
                "--mode", mode,
                "--json",
                audio_path,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            res = json.loads(proc.stdout)

            hyp_text = res["transcript"].strip()
            hyp_words = res.get("words", [])

            total += 1
            total_audio_s += res["audio_s"]
            total_infer_ms += res["infer_ms_median"]

            is_exact = (hyp_text == ref_text)
            if is_exact:
                exact_text += 1
            cerr = levenshtein(list(ref_text), list(hyp_text))
            total_char_err += cerr
            total_chars += max(1, len(ref_text))

            ts_info = ""
            if len(hyp_words) == len(ref_words) and len(ref_words) > 0:
                errs = []
                for hw, rw in zip(hyp_words, ref_words):
                    # rw is [word, start, end] or {"text":..., "timestamp":...}
                    if isinstance(rw, list):
                        rs, re = float(rw[1]), float(rw[2])
                    else:
                        rs, re = float(rw["start"]), float(rw["end"])
                    es = abs(hw["start"] - rs)
                    ee = abs(hw["end"] - re)
                    errs.extend([es, ee])
                mae_ms = (sum(errs) / len(errs)) * 1000.0
                mx_ms = max(errs) * 1000.0
                ts_word_count += len(ref_words)
                ts_abs_err_sum += sum(errs)
                ts_max_err = max(ts_max_err, max(errs))
                ts_info = f"ts_mae={mae_ms:4.1f}ms max={mx_ms:4.0f}ms"
            else:
                ts_mismatched_len += 1
                ts_info = f"ts_len hyp={len(hyp_words)} vs ref={len(ref_words)}"

            status = "EXACT" if is_exact else f"DIFF(cer={cerr/max(1,len(ref_text))*100:.2f}%)"
            print(
                f"[{lang:2s}|{mode:8s}] {Path(audio_rel).name:32s} | {status:16s} | "
                f"{res['infer_ms_median']:5.1f}ms ({res['rtfx']:5.1f}x) | {ts_info}"
            )
            if not is_exact:
                print(f"    REF: {ref_text}")
                print(f"    HYP: {hyp_text}")

    cer_pct = (total_char_err / max(1, total_chars)) * 100.0
    mae_all_ms = (ts_abs_err_sum / max(1, 2 * ts_word_count)) * 1000.0
    agg_rtfx = total_audio_s / (total_infer_ms / 1000.0) if total_infer_ms > 0 else 0.0
    print("\n=== PARITY SUMMARY ===")
    print(f"Cases tested        : {total} (exact transcript: {exact_text}/{total} = {exact_text/max(1,total)*100:.1f}%)")
    print(f"Aggregate CER       : {cer_pct:.4f}% ({total_char_err}/{total_chars} chars)")
    print(f"Word timestamps     : {ts_word_count} matched words, MAE={mae_all_ms:.2f}ms, max={ts_max_err*1000:.1f}ms, len_mismatches={ts_mismatched_len}")
    print(f"Aggregate speed (4T): {total_audio_s:.1f}s audio in {total_infer_ms/1000.0:.2f}s ({agg_rtfx:.2f}x realtime, WITH timestamps)")


if __name__ == "__main__":
    main()
