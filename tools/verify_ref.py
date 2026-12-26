#!/usr/bin/env python3
"""Reference runner for CohereLabs/cohere-transcribe-2.0-nano using HF Transformers.

Runs exact PyTorch reference transcription + word-level timestamps and optionally
dumps intermediate tensors for verifying the C/C++ ct2n runtime layer-by-layer.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration


def load_wav_16k(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if sr != 16000:
        import scipy.signal

        n_out = int(round(len(audio) * 16000 / sr))
        audio = scipy.signal.resample(audio, n_out).astype(np.float32)
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description="HF PyTorch reference for Cohere Transcribe 2 Nano")
    parser.add_argument("--model-dir", default="models/cohere-transcribe-2.0-nano")
    parser.add_argument("--audio", required=True, help="Path to WAV file")
    parser.add_argument("--lang", default="en", help="Language code or 'auto'")
    parser.add_argument("--mode", default="verbatim", choices=["verbatim", "clean"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timestamps", action="store_true", help="Compute word-level timestamps")
    parser.add_argument("--dump-dir", default=None, help="Optional directory to dump reference tensors")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(args.model_dir, dtype=dtype)
    model.eval()
    load_s = time.perf_counter() - t0

    audio = load_wav_16k(args.audio)
    dur_s = len(audio) / 16000.0
    lang = None if args.lang == "auto" else args.lang

    for run_idx in range(args.runs):
        t_start = time.perf_counter()
        inputs = processor.apply_transcription_request(
            audio=audio,
            language=lang,
            transcript_mode=args.mode,
        )
        audio_chunk_index = inputs.get("audio_chunk_index")
        t_feat = time.perf_counter()

        model_inputs = {
            k: (v.to(dtype=dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in inputs.items()
            if k != "audio_chunk_index"
        }

        gen_kwargs = {
            "max_new_tokens": 512,
            "do_sample": False,
        }
        if args.timestamps:
            gen_kwargs["return_alignment_logits"] = True
        else:
            gen_kwargs["return_dict_in_generate"] = True

        with torch.no_grad():
            outputs = model.generate(**model_inputs, **gen_kwargs)
        t_gen = time.perf_counter()

        seqs = outputs.sequences
        texts = processor.decode(seqs, skip_special_tokens=True, audio_chunk_index=audio_chunk_index)
        text = texts[0] if isinstance(texts, list) else texts

        aligned = None
        if args.timestamps:
            chunk_texts = processor.decode(seqs, skip_special_tokens=True)
            if isinstance(chunk_texts, str):
                chunk_texts = [chunk_texts]
            aligned = processor.align_word_timestamps(
                chunk_texts,
                outputs.alignment_logits,
                inputs["attention_mask"],
                language=[lang] * len(chunk_texts),
                audio_chunk_index=audio_chunk_index,
            )
        t_end = time.perf_counter()

        total_s = t_end - t_start
        print(
            f"[run {run_idx + 1}/{args.runs}] audio={dur_s:.2f}s load={load_s:.2f}s "
            f"feat={(t_feat - t_start)*1000:.1f}ms gen={(t_gen - t_feat)*1000:.1f}ms "
            f"align={(t_end - t_gen)*1000:.1f}ms total={total_s*1000:.1f}ms "
            f"RTF={total_s/dur_s:.4f} RTFx={dur_s/total_s:.2f}x"
        )

    print(f"PROMPT_IDS: {inputs['decoder_input_ids'].tolist()}")
    print(f"OUTPUT_IDS: {seqs.tolist()}")
    print(f"TRANSCRIPT: {text}")
    if aligned is not None:
        item = aligned[0] if isinstance(aligned, list) else aligned
        print(f"TIMESTAMPS ({len(item['chunks'])} words):")
        for ch in item["chunks"]:
            print(f"  [{ch['timestamp'][0]:6.2f} -> {ch['timestamp'][1]:6.2f}] {ch['text']}")
        if item.get("alignment_error"):
            print(f"ALIGNMENT_ERROR: {item['alignment_error']}")

    if args.dump_dir:
        out_dir = Path(args.dump_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "input_features.npy", inputs["input_features"].float().numpy())
        np.save(out_dir / "attention_mask.npy", inputs["attention_mask"].numpy())
        np.save(out_dir / "decoder_input_ids.npy", inputs["decoder_input_ids"].numpy())
        np.save(out_dir / "output_ids.npy", seqs.numpy())

        with torch.no_grad():
            enc_in = inputs["input_features"].to(dtype=dtype)
            enc_mask = inputs["attention_mask"]
            sub_out = model.model.encoder.subsampler(enc_in, enc_mask)
            enc_out = model.model.encoder(enc_in, attention_mask=enc_mask, output_hidden_states=True)
            proj_out = model.model.multi_modal_projector(enc_out.last_hidden_state)
            np.save(out_dir / "subsampler_out.npy", sub_out.float().numpy())
            np.save(out_dir / "enc_block0.npy", enc_out.hidden_states[1].float().numpy())
            np.save(out_dir / "enc_block8.npy", enc_out.hidden_states[9].float().numpy())
            np.save(out_dir / "enc_block18.npy", enc_out.hidden_states[19].float().numpy())
            np.save(out_dir / "enc_last_hidden.npy", enc_out.last_hidden_state.float().numpy())
            np.save(out_dir / "enc_projected.npy", proj_out.float().numpy())
            if args.timestamps and outputs.alignment_logits is not None:
                np.save(
                    out_dir / "word_timestamp_logits.npy",
                    outputs.alignment_logits.word_timestamp_logits.float().numpy(),
                )
                if outputs.alignment_logits.word_boundary_logits is not None:
                    np.save(
                        out_dir / "word_boundary_logits.npy",
                        outputs.alignment_logits.word_boundary_logits.float().numpy(),
                    )
        meta = {
            "audio": args.audio,
            "lang": args.lang,
            "mode": args.mode,
            "duration_s": dur_s,
            "transcript": text,
            "prompt_ids": inputs["decoder_input_ids"].tolist(),
            "output_ids": seqs.tolist(),
            "aligned": aligned[0] if isinstance(aligned, list) else aligned,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"Dumped reference tensors to {out_dir}")


if __name__ == "__main__":
    main()
