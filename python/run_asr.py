#!/usr/bin/env python3
"""Run paraformer-zh on AX650.

  python3 run_asr.py --wav a.wav
  python3 run_asr.py --eval                       # export/eval_wavs + CER
  python3 run_asr.py --eval --dump-dir out_npz    # dump per-file tensors
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from asr_ax.asr import ParaformerAx  # noqa: E402


def _read_wav_stdlib(path):
    """PCM WAV fallback for boards without ffmpeg (16k mono is the fast path)."""
    import wave
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 1:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        a = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported wav sample width {sw}: {path}")
    if ch > 1:
        a = a.reshape(-1, ch).mean(1)
    if sr != 16000:
        t = np.arange(int(round(len(a) * 16000 / sr)), dtype=np.float64) * (sr / 16000.0)
        a = np.interp(t, np.arange(len(a)), a).astype(np.float32)
    return a.astype(np.float32)


def read_audio(path):
    """16k mono float32 via ffmpeg; falls back to stdlib wave when unavailable."""
    if shutil.which("ffmpeg"):
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "f32le",
             "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"],
            capture_output=True, check=True).stdout
        return np.frombuffer(out, np.float32).copy()
    return _read_wav_stdlib(path)


def norm_text(s):
    return re.sub(r"[\s，。、？！,.?!\-—…“”\"'':：;；]", "", s)


def cer(ref, hyp):
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return float("nan")
    # levenshtein
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav")
    ap.add_argument("--model-dir", "--models-dir", dest="model_dir",
                    default=os.path.join(HERE, "models"))
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--eval-dir", default=os.path.join(os.path.dirname(HERE), "export", "eval_wavs"))
    ap.add_argument("--stream", action="store_true", help="incremental sliding-prefix mode")
    ap.add_argument("--step-ms", type=int, default=600)
    ap.add_argument("--dump-dir")
    ap.add_argument("--json-out")
    args = ap.parse_args()

    t0 = time.perf_counter()
    asr = ParaformerAx(args.model_dir, args.T, args.N)
    print(f"load {time.perf_counter()-t0:.2f}s  backend {asr.enc.backend}  T={args.T} N={args.N}")

    jobs = []
    if args.eval:
        meta = json.load(open(os.path.join(args.eval_dir, "meta.json")))
        jobs = [(os.path.join(args.eval_dir, m["file"]), m) for m in meta]
    elif args.wav:
        jobs = [(args.wav, None)]
    else:
        ap.error("need --wav or --eval")

    results = []
    try:
        for i, (p, meta) in enumerate(jobs):
            wav = read_audio(p)
            dump = None
            if args.dump_dir:
                os.makedirs(args.dump_dir, exist_ok=True)
                dump = os.path.join(args.dump_dir, f"{i:02d}.npz")
            if args.stream:
                t0 = time.perf_counter()
                first = None
                last = ""
                nup = 0
                for part, end_s in asr.transcribe_stream(wav, 16000, args.step_ms):
                    nup += 1
                    if first is None:
                        first = time.perf_counter() - t0
                    last = part
                    print(f"   [{end_s:5.2f}s] {part}")
                text = last
                total = time.perf_counter() - t0
                ids = []
                tim = {"feat": 0.0, "encoder": 0.0, "predictor": 0.0, "cif": 0.0,
                       "decoder": 0.0, "decode": 0.0, "total": total,
                       "first_text": first if first is not None else total,
                       "n_updates": nup, "step_ms": args.step_ms,
                       "n_frames": 0, "token_num": 0}
            else:
                text, ids, tim = asr.transcribe(wav, 16000, dump=dump)
            r = {"file": os.path.basename(p), "dur": round(len(wav) / 16000, 2),
                 "text": text, "timing": {k: round(v, 4) for k, v in tim.items()}}
            if meta and meta.get("text"):
                r["ref"] = meta["text"]
                r["cer"] = round(cer(meta["text"], text), 4)
            results.append(r)
            if args.stream:
                print(f"[{i:02d}] {r['dur']:.2f}s stream step={tim['step_ms']}ms "
                      f"first={tim['first_text']:.3f}s updates={tim['n_updates']} "
                      f"total={tim['total']:.3f}s rtf={tim['total']/r['dur']:.3f} "
                      f"cer={r.get('cer', '-')}")
            else:
                print(f"[{i:02d}] {r['dur']:.2f}s enc={tim['encoder']:.3f}s "
                      f"dec={tim['decoder']:.3f}s total={tim['total']:.3f}s "
                      f"cer={r.get('cer', '-')}")
            print("   hyp:", text)
            if "ref" in r:
                print("   ref:", r["ref"])
    finally:
        asr.close()
    if args.json_out:
        json.dump(results, open(args.json_out, "w"), ensure_ascii=False, indent=1)
    cers = [r["cer"] for r in results if "cer" in r]
    if cers:
        print(f"mean CER {sum(cers)/len(cers):.4f} over {len(cers)} utts")
    if len(results) > 1:
        rt = [r["timing"]["total"] / r["dur"] for r in results if r["dur"] > 0]
        print(f"mean RTF {sum(rt)/len(rt):.3f}")


if __name__ == "__main__":
    main()
