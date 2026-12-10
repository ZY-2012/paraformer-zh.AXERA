#!/usr/bin/env python3
"""Build a larger AISHELL-3 test split (single clips, 3-8s, speaker-diverse)."""
from __future__ import annotations

import argparse
import json
import os
import random

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
AISHELL_ROOT = ("/ai_data/AX615/hy/workspace/TTS_Train/TTS_Data/AISHELL-3-full/"
                "aishell3_16k")
JSONL = os.path.join(AISHELL_ROOT, "aishell3_tts.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(HERE, "eval50"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    items = [json.loads(l) for l in open(JSONL)]
    by_spk = {}
    for d in items:
        by_spk.setdefault(os.path.basename(os.path.dirname(d["audio"])), []).append(d)
    rng = random.Random(7)
    spks = sorted(by_spk)
    rng.shuffle(spks)
    meta = []
    for spk in spks:
        d = by_spk[spk][rng.randrange(len(by_spk[spk]))]
        src = os.path.join(AISHELL_ROOT, d["audio"].replace("./", ""))
        info = sf.info(src)
        dur = info.frames / info.samplerate
        if not (2.5 <= dur <= 8.0):
            continue
        name = f"t{len(meta):03d}.wav"
        w, sr = sf.read(src, dtype="float32")
        sf.write(os.path.join(args.out, name), w, sr)
        meta.append(dict(file=name, src=src, dur=round(dur, 2), text=d["text"],
                         spk=spk))
        if len(meta) >= args.n:
            break
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"),
              ensure_ascii=False, indent=1)
    print("wrote", len(meta), "clips ->", args.out)


if __name__ == "__main__":
    main()
