#!/usr/bin/env python3
"""FP32 torch pipeline transcription (reference for board comparisons)."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sdk"))

import common as C          # noqa: E402
import frontend as F        # noqa: E402
from export_onnx import patch_modules  # noqa: E402
from asr_ax import cif as cifmod        # noqa: E402
from asr_ax.textproc import ids_to_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--N", type=int, default=256)
    args = ap.parse_args()
    m = C.load_model()
    patch_modules(m.model)
    ew, pw, dw = C.EncWrap(m.model.encoder), C.PredWrap(m.model.predictor), C.DecWrap(m.model.decoder)
    cmvn = F.load_cmvn(os.path.join(C.CKPT, "am.mvn"))
    tok = json.load(open(os.path.join(ROOT, "sdk", "models", "assets", "tokens.json")))
    for p in args.wavs:
        w, sr = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        if sr != 16000:
            import librosa
            w = librosa.resample(w.astype(np.float32), orig_sr=sr, target_sr=16000)
            sr = 16000
        feat = F.extract(w, cmvn)
        fb, n = F.pad_feats(feat, args.T)
        assert n <= args.T, f"{p}: {n} > T"
        m3, m4 = C.masks_from_len(n, args.T)
        with torch.inference_mode():
            e = ew(torch.from_numpy(fb), torch.from_numpy(m3), torch.from_numpy(m4)).numpy()
            a = pw(torch.from_numpy(e), torch.from_numpy(m3[:, :, 0].copy())).numpy()[0]
            tn = C.cif_tokens(a, n)
            sem = C.cif(e[0], np.clip(a, 0, None).astype(np.float32))[:tn]
            semp = np.zeros((1, args.N, 512), np.float32)
            semp[0, :tn] = sem
            t3 = np.zeros((1, args.N, 1), np.float32)
            t3[0, :max(1, tn)] = 1.0
            lg = dw(torch.from_numpy(e), torch.from_numpy(m4), torch.from_numpy(semp),
                    torch.from_numpy(t3), None).numpy()
        ids = lg[0, :tn].argmax(-1).tolist()
        print(f"{os.path.basename(p)}  n={n} tokens={tn}\n  {ids_to_text(ids, tok)}")


if __name__ == "__main__":
    main()
