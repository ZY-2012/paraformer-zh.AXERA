#!/usr/bin/env python3
"""Dump fp32 torch reference tensors for every eval wav (matches board dump keys)."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import common as C          # noqa: E402
import frontend as F        # noqa: E402
from export_onnx import patch_modules  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--eval-dir", default=os.path.join(HERE, "eval_wavs"))
    ap.add_argument("--out", default=os.path.join(HERE, "ref_npz"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = C.load_model()
    patch_modules(m.model)
    ew = C.EncWrap(m.model.encoder)
    pw = C.PredWrap(m.model.predictor)
    dw = C.DecWrap(m.model.decoder)
    cmvn = F.load_cmvn(os.path.join(C.CKPT, "am.mvn"))
    meta = json.load(open(os.path.join(args.eval_dir, "meta.json")))
    import soundfile as sf

    for i, md in enumerate(meta):
        w, sr = sf.read(os.path.join(args.eval_dir, md["file"]), dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        feat = F.extract(w, cmvn)
        fb, n = F.pad_feats(feat, args.T)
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
            logits = dw(torch.from_numpy(e), torch.from_numpy(m4), torch.from_numpy(semp),
                        torch.from_numpy(t3), None).numpy()
        ids = logits[0, :tn].argmax(-1).astype(np.int32)
        np.savez(os.path.join(args.out, f"{i:02d}.npz"), enc=e, alpha=a, logits=logits,
                 ids=ids, token_num=np.array([tn]), n_frames=np.array([n]), feat=feat,
                 sem=semp, tgt3d=t3, T=np.array([args.T]), N=np.array([args.N]))
        print(i, md["file"], "n", n, "tokens", tn)


if __name__ == "__main__":
    main()
