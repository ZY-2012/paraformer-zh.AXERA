#!/usr/bin/env python3
"""Calibration for the streaming predictor (T=15) and decoder (K=1, fsmn caches)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile

import numpy as np
import onnxruntime as ort
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sdk"))

import frontend as F  # noqa: E402
from asr_ax.stream import pe_online, masks_valid, SCALE  # noqa: E402

CK = "/ai_data/AX615/hy/workspace/TTS_Train/ASR_quant/Checkpoints/paraformer-zh-streaming"
NC = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "stream2", "calib_stream"))
    ap.add_argument("--clips", type=int, default=16)
    args = ap.parse_args()
    sess = {
        "enc": ort.InferenceSession(os.path.join(ROOT, "stream2/state_onnx/encoder_state.onnx"),
                                    providers=["CPUExecutionProvider"]),
        "pred": ort.InferenceSession(os.path.join(ROOT, "stream2/onnx/predictor_T15.onnx"),
                                     providers=["CPUExecutionProvider"]),
        "dec": ort.InferenceSession(os.path.join(ROOT, "stream2/onnx/decoder_T15_K1.onnx"),
                                    providers=["CPUExecutionProvider"]),
    }
    cmvn = F.load_cmvn(os.path.join(CK, "am.mvn"))
    meta = json.load(open(os.path.join(ROOT, "export/eval50/meta.json")))
    pred_dir = os.path.join(args.out, "data", "predictor")
    dec_dir = os.path.join(args.out, "data", "decoder")
    for n in ("enc", "mask"):
        os.makedirs(os.path.join(pred_dir, n), exist_ok=True)
    for n in ["enc", "enc_mask4d", "sem", "tgt_mask3d"] + [f"in_cache_{i}" for i in range(NC)]:
        os.makedirs(os.path.join(dec_dir, n), exist_ok=True)
    n_pred = n_dec = 0
    for ci, md in enumerate(meta[: args.clips]):
        w, sr = sf.read(os.path.join(ROOT, "export/eval50", md["file"]), dtype="float32")
        feat = F.extract(w, cmvn)
        n = len(feat)
        prev = np.zeros((5, 560), np.float32)
        start = 0
        idx = 0
        ec = [np.zeros((1, 4, 20, 128), np.float32) for _ in range(100)]
        dc = [np.zeros((1, 512, 10), np.float32) for _ in range(NC)]
        ch = np.zeros((1, 512), np.float32)
        ca = np.zeros((1,), np.float32)
        chunk = 0
        while True:
            rem = n - idx
            if rem >= 10:
                new = feat[idx:idx + 10]; idx += 10; final = False
            elif rem > 0:
                new = feat[idx:]; idx = n; final = True
            else:
                new = np.zeros((0, 560), np.float32); final = True
            x_new = new * SCALE + pe_online(len(new), start); start += len(new)
            window = np.concatenate([prev, x_new], 0) if len(new) else prev
            valid = len(window); prev = window[-5:].copy()
            speech = np.zeros((1, 15, 560), np.float32); speech[0, :valid] = window
            feed = {"speech": speech}
            for i in range(100):
                feed[f"in_cache_{i}"] = ec[i]
            eo = sess["enc"].run(None, feed)
            enc = eo[0][0]
            ec = [eo[1 + i] for i in range(100)]
            m3, m4 = masks_valid(valid, 15)
            alpha = sess["pred"].run(None, {"enc": enc[None],
                                            "mask": m3[:, :, 0].copy()})[0][0].copy()
            alpha[valid:] = 0.0
            if not final:
                alpha[10:] = 0.0
            if chunk % 3 == 0:
                np.save(os.path.join(pred_dir, "enc", f"{n_pred:05d}.npy"), enc[None])
                np.save(os.path.join(pred_dir, "mask", f"{n_pred:05d}.npy"), m3[:, :, 0].copy())
                n_pred += 1
            chunk += 1
            h = np.concatenate([ch, enc], 0)
            al = np.concatenate([ca, alpha], 0)
            if final:
                h = np.concatenate([h, np.zeros((1, 512), np.float32)], 0)
                al = np.concatenate([al, np.array([0.45], np.float32)], 0)
            integ = 0.0
            frames = np.zeros(512, np.float32)
            sem = []
            for t in range(al.shape[0]):
                at = float(al[t])
                if at + integ < 1.0:
                    integ += at
                    frames += at * h[t]
                else:
                    frames += (1.0 - integ) * h[t]
                    sem.append(frames.copy())
                    integ += at
                    integ -= 1.0
                    frames = integ * h[t]
            ca = np.array([integ], np.float32)
            ch = (frames / integ if integ > 0 else frames)[None, :]
            for s in sem:
                t3 = np.ones((1, 1, 1), np.float32)
                feed = {"enc": enc[None], "enc_mask4d": m4,
                        "sem": s.reshape(1, 1, 512), "tgt_mask3d": t3}
                for i in range(NC):
                    feed[f"in_cache_{i}"] = dc[i]
                if n_dec < 48:
                    np.save(os.path.join(dec_dir, "enc", f"{n_dec:05d}.npy"), enc[None])
                    np.save(os.path.join(dec_dir, "enc_mask4d", f"{n_dec:05d}.npy"), m4)
                    np.save(os.path.join(dec_dir, "sem", f"{n_dec:05d}.npy"), s.reshape(1, 1, 512))
                    np.save(os.path.join(dec_dir, "tgt_mask3d", f"{n_dec:05d}.npy"), t3)
                    for i in range(NC):
                        np.save(os.path.join(dec_dir, f"in_cache_{i}", f"{n_dec:05d}.npy"), dc[i])
                    n_dec += 1
                out = sess["dec"].run(None, feed)
                dc = [out[1 + i] for i in range(NC)]
            if final:
                break
        print("clip", ci, "pred", n_pred, "dec", n_dec)
        if n_pred >= 24 and n_dec >= 48:
            break
    packed = os.path.join(args.out, "packed")
    for group, names in (("predictor", ["enc", "mask"]),
                         ("decoder", ["enc", "enc_mask4d", "sem", "tgt_mask3d"] +
                          [f"in_cache_{i}" for i in range(NC)])):
        outdir = os.path.join(packed, group)
        os.makedirs(outdir, exist_ok=True)
        for n in names:
            files = sorted(f for f in os.listdir(os.path.join(args.out, "data", group, n))
                           if f.endswith(".npy"))
            tar = os.path.join(outdir, n + ".tar.gz")
            with tarfile.open(tar, "w:gz") as tf:
                for f in files:
                    tf.add(os.path.join(args.out, "data", group, n, f), arcname=f)
    print("done: pred", n_pred, "dec", n_dec)


if __name__ == "__main__":
    main()
