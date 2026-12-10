#!/usr/bin/env python3
"""Build real-speech calibration sets (npy + tar.gz) and eval wavs for paraformer-zh."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tarfile

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import common as C          # noqa: E402
import frontend as F        # noqa: E402
from export_onnx import patch_modules  # noqa: E402

AISHELL_JSONL = ("/ai_data/AX615/hy/workspace/TTS_Train/TTS_Data/AISHELL-3-full/"
                 "aishell3_16k/aishell3_tts.jsonl")
AISHELL_ROOT = ("/ai_data/AX615/hy/workspace/TTS_Train/TTS_Data/AISHELL-3-full/"
                "aishell3_16k")

# target durations (s) for calibration utterances
CALIB_DURS = [2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 9.0, 10.5, 12.0, 13.5, 15.0, 17.0]


def read_wav(p, sr=16000):
    w, s = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    assert s == sr, (p, s)
    return w


def collect_items():
    items = []
    with open(AISHELL_JSONL) as f:
        for line in f:
            d = json.loads(line)
            items.append((os.path.join(AISHELL_ROOT, d["audio"].replace("./", "")),
                          d["text"]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--ncalib", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(ROOT, "calib"))
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    T, N = args.T, args.N
    rng = random.Random(2026)

    items = collect_items()
    by_spk = {}
    for p, t in items:
        spk = os.path.basename(os.path.dirname(p))
        by_spk.setdefault(spk, []).append((p, t))
    spks = sorted(by_spk)
    rng.shuffle(spks)

    # ---------------- calibration utterances (concatenate short clips) ------
    calib_wavs = []
    for i in range(args.ncalib):
        dur = CALIB_DURS[i % len(CALIB_DURS)]
        spk = spks[i % len(spks)]
        pool = by_spk[spk]
        rng.shuffle(pool)
        chunks, total = [], 0.0
        for p, _ in pool:
            w = read_wav(p)
            chunks.append(w)
            total += len(w) / 16000
            if total >= dur:
                break
        w = np.concatenate(chunks)[: int(dur * 16000)]
        calib_wavs.append(w)

    ckpt = args.ckpt or C.CKPT
    m = C.load_model(ckpt=ckpt)
    patch_modules(m.model)
    enc_m, pred_m, dec_m = m.model.encoder, m.model.predictor, m.model.decoder
    ew, pw, dw = C.EncWrap(enc_m), C.PredWrap(pred_m), C.DecWrap(dec_m)
    cmvn = F.load_cmvn(os.path.join(ckpt, "am.mvn"))

    data = os.path.join(args.out, "data")
    groups = {"encoder": ["speech", "mask3d", "mask4d"],
              "predictor": ["enc", "mask"],
              "decoder": ["enc", "enc_mask4d", "sem", "tgt_mask3d"]}
    for g, names in groups.items():
        for n in names:
            os.makedirs(os.path.join(data, g, n), exist_ok=True)

    stats = []
    for k, w in enumerate(calib_wavs):
        feat = F.extract(w, cmvn)
        fb, nvalid = F.pad_feats(feat, T)
        m3, m4 = C.masks_from_len(nvalid, T)
        with torch.inference_mode():
            e = ew(torch.from_numpy(fb), torch.from_numpy(m3), torch.from_numpy(m4)).numpy()
            a = pw(torch.from_numpy(e), torch.from_numpy(m3[:, :, 0].copy())).numpy()
            tn = C.cif_tokens(a[0], max(1, nvalid))
            sem = C.cif(e[0], np.clip(a[0], 0, None).astype(np.float32))[:tn]
        semp = np.zeros((1, N, 512), np.float32)
        semp[0, :len(sem)] = sem
        t3 = np.zeros((1, N, 1), np.float32)
        t3[0, :max(1, tn)] = 1.0
        np.save(os.path.join(data, "encoder", "speech", f"{k:05d}.npy"), fb)
        np.save(os.path.join(data, "encoder", "mask3d", f"{k:05d}.npy"), m3)
        np.save(os.path.join(data, "encoder", "mask4d", f"{k:05d}.npy"), m4)
        np.save(os.path.join(data, "predictor", "enc", f"{k:05d}.npy"), e)
        np.save(os.path.join(data, "predictor", "mask", f"{k:05d}.npy"), m3[:, :, 0].copy())
        np.save(os.path.join(data, "decoder", "enc", f"{k:05d}.npy"), e)
        np.save(os.path.join(data, "decoder", "enc_mask4d", f"{k:05d}.npy"), m4)
        np.save(os.path.join(data, "decoder", "sem", f"{k:05d}.npy"), semp)
        np.save(os.path.join(data, "decoder", "tgt_mask3d", f"{k:05d}.npy"), t3)
        stats.append(dict(k=k, dur=round(len(w) / 16000, 2), frames=int(feat.shape[0]),
                          nvalid=nvalid, token_num=tn))
        print(f"calib {k:02d} dur={len(w)/16000:.1f}s frames={feat.shape[0]} valid={nvalid} tokens={tn}")

    packed = os.path.join(args.out, "packed")
    for g, names in groups.items():
        os.makedirs(os.path.join(packed, g), exist_ok=True)
        for n in names:
            d = os.path.join(data, g, n)
            files = sorted(f for f in os.listdir(d) if f.endswith(".npy"))
            tar = os.path.join(packed, g, n + ".tar.gz")
            with tarfile.open(tar, "w:gz") as tf:
                for f in files:
                    tf.add(os.path.join(d, f), arcname=f)
            print(f"packed {g}/{n}: {len(files)} -> {os.path.getsize(tar)/1e6:.1f}MB")

    # ---------------- eval wavs (single clips, with transcript) ------------
    evdir = os.path.join(ROOT, "export", "eval_wavs")
    os.makedirs(evdir, exist_ok=True)
    evals = [os.path.join(C.CKPT, "example/asr_example.wav")]
    for i, spk in enumerate(spks[:16]):
        p, t = by_spk[spk][0]
        w = read_wav(p)
        if not (3.0 <= len(w) / 16000 <= 9.0):
            continue
        evals.append(p)
        if len(evals) >= 13:
            break
    p2t = {}
    for pd in map(json.loads, open(AISHELL_JSONL)):
        p2t[os.path.join(AISHELL_ROOT, pd["audio"].replace("./", ""))] = pd["text"]
    meta = []
    for i, p in enumerate(evals):
        w = read_wav(p)
        name = f"eval{i:02d}.wav"
        sf.write(os.path.join(evdir, name), w, 16000)
        text = p2t.get(p, "")
        meta.append(dict(file=name, src=p, dur=round(len(w) / 16000, 2), text=text))
        print("eval", name, meta[-1]["dur"], text[:30])
    json.dump(meta, open(os.path.join(evdir, "meta.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(stats, open(os.path.join(args.out, "calib_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
