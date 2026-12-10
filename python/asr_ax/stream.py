"""True chunk-state streaming inference for paraformer-zh-streaming.

Encoder: 15-frame window (5 lookahead + 10 new), PE added on host, stateless graph.
Predictor: alpha[15]; CIF state carried on host (integrate + partial frame).
Decoder: one token at a time (K=1) with 16 FSMN caches carried across chunks/tokens.
"""
from __future__ import annotations

import json
import time

import numpy as np

from .engine import Engine
from .frontend import extract, load_cmvn
from .textproc import ids_to_text

T = 15
K = 1
NC = 16
SHIFT = 6
LOOKAHEAD = 5
CHUNK = 10
SCALE = 512 ** 0.5


def pe_online(n: int, start: int, depth: int = 560) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, depth), np.float32)
    positions = np.arange(1 + start, 1 + start + n, dtype=np.float32)
    log_inc = np.log(10000.0) / (depth / 2 - 1)
    inv = np.exp(np.arange(depth // 2, dtype=np.float32) * (-log_inc))
    scaled = positions[:, None] * inv[None, :]
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32)


def masks_valid(valid: int, T_: int):
    m3 = np.zeros((1, T_, 1), np.float32)
    m3[0, :valid, 0] = 1.0
    m4 = ((1.0 - m3[:, :, 0])[:, None, None, :] * -10000.0).astype(np.float32)
    return m3, m4


class StreamingAsr:
    def __init__(self, model_dir: str, tokens: str | None = None,
                 cmvn: str | None = None, assets_dir: str | None = None):
        self.dir = model_dir
        import os
        self.encs = []
        for g in range(16):
            for ext in ("axmodel", "onnx"):
                f = f"{model_dir}/encoder_g{g}.{ext}"
                if os.path.exists(f):
                    self.encs.append(Engine(f))
                    break
            else:
                break
        enc_state = f"{model_dir}/encoder_state.axmodel"
        if not os.path.exists(enc_state):
            enc_state = f"{model_dir}/encoder_state.onnx"
        if self.encs:
            self.stateful = True
            self.enc = None
        elif os.path.exists(enc_state):
            self.stateful = True
            self.enc = Engine(enc_state)
        else:
            self.stateful = False
            self.enc = Engine(f"{model_dir}/encoder_T{T}.axmodel" if not
                              os.path.exists(f"{model_dir}/encoder_T{T}.onnx")
                              else f"{model_dir}/encoder_T{T}.onnx")
        self.pred = None
        self.dec = Engine(f"{model_dir}/decoder_T{T}_K{K}.axmodel" if not
                          os.path.exists(f"{model_dir}/decoder_T{T}_K{K}.onnx")
                          else f"{model_dir}/decoder_T{T}_K{K}.onnx")
        assets = assets_dir
        if assets is None:
            import os
            for cand in (f"{model_dir}/assets", f"{model_dir}/../assets"):
                if os.path.isdir(cand):
                    assets = cand
                    break
        assets = assets or f"{model_dir}/assets"
        self.tokens = json.load(open(tokens or f"{assets}/tokens.json"))
        self.cmvn = load_cmvn(cmvn or f"{assets}/am.mvn")
        self.pred_w = None
        import os as _os
        pw = f"{assets}/predictor.npz"
        if _os.path.exists(pw):
            z = np.load(pw)
            self.pred_w = (z["conv_w"], z["conv_b"], z["lin_w"], z["lin_b"])
        if self.pred_w is None:
            self.pred = Engine(f"{model_dir}/predictor_T{T}.axmodel" if not
                               _os.path.exists(f"{model_dir}/predictor_T{T}.onnx")
                               else f"{model_dir}/predictor_T{T}.onnx")

    def transcribe(self, wav: np.ndarray, sr: int = 16000, on_token=None,
                   on_text=None, collect_calib=None):
        assert sr == 16000
        t0 = time.perf_counter()
        feat = extract(np.asarray(wav, np.float32), self.cmvn)
        n_frames = int(feat.shape[0])
        if n_frames == 0:
            return "", [], {"total": 0.0}
        prev = np.zeros((LOOKAHEAD, 560), np.float32)  # lookahead frames (scaled+PE)
        start = 0
        caches = [np.zeros((1, 512, 10), np.float32) for _ in range(NC)]
        if self.encs:
            ecaches = [[np.zeros((1, 4, 20, 128), np.float32) for _ in range(20)]
                       for _ in self.encs]
        elif self.stateful:
            ecaches = [np.zeros((1, 4, 20, 128), np.float32) for _ in range(100)]
        else:
            ecaches = None
        cif_hidden = np.zeros((1, 512), np.float32)
        cif_alphas = np.zeros((1,), np.float32)
        tokens: list[int] = []
        idx = 0
        first_token_t = None
        timings = {"encoder": 0.0, "predictor": 0.0, "decoder": 0.0, "cif": 0.0}
        while True:
            rem = n_frames - idx
            if rem >= CHUNK:
                new = feat[idx:idx + CHUNK]
                idx += CHUNK
                final = False
            elif rem > 0:
                new = feat[idx:]
                idx = n_frames
                final = True
            else:
                new = np.zeros((0, 560), np.float32)
                final = True
            x_new = new * SCALE + pe_online(len(new), start)
            start += len(new)
            window = np.concatenate([prev, x_new], axis=0) if len(new) else prev
            valid = int(window.shape[0])
            prev = window[-LOOKAHEAD:].copy()
            speech = np.zeros((1, T, 560), np.float32)
            speech[0, :valid] = window
            m3, m4 = masks_valid(valid, T)
            ta = time.perf_counter()
            if self.encs:
                x = speech
                for gi, eng in enumerate(self.encs):
                    feed = {"hidden": x}
                    for i, c in enumerate(ecaches[gi]):
                        feed[f"in_cache_{i}"] = c
                    eo = eng.run_named(feed)
                    x = eo["hidden_out"]
                    ecaches[gi] = [eo[f"out_cache_{i}"] for i in range(20)]
                enc = x[0]
            elif self.stateful:
                feed = {"speech": speech}
                for i, c in enumerate(ecaches):
                    feed[f"in_cache_{i}"] = c
                eo = self.enc.run_named(feed)
                enc = eo["enc"][0]
                ecaches = [eo[f"out_cache_{i}"] for i in range(100)]
            else:
                enc = self.enc.run({"speech": speech, "mask3d": m3, "mask4d": m4})[0][0]
            tb = time.perf_counter()
            if self.pred_w is not None:
                cw, cb, lw, lb = self.pred_w
                x = enc[:valid]
                xp = np.pad(x, ((1, 1), (0, 0)))
                y = np.zeros((valid, cw.shape[0]), np.float32)
                for k in range(cw.shape[2]):
                    y += xp[k:k + valid] @ cw[:, :, k].T
                y += cb
                y = np.maximum(y, 0.0)
                a = y @ lw[0] + lb[0]
                a = 1.0 / (1.0 + np.exp(-a))
                alpha = np.zeros(T, np.float32)
                alpha[:valid] = a
            else:
                alpha = self.pred.run_named({"enc": enc[None],
                                             "mask": m3[:, :, 0].copy()})["alpha"][0]
            alpha = alpha.copy()
            alpha[valid:] = 0.0
            tc = time.perf_counter()
            if not final:
                alpha[CHUNK:] = 0.0
            h = np.concatenate([cif_hidden, enc], axis=0)          # (1+15,512)
            al = np.concatenate([cif_alphas, alpha], axis=0)      # (1+15,)
            if final:
                h = np.concatenate([h, np.zeros((1, 512), np.float32)], axis=0)
                al = np.concatenate([al, np.array([0.45], np.float32)], axis=0)
            integrate = 0.0
            frames = np.zeros(512, np.float32)
            sem = []
            for t in range(al.shape[0]):
                a_t = float(al[t])
                if a_t + integrate < 1.0:
                    integrate += a_t
                    frames += a_t * h[t]
                else:
                    frames += (1.0 - integrate) * h[t]
                    sem.append(frames.copy())
                    integrate += a_t
                    integrate -= 1.0
                    frames = integrate * h[t]
            cif_alphas = np.array([integrate], np.float32)
            cif_hidden = (frames / integrate if integrate > 0 else frames)[None, :]
            td = time.perf_counter()
            for s in sem:
                out = self.dec.run_named({
                    "enc": enc[None], "enc_mask4d": m4,
                    "sem": s.reshape(1, 1, 512),
                    "tgt_mask3d": np.ones((1, 1, 1), np.float32),
                    **{f"in_cache_{i}": caches[i] for i in range(NC)},
                })
                logits = out["logits"]
                caches = [out[f"out_cache_{i}"] for i in range(NC)]
                tok = int(np.argmax(logits[0, 0]))
                if first_token_t is None:
                    first_token_t = time.perf_counter() - t0
                tokens.append(tok)
                if on_token:
                    on_token(tok, s)
            te = time.perf_counter()
            timings["encoder"] += tb - ta
            timings["predictor"] += tc - tb
            timings["cif"] += td - tc
            timings["decoder"] += te - td
            if on_text is not None and len(tokens) > 0:
                on_text(ids_to_text(tokens, self.tokens), idx * 0.06)
            if final:
                break
        text = ids_to_text(tokens, self.tokens)
        timings["total"] = time.perf_counter() - t0
        timings["n_frames"] = n_frames
        timings["tokens"] = len(tokens)
        timings["first_token"] = first_token_t if first_token_t is not None else timings["total"]
        return text, tokens, timings

    def close(self):
        self.encs = []
        self.enc = self.pred = self.dec = None
        import gc
        gc.collect()
