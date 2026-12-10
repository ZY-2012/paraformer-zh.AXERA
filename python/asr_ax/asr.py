"""Paraformer-zh non-streaming inference on AX650 (encoder / predictor / decoder axmodels)."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import cif as cifmod
from .engine import Engine
from .frontend import extract, load_cmvn, pad_feats
from .textproc import ids_to_text


def masks_from_len(n, T):
    m = np.zeros(T, np.float32)
    m[:n] = 1.0
    mask3d = m[:, None][None]
    mask4d = ((1.0 - m)[None, None, None, :] * -10000.0).astype(np.float32)
    return mask3d, mask4d


class ParaformerAx:
    def __init__(self, model_dir: str, T: int = 300, N: int = 256,
                 tokens: str | None = None, cmvn: str | None = None,
                 assets_dir: str | None = None):
        self.T, self.N = int(T), int(N)
        self.dir = model_dir
        self.enc = Engine(os.path.join(model_dir, f"encoder_T{T}.axmodel"))
        self.pred = Engine(os.path.join(model_dir, f"predictor_T{T}.axmodel"))
        self.dec = Engine(os.path.join(model_dir, f"decoder_T{T}_N{N}.axmodel"))
        assets = assets_dir
        if assets is None:
            for cand in (os.path.join(model_dir, "assets"),
                         os.path.join(os.path.dirname(os.path.normpath(model_dir)), "assets"),
                         os.path.join(os.path.dirname(model_dir), "assets")):
                if os.path.isdir(cand):
                    assets = cand
                    break
        assets = assets or os.path.join(model_dir, "assets")
        self.tokens = json.load(open(tokens or os.path.join(assets, "tokens.json")))
        self.cmvn = load_cmvn(cmvn or os.path.join(assets, "am.mvn"))

    def transcribe_stream(self, wav: np.ndarray, sr: int = 16000, step_ms: int = 600,
                          on_partial=None):
        """Incremental (sliding-prefix) decoding over growing audio.

        Yields the full hypothesis after each step (and once more for the final audio);
        the final hypothesis equals transcribe(wav). Suitable for streaming UIs where
        the text is replaced in place.
        """
        wav = np.asarray(wav, np.float32)
        total = len(wav)
        step = max(1, int(16000 * step_ms / 1000))
        t_start = time.perf_counter()
        first = None
        n = 0
        for end in range(step, total, step):
            text, ids, tim = self.transcribe(wav[:end], sr)
            n += 1
            if first is None:
                first = time.perf_counter() - t_start
            if on_partial:
                on_partial(text, end / 16000.0)
            yield text, end / 16000.0
        text, ids, tim = self.transcribe(wav, sr)
        n += 1
        if first is None:
            first = time.perf_counter() - t_start
        if on_partial:
            on_partial(text, total / 16000.0)
        yield text, total / 16000.0

    def close(self):
        """Release engine sessions early (AX8860 engine 3.0 can crash on teardown)."""
        self.enc = self.pred = self.dec = None
        import gc
        gc.collect()

    def features(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        if sr != 16000:
            raise ValueError(f"expect 16k wav, got {sr}")
        return extract(np.asarray(wav, np.float32), self.cmvn)

    def transcribe(self, wav: np.ndarray, sr: int = 16000, dump: str | None = None):
        t0 = time.perf_counter()
        feat = self.features(wav, sr)
        n_total = int(feat.shape[0])
        if n_total == 0:
            return "", np.zeros((0,), np.int32), {"feat": 0.0, "encoder": 0.0,
                "predictor": 0.0, "cif": 0.0, "decoder": 0.0, "decode": 0.0,
                "total": time.perf_counter() - t0, "n_frames": 0, "token_num": 0}
        if n_total > self.T:
            raise ValueError(f"audio too long: {n_total} lfr frames > T={self.T} "
                             f"({self.T*0.06:.1f}s)")
        fb, n = pad_feats(feat, self.T)
        m3, m4 = masks_from_len(n, self.T)
        t1 = time.perf_counter()
        enc = self.enc.run({"speech": fb, "mask3d": m3, "mask4d": m4})[0]
        t2 = time.perf_counter()
        alpha = self.pred.run({"enc": enc, "mask": m3[:, :, 0].copy()})[0][0]
        t3 = time.perf_counter()
        tn = min(cifmod.token_num_with_tail(alpha, n), self.N)
        sem = cifmod.cif(enc[0], np.clip(alpha, 0, None).astype(np.float32))[:tn]
        sem_pad = np.zeros((1, self.N, 512), np.float32)
        sem_pad[0, :tn] = sem
        t3d = np.zeros((1, self.N, 1), np.float32)
        t3d[0, :max(1, tn)] = 1.0
        t4 = time.perf_counter()
        logits = self.dec.run({"enc": enc, "enc_mask4d": m4, "sem": sem_pad,
                               "tgt_mask3d": t3d})[0]
        t5 = time.perf_counter()
        ids = logits[0, :tn].argmax(-1).astype(np.int32)
        text = ids_to_text(ids.tolist(), self.tokens)
        t6 = time.perf_counter()
        tim = {"feat": t1 - t0, "encoder": t2 - t1, "predictor": t3 - t2,
               "cif": t4 - t3, "decoder": t5 - t4, "decode": t6 - t5,
               "total": t6 - t0, "n_frames": n, "token_num": tn}
        if dump:
            np.savez(dump, enc=enc, alpha=alpha, logits=logits, ids=ids,
                     token_num=np.array([tn]), n_frames=np.array([n]),
                     feat=feat, T=np.array([self.T]), N=np.array([self.N]))
        return text, ids, tim
