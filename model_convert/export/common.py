#!/usr/bin/env python3
"""Paraformer-zh (non-streaming) export/runtime common helpers."""
from __future__ import annotations

import contextlib
import io
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # ASR_quant/paraformer_quant
CKPT = "/ai_data/AX615/hy/workspace/TTS_Train/ASR_quant/Checkpoints/paraformer-zh"
FUNASR = "/ai_data/AX615/hy/workspace/TTS_Train/ASR_quant/FunASR"

ENC_SCALE = 512 ** 0.5
THRESHOLD = 1.0
TAIL_THRESHOLD = 0.45


def load_model(device="cpu", ckpt=None):
    import sys
    if FUNASR not in sys.path:
        sys.path.insert(0, FUNASR)
    from funasr import AutoModel
    with contextlib.redirect_stdout(io.StringIO()):
        m = AutoModel(model=ckpt or CKPT, disable_update=True, device=device, disable_pbar=True)
    m.kwargs["frontend"].dither = 0.0
    m.model.eval()
    return m


class EncWrap(torch.nn.Module):
    """speech[1,T,560] + masks -> encoder_out[1,T,512]

    mask3d: [1,T,1] float 1/0, mask4d: [1,1,1,T] additive (0 / -50)
    """

    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, speech, mask3d, mask4d):
        x = speech * ENC_SCALE
        x = self.enc.embed(x)
        x, _ = self.enc.encoders0(x, (mask3d, mask4d))
        x, _ = self.enc.encoders(x, (mask3d, mask4d))
        return self.enc.after_norm(x)


class PredWrap(torch.nn.Module):
    """encoder_out -> cif alphas[1,T] (post sigmoid / mask)."""

    def __init__(self, pred):
        super().__init__()
        self.pad = pred.pad
        self.conv = pred.cif_conv1d
        self.lin = pred.cif_output

    def forward(self, enc, mask):
        context = enc.transpose(1, 2)
        q = self.pad(context)
        out = torch.relu(self.conv(q)).transpose(1, 2)
        a = torch.sigmoid(self.lin(out))            # [1,T,1]
        a = a * mask[:, :, None]
        return a.squeeze(-1)


class DecWrap(torch.nn.Module):
    """enc + sem -> logits[1,N,vocab]"""

    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, enc, enc_mask4d, sem, tgt_mask3d, tgt_mask4d):
        # decoder only uses the 3d multiplicative tgt mask (fsmn self-attn);
        # tgt_mask4d is accepted for interface symmetry but unused.
        x = sem
        for layer in self.dec.decoders:
            x, _, _, _, _ = layer(x, tgt_mask3d, enc, enc_mask4d)
        if self.dec.decoders2 is not None:
            for layer in self.dec.decoders2:
                x, _, _, _, _ = layer(x, tgt_mask3d, enc, enc_mask4d)
        for layer in self.dec.decoders3:
            x, _, _, _, _ = layer(x, tgt_mask3d, enc, enc_mask4d)
        x = self.dec.after_norm(x)
        return self.dec.output_layer(x)


# ---------------------------------------------------------------- masks
def masks_from_len(n, T):
    m = np.zeros(T, np.float32)
    m[:n] = 1.0
    mask3d = m[:, None][None]                       # [1,T,1]
    mask4d = ((1.0 - m)[None, None, None, :] * -10000.0).astype(np.float32)  # [1,1,1,T]
    return mask3d, mask4d


# ---------------------------------------------------------------- CIF (numpy port of cif_v1)
def cif(hidden, alphas, threshold=THRESHOLD):
    """hidden[T,D] float32, alphas[T] float32 -> frames[round(sum alphas), D]."""
    D = hidden.shape[1]
    prefix = np.cumsum(alphas.astype(np.float64)).astype(np.float32)
    prefix_floor = np.floor(prefix)
    disloc = np.roll(prefix, 1)
    disloc[0] = 0.0
    disloc_floor = np.floor(disloc)
    fire_idxs = (prefix_floor - disloc_floor) > 0
    fires = np.zeros_like(prefix)
    fires[fire_idxs] = 1.0
    fires = fires + prefix - prefix_floor
    n_fire = int(fire_idxs.sum())
    max_label_len = int(np.round(alphas.sum()))
    out = np.zeros((max(0, max_label_len), D), np.float32)
    if n_fire == 0 or max_label_len == 0:
        return out
    prefix_hidden = np.cumsum(alphas[:, None] * hidden, axis=0).astype(np.float32)
    frames = prefix_hidden[fire_idxs]
    shift = np.roll(frames, 1, axis=0)
    shift[0] = 0.0
    remains = fires - np.floor(fires)
    remain_frames = remains[fire_idxs][:, None] * hidden[fire_idxs]
    shift_rem = np.roll(remain_frames, 1, axis=0)
    shift_rem[0] = 0.0
    frames = frames - shift + shift_rem - remain_frames
    k = min(n_fire, max_label_len)
    out[:k] = frames[:k]
    return out


def cif_tokens(alpha, valid_len):
    """Apply tail_threshold then return (sem[1,n,512]-padding-ready, token_num)."""
    a = alpha.copy()
    # tail_process_fn with mask: add tail_threshold at last valid frame
    a[valid_len - 1] += TAIL_THRESHOLD
    token_num = int(np.floor(a.sum()))
    return token_num


def token_text(token_int, tokens, tokenizer_meta=None):
    """FunASR sentence_postprocess equivalent for paraformer-zh char tokens."""
    words = []
    for i in token_int:
        if i in (0, 1, 2):
            continue
        words.append(tokens[i])
    words = [w for w in words if w not in ("<s>", "</s>", "<unk>", "<OOV>")]
    return "".join(words).replace(" ", "")
