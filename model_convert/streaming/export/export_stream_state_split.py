#!/usr/bin/env python3
"""Split the stateful streaming encoder into 5 x 10-layer graphs (20 caches each)."""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C  # noqa: E402
from export_decoder_ln32 import LN32  # noqa: E402

STREAM_CKPT = "/ai_data/AX615/hy/workspace/TTS_Train/ASR_quant/Checkpoints/paraformer-zh-streaming"
T = 15
LOOK = 20
GROUP = 10


class EncGroup(torch.nn.Module):
    def __init__(self, layers, after_norm=None):
        super().__init__()
        self.after_norm = after_norm
        self.layers = torch.nn.ModuleList(layers)
        self.drop = 5
        self.look = LOOK

    def forward(self, x, *caches):
        outs = []
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            residual = x
            xn = layer.norm1(x)
            q_h, k_h, v_h, v = attn.forward_qkv(xn)
            ck, cv = caches[2 * i], caches[2 * i + 1]
            k_all = torch.cat([ck, k_h], dim=2)
            v_all = torch.cat([cv, v_h], dim=2)
            nk = torch.cat([ck, k_h[:, :, : -self.drop, :]], dim=2)[:, :, -self.look :, :]
            nv = torch.cat([cv, v_h[:, :, : -self.drop, :]], dim=2)[:, :, -self.look :, :]
            w = attn.fsmn_block.weight  # [512,1,11]
            Tt = v.size(1)
            xv = v.transpose(1, 2)              # [1,512,T]
            xp = F.pad(xv, (5, 5))
            acc = None
            for k in range(w.size(2)):
                term = xp[:, :, k:k + Tt] * w[:, 0, k].unsqueeze(0).unsqueeze(-1)
                acc = term if acc is None else acc + term
            fsmn = acc.transpose(1, 2) + v
            q_h = q_h * attn.d_k ** (-0.5)
            scores = torch.matmul(q_h, k_all.transpose(-2, -1))
            ctx = torch.matmul(torch.softmax(scores, dim=-1), v_all).permute(0, 2, 1, 3)
            ctx = ctx.reshape(x.size(0), T, -1)
            out = attn.linear_out(ctx) + fsmn
            x = residual + out if layer.in_size == layer.size else out
            residual = x
            x = layer.norm2(x)
            x = layer.feed_forward(x)
            x = residual + x
            outs.extend([nk, nv])
        if self.after_norm is not None:
            x = self.after_norm(x)
        return (x, *outs)


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "stream2", "split_onnx"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    m = C.load_model(ckpt=STREAM_CKPT)
    enc = m.model.encoder
    for layer in list(enc.encoders0) + list(enc.encoders):
        layer.norm1 = LN32(layer.norm1)
        layer.norm2 = LN32(layer.norm2)
    enc.after_norm = LN32(enc.after_norm)
    layers = list(enc.encoders0) + list(enc.encoders)
    groups = [layers[i:i + GROUP] for i in range(0, len(layers), GROUP)]
    print("groups", [len(g) for g in groups])
    import onnxruntime as ort
    x = torch.zeros(1, T, 560)
    caches = [torch.zeros(1, 4, LOOK, 128) for _ in range(2 * len(layers))]
    for gi, g in enumerate(groups):
        w = EncGroup(g, enc.after_norm if gi == len(groups) - 1 else None).eval()
        cin = caches[2 * gi * GROUP: 2 * (gi + 1) * GROUP]
        with torch.no_grad():
            outs = w(x, *cin)
        p = os.path.join(args.out, f"encoder_g{gi}.onnx")
        inames = ["hidden"] + [f"in_cache_{i}" for i in range(2 * GROUP)]
        onames = ["hidden_out"] + [f"out_cache_{i}" for i in range(2 * GROUP)]
        torch.onnx.export(w, (x, *cin), p, opset_version=17, do_constant_folding=True,
                          input_names=inames, output_names=onames,
                          training=torch.onnx.TrainingMode.EVAL, dynamo=False)
        s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        feed = {"hidden": x.numpy()}
        for i, c in enumerate(cin):
            feed[f"in_cache_{i}"] = c.numpy()
        o = s.run(None, feed)
        print(f"g{gi} cos {cos(outs[0].numpy(), o[0]):.6f} size {os.path.getsize(p)/1e6:.1f}MB")
        x = outs[0]
        caches[2 * gi * GROUP: 2 * (gi + 1) * GROUP] = list(outs[1:])
    with torch.no_grad():
        full = EncGroup(layers, enc.after_norm).eval()(torch.zeros(1, T, 560),
                                       *[torch.zeros(1, 4, LOOK, 128) for _ in range(2 * len(layers))])
    print("final split cos", cos(full[0].numpy(), x.numpy()))


if __name__ == "__main__":
    main()
