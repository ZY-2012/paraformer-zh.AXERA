#!/usr/bin/env python3
"""Export the streaming decoder (K=1) with decomposed FP32 LayerNorm.

AxLayerNorm FP32 does not tile on AX650; replacing LayerNorm with primitive ops
(ReduceMean/Sub/Pow/Sqrt/Div/Mul/Add) lets Pulsar2 keep the cache path FP32 while
the FSMN depthwise Conv stays U16.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C  # noqa: E402
from export_stream import DecStream, STREAM_CKPT  # noqa: E402


class LN32(torch.nn.Module):
    def __init__(self, ln):
        super().__init__()
        self.weight = ln.weight
        self.bias = ln.bias
        self.eps = ln.eps

    def forward(self, x):
        m = x.mean(-1, keepdim=True)
        d = x - m
        v = (d * d).mean(-1, keepdim=True)
        return d / torch.sqrt(v + self.eps) * self.weight + self.bias


def main():
    warnings.filterwarnings("ignore")
    out = os.path.join(ROOT, "stream2", "dec32_onnx")
    os.makedirs(out, exist_ok=True)
    m = C.load_model(ckpt=STREAM_CKPT)
    from export_onnx import patch_modules
    patch_modules(m.model)
    dec = m.model.decoder
    for layer in list(dec.decoders) + list(dec.decoders2 or []) + list(dec.decoders3):
        layer.norm1 = LN32(layer.norm1)
        if getattr(layer, "norm2", None) is not None:
            layer.norm2 = LN32(layer.norm2)
        if getattr(layer, "norm3", None) is not None:
            layer.norm3 = LN32(layer.norm3)
        if getattr(layer.feed_forward, "norm", None) is not None:
            layer.feed_forward.norm = LN32(layer.feed_forward.norm)
    dec.after_norm = LN32(dec.after_norm)
    w = DecStream(dec).eval()
    NC = 16
    K = 1
    enc = torch.zeros(1, 15, 512)
    m4 = torch.zeros(1, 1, 1, 15)
    sem = torch.zeros(1, K, 512)
    t3 = torch.ones(1, K, 1)
    caches = [torch.zeros(1, 512, 10) for _ in range(NC)]
    with torch.no_grad():
        outs = w(enc, m4, sem, t3, *caches)
    p = os.path.join(out, "decoder_T15_K1.onnx")
    inames = ["enc", "enc_mask4d", "sem", "tgt_mask3d"] + [f"in_cache_{i}" for i in range(NC)]
    onames = ["logits"] + [f"out_cache_{i}" for i in range(NC)]
    torch.onnx.export(w, (enc, m4, sem, t3, *caches), p, opset_version=17,
                      do_constant_folding=True, input_names=inames, output_names=onames,
                      training=torch.onnx.TrainingMode.EVAL, dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    feed = {"enc": enc.numpy(), "enc_mask4d": m4.numpy(), "sem": sem.numpy(),
            "tgt_mask3d": t3.numpy()}
    for i in range(NC):
        feed[f"in_cache_{i}"] = caches[i].numpy()
    o = s.run(None, feed)
    def cos(a, b):
        a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))
    print("logits cos", cos(outs[0].numpy(), o[0]), "cache0 cos", cos(outs[1].numpy(), o[1]),
          os.path.getsize(p) / 1e6, "MB")


if __name__ == "__main__":
    main()
