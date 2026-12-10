#!/usr/bin/env python3
"""Per-group calibration for the split stateful streaming encoder."""
from __future__ import annotations

import argparse
import os
import sys
import tarfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C  # noqa: E402
from export_stream_state_split import EncGroup, STREAM_CKPT, T, LOOK, GROUP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "stream2", "calib_state", "data", "encoder"))
    ap.add_argument("--out", default=os.path.join(ROOT, "stream2", "calib_split"))
    args = ap.parse_args()
    m = C.load_model(ckpt=STREAM_CKPT)
    enc = m.model.encoder
    layers = list(enc.encoders0) + list(enc.encoders)
    groups = [EncGroup(layers[i:i + GROUP],
                       enc.after_norm if i + GROUP >= len(layers) else None).eval()
              for i in range(0, len(layers), GROUP)]
    files = sorted(f for f in os.listdir(os.path.join(args.src, "speech")) if f.endswith(".npy"))
    data = os.path.join(args.out, "data")
    for g in range(len(groups)):
        names = ["hidden"] + [f"in_cache_{i}" for i in range(2 * GROUP)]
        for n in names:
            os.makedirs(os.path.join(data, f"g{g}", n), exist_ok=True)
    for k, f in enumerate(files):
        speech = np.load(os.path.join(args.src, "speech", f))
        caches = [torch.from_numpy(np.load(os.path.join(args.src, f"in_cache_{i}", f)))
                  for i in range(100)]
        x = torch.from_numpy(speech)
        for g, w in enumerate(groups):
            cin = caches[2 * g * GROUP: 2 * (g + 1) * GROUP]
            d = os.path.join(data, f"g{g}")
            np.save(os.path.join(d, "hidden", f"{k:05d}.npy"), x.numpy())
            for i, c in enumerate(cin):
                np.save(os.path.join(d, f"in_cache_{i}", f"{k:05d}.npy"), c.numpy())
            with torch.no_grad():
                outs = w(x, *cin)
            x = outs[0]
        print("sample", k)
    packed = os.path.join(args.out, "packed")
    for g in range(len(groups)):
        outdir = os.path.join(packed, f"g{g}")
        os.makedirs(outdir, exist_ok=True)
        names = ["hidden"] + [f"in_cache_{i}" for i in range(2 * GROUP)]
        for n in names:
            dd = os.path.join(data, f"g{g}", n)
            fs = sorted(x for x in os.listdir(dd) if x.endswith(".npy"))
            with tarfile.open(os.path.join(outdir, n + ".tar.gz"), "w:gz") as tf:
                for x in fs:
                    tf.add(os.path.join(dd, x), arcname=x)
    print("done", len(files))


if __name__ == "__main__":
    main()
