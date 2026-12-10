"""axengine session wrapper (AX650 board) with onnxruntime fallback for PC checks."""
from __future__ import annotations

import os

import numpy as np


class Engine:
    def __init__(self, path: str):
        self.path = path
        ext = os.path.splitext(path)[1].lower()
        if ext == ".onnx":
            import onnxruntime as ort
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self.backend = "onnx"
        else:
            import axengine as axe
            # AX8860 images may also expose AXCLRT; always prefer the SoC NPU.
            # Do not silently fall back to AXCLRT (it would fail on a SoC-only board).
            self.sess = axe.InferenceSession(path, providers=["AxEngineExecutionProvider"])
            self.backend = "ax"
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def run_named(self, feed: dict) -> dict:
        outs = self.run(feed)
        return {n: o for n, o in zip(self.output_names, outs)}

    def run(self, feed: dict) -> list:
        for k, v in list(feed.items()):
            if not isinstance(v, np.ndarray):
                feed[k] = np.asarray(v, np.float32)
            elif v.dtype != np.float32:
                feed[k] = v.astype(np.float32)
        return self.sess.run(None, feed)
