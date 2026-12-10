#!/usr/bin/env python3
"""Generate Pulsar2/Magnetar build configs for paraformer-zh graphs."""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ONNX = os.path.join(ROOT, "export", "onnx")
CALIB = os.path.join(ROOT, "calib", "packed")


def base(input_name, output_name, shapes, calib, npu="NPU1", out_dtype="FP32",
         method="MinMax"):
    cfg = {
        "input": os.path.join(ONNX, input_name),
        "output_dir": HERE,
        "output_name": output_name,
        "work_dir": os.path.join(HERE, "work", output_name.split(".")[0]),
        "model_type": "ONNX",
        "target_hardware": "AX650",
        "npu_mode": npu,
        "input_shapes": shapes,
        "onnx_opt": {"disable_onnx_optimization": False,
                     "enable_onnxsim": False, "model_check": True},
        "quant": {
            "calibration_method": method,
            "input_configs": [{
                "tensor_name": name,
                "calibration_dataset": os.path.join(CALIB, g, name + ".tar.gz"),
                "calibration_format": "Numpy",
                "calibration_size": 12,
                "calibration_mean": [], "calibration_std": [],
            } for g, name in calib],
            "layer_configs": [{
                "start_tensor_names": ["DEFAULT"],
                "end_tensor_names": ["DEFAULT"],
                "data_type": "U16",
                "weight_data_type": "S8",
                "output_data_type": out_dtype,
            }],
            "highest_mix_precision": False,
            "enable_smooth_quant": True,
            "precision_analysis": False,
        },
        "input_processors": [{"tensor_name": name, "tensor_layout": "NCHW",
                              "src_dtype": "FP32", "src_layout": "NCHW"}
                             for _, name in calib],
        "compiler": {"check": 0},
    }
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--npu", default="NPU1")
    args = ap.parse_args()
    T, N = args.T, args.N

    cfgs = {
        f"encoder_T{T}.json": base(
            f"encoder_T{T}.onnx", f"encoder_T{T}.axmodel",
            f"speech:1x{T}x560;mask3d:1x{T}x1;mask4d:1x1x1x{T}",
            [("encoder", "speech"), ("encoder", "mask3d"), ("encoder", "mask4d")],
            npu=args.npu, out_dtype="FP32"),
        f"predictor_T{T}.json": base(
            f"predictor_T{T}.onnx", f"predictor_T{T}.axmodel",
            f"enc:1x{T}x512;mask:1x{T}",
            [("predictor", "enc"), ("predictor", "mask")],
            npu="NPU1", out_dtype="FP32"),
        f"decoder_T{T}_N{N}.json": base(
            f"decoder_T{T}_N{N}.onnx", f"decoder_T{T}_N{N}.axmodel",
            f"enc:1x{T}x512;enc_mask4d:1x1x1x{T};sem:1x{N}x512;tgt_mask3d:1x{N}x1",
            [("decoder", "enc"), ("decoder", "enc_mask4d"),
             ("decoder", "sem"), ("decoder", "tgt_mask3d")],
            npu=args.npu, out_dtype="FP32", method="MSE"),
    }
    for name, cfg in cfgs.items():
        p = os.path.join(HERE, name)
        json.dump(cfg, open(p, "w"), indent=2)
        print("wrote", p)


if __name__ == "__main__":
    main()
