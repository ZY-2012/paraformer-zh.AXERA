#!/usr/bin/env python3
"""Kaldi fbank + LFR(7,6) + CMVN frontend, numpy only (same code runs on board).

Must stay numerically identical to FunASR WavFrontend with dither=0.
"""
from __future__ import annotations

import numpy as np

try:  # board + host both have kaldi-native-fbank
    import kaldi_native_fbank as knf
except Exception as e:  # pragma: no cover
    knf = None
    _KNF_ERR = e


def _fbank_one(wav: np.ndarray, sample_frequency: float = 16000.0,
               num_mel_bins: int = 80, frame_length: float = 25.0,
               frame_shift: float = 10.0, dither: float = 0.0,
               window_type: str = "hamming", snip_edges: bool = True) -> np.ndarray:
    if knf is None:
        raise ImportError("kaldi_native_fbank is required") from _KNF_ERR
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = float(sample_frequency)
    opts.frame_opts.frame_length_ms = float(frame_length)
    opts.frame_opts.frame_shift_ms = float(frame_shift)
    opts.frame_opts.dither = float(dither)
    opts.frame_opts.snip_edges = bool(snip_edges)
    opts.frame_opts.window_type = str(window_type)
    opts.frame_opts.preemph_coeff = 0.97
    opts.frame_opts.remove_dc_offset = True
    opts.frame_opts.round_to_power_of_two = True
    opts.mel_opts.num_bins = int(num_mel_bins)
    opts.mel_opts.low_freq = 20.0
    opts.mel_opts.high_freq = 0.0
    opts.energy_floor = 0.0
    opts.raw_energy = True
    opts.use_energy = False
    opts.use_log_fbank = True
    opts.use_power = True
    opts.htk_compat = False
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(int(sample_frequency), np.asarray(wav, np.float32).reshape(-1))
    fb.input_finished()
    n = fb.num_frames_ready
    if n == 0:
        return np.zeros((0, num_mel_bins), np.float32)
    return np.stack([fb.get_frame(i) for i in range(n)]).astype(np.float32)


def apply_lfr(inputs: np.ndarray, lfr_m: int = 7, lfr_n: int = 6) -> np.ndarray:
    """Exact port of funasr WavFrontend.apply_lfr."""
    if lfr_m == 1 and lfr_n == 1:
        return inputs.astype(np.float32)
    T0 = inputs.shape[0]
    T_lfr = int(np.ceil(T0 / lfr_n))
    left_padding = np.repeat(inputs[0][None, :], (lfr_m - 1) // 2, axis=0)
    inputs = np.vstack((left_padding, inputs))
    T = T0 + (lfr_m - 1) // 2
    last_idx = (T - lfr_m) // lfr_n + 1
    num_padding = lfr_m - (T - last_idx * lfr_n)
    if num_padding > 0:
        num_padding = (2 * lfr_m - 2 * T + (T_lfr - 1 + last_idx) * lfr_n) / 2 * (T_lfr - last_idx)
        inputs = np.vstack([inputs] + [inputs[-1:]] * int(num_padding))
    stride = inputs.strides[0]
    out = np.lib.stride_tricks.as_strided(
        inputs, shape=(T_lfr, lfr_m * inputs.shape[1]),
        strides=(lfr_n * stride, inputs.itemsize), writeable=False)
    return np.array(out, dtype=np.float32)


def load_cmvn(cmvn_file: str):
    with open(cmvn_file, "r", encoding="utf-8") as f:
        lines = [line for line in f.readlines() if line.split()]
    means_list, vars_list = [], []
    for i, line in enumerate(lines):
        item = line.split()
        if item[0] == "<AddShift>":
            nxt = lines[i + 1].split() if i + 1 < len(lines) else []
            if nxt and nxt[0] == "<LearnRateCoef>":
                means_list = nxt[3:(len(nxt) - 1)]
        elif item[0] == "<Rescale>":
            nxt = lines[i + 1].split() if i + 1 < len(lines) else []
            if nxt and nxt[0] == "<LearnRateCoef>":
                vars_list = nxt[3:(len(nxt) - 1)]
    if not means_list or not vars_list:
        raise ValueError(f"No CMVN stats in {cmvn_file}")
    return np.array(means_list, np.float32), np.array(vars_list, np.float32)


def extract(wav: np.ndarray, cmvn, lfr_m: int = 7, lfr_n: int = 6,
            fs: int = 16000, dither: float = 0.0) -> np.ndarray:
    """wav float [-1,1] mono 16k -> [T_lfr, 560] float32"""
    wav = np.asarray(wav, np.float32).reshape(-1)
    frame_length = min(25.0, len(wav) / fs * 1000.0)
    fb = _fbank_one(wav * (1 << 15), sample_frequency=fs, num_mel_bins=80,
                    frame_length=frame_length, frame_shift=10.0, dither=dither,
                    window_type="hamming", snip_edges=True)
    feat = apply_lfr(fb, lfr_m, lfr_n)
    means, vars_ = cmvn
    feat = (feat + means[None, :feat.shape[1]]) * vars_[None, :feat.shape[1]]
    return feat.astype(np.float32)


def pad_feats(feat: np.ndarray, T: int):
    """Pad/truncate features to T frames, return (padded[1,T,560], valid_len)."""
    n = int(feat.shape[0])
    n_used = min(n, T)
    out = np.zeros((1, T, feat.shape[1]), np.float32)
    out[0, :n_used] = feat[:n_used]
    return out, n_used
