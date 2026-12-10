"""Numpy port of FunASR CIF (cif_v1) + tail handling for paraformer-zh."""
from __future__ import annotations

import numpy as np

THRESHOLD = 1.0
TAIL_THRESHOLD = 0.45


def cif(hidden: np.ndarray, alphas: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """hidden[T,D] float32, alphas[T] float32 -> frames[round(sum alphas), D]."""
    D = hidden.shape[1]
    prefix = np.cumsum(alphas.astype(np.float64)).astype(np.float32)
    prefix_floor = np.floor(prefix)
    disloc = np.roll(prefix, 1)
    disloc[0] = 0.0
    fire_idxs = (prefix_floor - np.floor(disloc)) > 0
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


def token_num_with_tail(alpha: np.ndarray, valid_len: int) -> int:
    """Add tail_threshold at the last valid frame (tail_mask=True) then floor(sum)."""
    a = alpha.astype(np.float32).copy()
    a[max(0, valid_len - 1)] += TAIL_THRESHOLD
    return int(np.floor(a.sum()))
