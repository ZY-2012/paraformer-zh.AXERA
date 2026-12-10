#!/usr/bin/env python3
"""Compare board axmodel dumps against fp32 torch reference dumps."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))


def snr(ref, x):
    ref = np.asarray(ref, np.float64)
    err = ref - np.asarray(x, np.float64)
    return float(10 * np.log10((ref ** 2).sum() / ((err ** 2).sum() + 1e-20)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board", help="dir with board npz dumps")
    ap.add_argument("ref", help="dir with torch fp32 npz dumps")
    ap.add_argument("--tokens", default=os.path.join(os.path.dirname(HERE), "sdk", "models",
                                                     "assets", "tokens.json"))
    ap.add_argument("--meta", default=None, help="meta.json with ground-truth text")
    args = ap.parse_args()
    tokens = json.load(open(args.tokens)) if os.path.exists(args.tokens) else None
    if tokens:
        from common import token_text
    files = sorted(glob.glob(os.path.join(args.board, "*.npz")))
    gts, import_re = {}, None
    if args.meta:
        import re
        for i, m in enumerate(json.load(open(args.meta))):
            gts[i] = m.get("text", "")

        def norm(s):
            return re.sub(r"[\s，。、？！,.?!\-—…“”\"':：;；]", "", s)

        def cer(ref, hyp):
            r, h = norm(ref), norm(hyp)
            if not r:
                return float("nan")
            prev = list(range(len(h) + 1))
            for i, rc in enumerate(r, 1):
                cur = [i] + [0] * len(h)
                for j, hc in enumerate(h, 1):
                    cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
                prev = cur
            return prev[-1] / len(r)
    rows = []
    for f in files:
        g = os.path.join(args.ref, os.path.basename(f))
        if not os.path.exists(g):
            print("missing ref", g)
            continue
        b = np.load(f)
        r = np.load(g)
        n = int(r["n_frames"][0])
        tn = int(r["token_num"][0])
        btn = int(b["token_num"][0])
        same_tokens = btn == tn
        row = dict(file=os.path.basename(f), n=n, tn=tn, board_tn=btn,
                   enc_cos=cos(r["enc"], b["enc"]),
                   enc_snr=snr(r["enc"][0, :n], b["enc"][0, :n]),
                   alpha_cos=cos(r["alpha"][:n], b["alpha"][:n]),
                   alpha_max=float(np.abs(r["alpha"][:n] - b["alpha"][:n]).max()),
                   logits_cos=cos(r["logits"][0, :tn], b["logits"][0, :tn]))
        k = min(tn, btn)
        row["argmax_eq"] = float((r["ids"][:k] == b["ids"][:k]).mean()) if k else 0.0
        if tokens:
            a = np.asarray(r["ids"])
            bb = np.asarray(b["ids"])
            row["text_ref"] = token_text(a.tolist(), tokens)
            row["text_board"] = token_text(bb.tolist(), tokens)
            row["text_same"] = row["text_ref"] == row["text_board"]
            gt = gts.get(int(os.path.basename(f).split(".")[0]), "")
            if gt:
                row["cer_ref"] = round(cer(gt, row["text_ref"]), 4)
                row["cer_board"] = round(cer(gt, row["text_board"]), 4)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    if rows:
        c1 = [r["cer_ref"] for r in rows if "cer_ref" in r]
        c2 = [r["cer_board"] for r in rows if "cer_board" in r]
        if c1:
            print("CER vs GT: fp32 %.4f  board %.4f  (n=%d)" % (
                sum(c1) / len(c1), sum(c2) / len(c2), len(c1)))
        print("summary: enc_cos min %.6f  alpha_max max %.4f  logits_cos min %.6f  "
              "argmax_eq min %.4f  token_num equal %d/%d  text equal %d/%d" % (
                  min(r["enc_cos"] for r in rows), max(r["alpha_max"] for r in rows),
                  min(r["logits_cos"] for r in rows), min(r["argmax_eq"] for r in rows),
                  sum(r["tn"] == r["board_tn"] for r in rows), len(rows),
                  sum(r.get("text_same", False) for r in rows), len(rows)))


if __name__ == "__main__":
    main()
