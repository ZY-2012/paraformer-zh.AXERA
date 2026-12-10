#!/usr/bin/env python3
"""Export paraformer-zh (non-streaming) into three NPU-friendly ONNX graphs.

  encoder.onnx  : speech[1,T,560], mask3d[1,T,1], mask4d[1,1,1,T] -> enc[1,T,512]
  predictor.onnx: enc[1,T,512], mask[1,T]                          -> alphas[1,T]
  decoder.onnx  : enc[1,T,512], enc_mask4d[1,1,1,T],
                  sem[1,N,512], tgt_mask3d[1,N,1]                  -> logits[1,N,8404]

Fixed T (encoder frames) and N (max tokens) keep the graphs static for AX650.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "8")

import common as C   # noqa: E402
import frontend as F  # noqa: E402


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))


def patch_modules(model):
    from funasr.models.sanm.attention import (
        MultiHeadedAttentionSANM, MultiHeadedAttentionSANMExport,
        MultiHeadedAttentionSANMDecoder, MultiHeadedAttentionSANMDecoderExport,
        MultiHeadedAttentionCrossAtt, MultiHeadedAttentionCrossAttExport)
    from funasr.models.sanm.encoder import EncoderLayerSANM, EncoderLayerSANMExport
    from funasr.models.paraformer.decoder import DecoderLayerSANM, DecoderLayerSANMExport

    enc = model.encoder
    for i, d in enumerate(enc.encoders0):
        if isinstance(d.self_attn, MultiHeadedAttentionSANM):
            d.self_attn = MultiHeadedAttentionSANMExport(d.self_attn)
        enc.encoders0[i] = EncoderLayerSANMExport(d)
    for i, d in enumerate(enc.encoders):
        if isinstance(d.self_attn, MultiHeadedAttentionSANM):
            d.self_attn = MultiHeadedAttentionSANMExport(d.self_attn)
        enc.encoders[i] = EncoderLayerSANMExport(d)

    dec = model.decoder
    for group in (dec.decoders, dec.decoders2 or [], dec.decoders3):
        for i, d in enumerate(group):
            if isinstance(d.self_attn, MultiHeadedAttentionSANMDecoder):
                d.self_attn = MultiHeadedAttentionSANMDecoderExport(d.self_attn)
            if isinstance(d.src_attn, MultiHeadedAttentionCrossAtt):
                d.src_attn = MultiHeadedAttentionCrossAttExport(d.src_attn)
            group[i] = DecoderLayerSANMExport(d)


def build(model, tokens, T, N, feat, valid_len):
    enc, pred, dec = model.encoder, model.predictor, model.decoder
    ew, pw, dw = C.EncWrap(enc), C.PredWrap(pred), C.DecWrap(dec)

    fb, n = F.pad_feats(feat, T)
    mask3d, mask4d = C.masks_from_len(n, T)
    with torch.inference_mode():
        e = ew(torch.from_numpy(fb), torch.from_numpy(mask3d), torch.from_numpy(mask4d))
        a = pw(e, torch.from_numpy(mask3d[:, :, 0].copy()))
        token_num = C.cif_tokens(a[0].numpy(), max(1, n))
        sem = C.cif(e[0].numpy(), np.clip(a[0].numpy(), 0, None).astype(np.float32))
        sem = sem[:token_num]
        assert len(sem) <= N, f"token_num {len(sem)} > N {N}"
        sem_pad = np.zeros((1, N, 512), np.float32)
        sem_pad[0, :len(sem)] = sem
        tgt3d = np.zeros((1, N, 1), np.float32)
        tgt3d[0, :max(1, token_num)] = 1.0
        logits = dw(torch.from_numpy(e.numpy()), torch.from_numpy(mask4d),
                    torch.from_numpy(sem_pad), torch.from_numpy(tgt3d), None)
    return dict(enc_w=ew, pred_w=pw, dec_w=dw, fb=fb, mask3d=mask3d, mask4d=mask4d,
                enc=e.numpy(), alpha=a.numpy(), sem_pad=sem_pad, token_num=token_num,
                tgt3d=tgt3d, logits=logits.numpy())


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint dir (default: non-streaming)")
    ap.add_argument("--T", type=int, default=300, help="encoder frames (60ms each)")
    ap.add_argument("--N", type=int, default=256, help="max decoder tokens")
    ap.add_argument("--wav", default=os.path.join(C.CKPT, "example/asr_example.wav"))
    ap.add_argument("--out", default=os.path.join(HERE, "onnx"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    T, N = args.T, args.N

    ckpt = args.ckpt or C.CKPT
    m = C.load_model(ckpt=ckpt)
    tokens = json.load(open(os.path.join(ckpt, "tokens.json")))
    cmvn = F.load_cmvn(os.path.join(ckpt, "am.mvn"))
    import soundfile as sf
    wav, sr = sf.read(args.wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    assert sr == 16000
    feat = F.extract(wav, cmvn)
    valid_len = int(feat.shape[0])
    print(f"audio {len(wav)/sr:.2f}s -> {valid_len} lfr frames (T={T}, N={N})")

    # reference: AutoModel official path on unpadded features (before patching)
    mod = m.model
    with torch.inference_mode():
        sp = torch.from_numpy(feat[None])
        sl = torch.tensor([valid_len], dtype=torch.int32)
        eo, eol = mod.encode(sp, sl)
        po = mod.calc_predictor(eo, eol)
        tn = int(po[1].round().long()[0])
        do = mod.cal_decoder_with_predictor(eo, eol, po[0], torch.tensor([tn]))
        ref_ids = do[0][0, :tn].argmax(-1)
        ref_text = C.token_text(ref_ids.tolist(), tokens)
    print("reference text   :", ref_text, " token_num", tn)

    patch_modules(m.model)
    out = build(m.model, tokens, T, N, feat, valid_len)
    print("alpha sum", float(out["alpha"].sum()), "token_num", out["token_num"])

    # fp32 pipeline text
    ids = out["logits"][0, :out["token_num"]].argmax(-1)
    text = C.token_text(ids.tolist(), tokens)
    print("FP32 pipeline text:", text)
    # compare encoder / alphas / sem / logits
    try:
        print("enc cos", cos(eo[0].numpy(), out["enc"][0, :valid_len]))
    except Exception as e:
        print("enc cos skip:", e, eo.shape, out["enc"].shape)
    try:
        print("alpha max diff", float(np.abs(po[2][0, :valid_len].numpy()
                                            - out["alpha"][0, :valid_len]).max()))
    except Exception as e:
        print("alpha skip:", e)
    sem_ref = po[0][0, :out["token_num"]].numpy()
    print("sem cos", cos(sem_ref, out["sem_pad"][0, :out["token_num"]]))
    def logsm(x):
        x = x.astype(np.float64)
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))
    print("logits cos", cos(do[0][0, :out["token_num"]].numpy(),
                          logsm(out["logits"][0, :out["token_num"]])))

    # export onnx
    import onnxruntime as ort
    payload = dict(
        encoder=(out["enc_w"], (torch.from_numpy(out["fb"]), torch.from_numpy(out["mask3d"]),
                                torch.from_numpy(out["mask4d"])),
                 ["speech", "mask3d", "mask4d"], ["enc"]),
        predictor=(out["pred_w"], (torch.from_numpy(out["enc"]),
                                   torch.from_numpy(out["mask3d"][:, :, 0].copy())),
                   ["enc", "mask"], ["alpha"]),
        decoder=(out["dec_w"], (torch.from_numpy(out["enc"]), torch.from_numpy(out["mask4d"]),
                                torch.from_numpy(out["sem_pad"]), torch.from_numpy(out["tgt3d"]),
                                torch.zeros(1, N, 1, dtype=torch.float32)),
                 ["enc", "enc_mask4d", "sem", "tgt_mask3d"], ["logits"]),
    )
    # tgt_mask4d unused -> drop from signature by rebuilding decoder wrapper w/o it
    class DecWrapOut(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.w = w

        def forward(self, enc, enc_mask4d, sem, tgt_mask3d):
            return self.w(enc, enc_mask4d, sem, tgt_mask3d, None)

    names = {"encoder": f"encoder_T{T}.onnx", "predictor": f"predictor_T{T}.onnx",
             "decoder": f"decoder_T{T}_N{N}.onnx"}
    for k, (mod_, inp, inames, onames) in payload.items():
        if k == "decoder":
            mod_ = DecWrapOut(mod_)
            inp = inp[:4]
        path = os.path.join(args.out, names[k])
        torch.onnx.export(mod_, inp, path, opset_version=17, do_constant_folding=True,
                          input_names=inames, output_names=onames,
                          training=torch.onnx.TrainingMode.EVAL, dynamo=False)
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        feeds = {n: v.numpy() for n, v in zip(inames, inp)}
        o = s.run(None, feeds)
        if k == "encoder":
            print(f"{k}: cos {cos(o[0], out['enc'])} size {os.path.getsize(path)/1e6:.1f}MB")
        elif k == "predictor":
            print(f"{k}: cos {cos(o[0], out['alpha'])} size {os.path.getsize(path)/1e6:.1f}MB")
        else:
            oo = o[0][0, :out["token_num"]]
            print(f"{k}: cos {cos(oo, out['logits'][0, :out['token_num']])} argmax eq "
                  f"{int((oo.argmax(-1) == np.asarray(ids)).all())} size {os.path.getsize(path)/1e6:.1f}MB")
            print("ONNX text:", C.token_text(oo.argmax(-1).tolist(), tokens))

    np.savez(os.path.join(args.out, "eval_io.npz"), speech=out["fb"], mask3d=out["mask3d"],
             mask4d=out["mask4d"], enc=out["enc"], alpha=out["alpha"],
             sem=out["sem_pad"], tgt3d=out["tgt3d"], logits=out["logits"],
             token_num=np.array([out["token_num"]]), T=np.array([T]), N=np.array([N]))
    print("saved eval_io.npz")


if __name__ == "__main__":
    main()
