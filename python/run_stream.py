#!/usr/bin/env python3
"""True chunk-state streaming ASR (paraformer-zh-streaming) CLI."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from asr_ax.stream import StreamingAsr

def _read_wav_stdlib(path):
    import wave
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 1:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        a = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported wav sample width {sw}: {path}")
    if ch > 1:
        a = a.reshape(-1, ch).mean(1)
    if sr != 16000:
        t = np.arange(int(round(len(a) * 16000 / sr)), dtype=np.float64) * (sr / 16000.0)
        a = np.interp(t, np.arange(len(a)), a).astype(np.float32)
    return a.astype(np.float32)


def read_audio(path):
    import shutil
    if shutil.which("ffmpeg"):
        out = subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-i",path,"-f","f32le",
            "-acodec","pcm_f32le","-ac","1","-ar","16000","-"],capture_output=True,check=True).stdout
        return np.frombuffer(out,np.float32).copy()
    return _read_wav_stdlib(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--models-dir",default=os.path.join(HERE,"models"))
    ap.add_argument("--wav")
    ap.add_argument("--eval",action="store_true")
    ap.add_argument("--eval-dir",default=os.path.join(os.path.dirname(HERE),"samples"))
    ap.add_argument("--json-out")
    ap.add_argument("--quiet",action="store_true")
    args=ap.parse_args()
    a=StreamingAsr(args.models_dir)
    jobs=[]
    if args.eval:
        meta=json.load(open(os.path.join(args.eval_dir,"meta.json")))
        jobs=[(os.path.join(args.eval_dir,m["file"]),m) for m in meta]
    elif args.wav:
        jobs=[(args.wav,None)]
    else:
        ap.error("need --wav or --eval")
    rows=[]
    for i,(p,meta) in enumerate(jobs):
        wav=read_audio(p)
        t0=time.perf_counter()
        def cb(text,pos):
            if not args.quiet:
                print(f"   [{pos:5.2f}s] {text}")
        text,toks,tim=a.transcribe(wav,on_text=cb)
        r=dict(file=os.path.basename(p),dur=round(len(wav)/16000,2),text=text,
               first=round(tim["first_token"],3),total=round(tim["total"],3),
               rtf=round(tim["total"]/(len(wav)/16000),3),tokens=tim["tokens"])
        if meta and meta.get("text"): r["ref"]=meta["text"]
        rows.append(r)
        print(f"[{i:02d}] {r['dur']:.2f}s first={r['first']:.3f}s rtf={r['rtf']:.3f} | {text}")
    if args.json_out:
        json.dump(rows,open(args.json_out,"w"),ensure_ascii=False,indent=1)
    if len(rows)>1:
        print("mean first %.3f mean RTF %.3f"%(sum(r["first"] for r in rows)/len(rows),
              sum(r["rtf"] for r in rows)/len(rows)))
    a.close()

if __name__=="__main__":
    main()
