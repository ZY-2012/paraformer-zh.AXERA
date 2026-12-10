#!/usr/bin/env bash
# AX650N (NPU3) runner.
#   bash run_ax650.sh                              # C++ offline over samples/
#   bash run_ax650.sh stream                       # C++ true chunk-state streaming over samples/
#   bash run_ax650.sh cpp --wav samples/sample00.wav --verbose
#   bash run_ax650.sh stream --wav samples/sample00.wav --verbose
#   bash run_ax650.sh python --eval --eval-dir samples
#   bash run_ax650.sh python-stream --wav samples/sample00.wav
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-cpp}"
run_cpp() {
  local bin="bin/paraformer_ax650" models="$1"; shift
  if [ "$#" -eq 0 ]; then
    for w in samples/*.wav; do
      echo "== $w"
      "$bin" --models-dir "$models" --wav "$w" ${EXTRA:-}
    done
  else
    "$bin" --models-dir "$models" ${EXTRA:-} "$@"
  fi
}
run_stream_py() {
  local models="$1"; shift
  if [ -z "${PYTHON:-}" ] && [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="${PYTHON:-python3}"; fi
  if [ "$#" -eq 0 ]; then set -- --eval --eval-dir samples; fi
  "$PY" python/run_stream.py --models-dir "$models" "$@"
}
run_py() {
  local models="$1"; shift
  if [ -z "${PYTHON:-}" ] && [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="${PYTHON:-python3}"; fi
  if [ "$#" -eq 0 ]; then set -- --eval --eval-dir samples; fi
  "$PY" python/run_asr.py --models-dir "$models" "$@"
}
case "$MODE" in
  cpp|"")   [ "$#" -gt 0 ] && shift; EXTRA=""; run_cpp models/ax650_npu3 "$@" ;;
  stream)   shift; run_cpp models/ax650_npu3_streaming "$@" ;;
  python-stream) shift; run_stream_py models/ax650_npu3_streaming "$@" ;;
  prefix)   shift; run_cpp models/ax650_npu3 --stream "$@" ;;
  python)   shift; run_py models/ax650_npu3 "$@" ;;
  *) echo "usage: $0 [cpp|stream|python-stream|prefix|python] [args...]" >&2; exit 1 ;;
esac
