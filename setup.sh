#!/usr/bin/env bash
# Python runtime setup.
#   AX8860 (aarch64 / CPython 3.13, no pip package axengine): offline wheels bundled.
#   AX650N (aarch64 / CPython 3.10) usually ships axengine+numpy already; use the
#   system python directly (no .venv) or run this with PYTHON=/usr/bin/python3.
set -euo pipefail
cd "$(dirname "$0")"
BASE_PY="${PYTHON:-python3}"
PYVER="$("$BASE_PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
echo "[setup] base python $BASE_PY ($PYVER)"

if [ "$PYVER" = "3.13" ] && ls runtime/ax8860/wheels/*cp313*.whl >/dev/null 2>&1; then
  if [ ! -x ".venv/bin/python" ]; then
    echo "[setup] creating .venv"
    "$BASE_PY" -m venv .venv
  fi
  PY=".venv/bin/python"
  echo "[setup] installing bundled wheels (offline)"
  "$PY" -m pip install --no-index --no-cache-dir --find-links runtime/ax8860/wheels \
      numpy kaldi-native-fbank ml_dtypes cffi
  if ! "$PY" -c "import axengine" >/dev/null 2>&1; then
    echo "[setup] installing bundled axengine package"
    SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
    cp -r runtime/ax8860/axengine "$SITE/"
  fi
else
  echo "[setup] using system python; installing missing deps from index (may need network)"
  "$BASE_PY" -m pip install --break-system-packages numpy kaldi-native-fbank ml_dtypes cffi || \
  "$BASE_PY" -m pip install numpy kaldi-native-fbank ml_dtypes cffi
  PY="$BASE_PY"
fi

"$PY" - <<'EOF'
import numpy, kaldi_native_fbank
print("numpy", numpy.__version__, "| kaldi-native-fbank ok")
try:
    import axengine
    print("axengine ok")
except Exception as e:
    print("axengine import failed:", e)
EOF
echo "[setup] done. Run: bash run_ax650.sh  /  bash run_ax8860.sh"
