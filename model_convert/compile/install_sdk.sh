#!/usr/bin/env bash
# Copy the final compiled axmodels + assets into sdk/models.
# Final choice: encoder/predictor MinMax, decoder MSE (see README).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
T="${1:-300}"
N="${2:-256}"
SRC="${SRC:-$HERE}"
DST="${DST:-$ROOT/sdk/models}"
mkdir -p "$DST/assets"
cp -v "$SRC/encoder_T${T}.axmodel" "$DST/encoder_T${T}.axmodel"
cp -v "$SRC/predictor_T${T}.axmodel" "$DST/predictor_T${T}.axmodel"
cp -v "$SRC/decoder_T${T}_N${N}.axmodel" "$DST/decoder_T${T}_N${N}.axmodel"
cp -v "$ROOT/../Checkpoints/paraformer-zh/tokens.json" "$DST/assets/"
cp -v "$ROOT/../Checkpoints/paraformer-zh/am.mvn" "$DST/assets/"
echo "installed -> $DST"
