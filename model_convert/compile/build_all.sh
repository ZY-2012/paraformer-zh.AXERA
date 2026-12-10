#!/usr/bin/env bash
# Build all three paraformer graphs with Magnetar/Pulsar2 (AX650).
# Configs come from compile/make_configs.py (encoder/predictor MinMax, decoder MSE).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
T="${1:-300}"
N="${2:-256}"
PULSAR2="${PULSAR2:-/opt/pulsar2/pulsar2}"
cd "$HERE"
"$PULSAR2" build --config "encoder_T${T}.json"        2>&1 | tee "logs_encoder.log"
"$PULSAR2" build --config "predictor_T${T}.json"      2>&1 | tee "logs_predictor.log"
"$PULSAR2" build --config "decoder_T${T}_N${N}.json"  2>&1 | tee "logs_decoder.log"
echo "build done"
