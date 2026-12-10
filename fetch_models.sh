#!/usr/bin/env bash
# GitHub 仓库不含 axmodel；从 HuggingFace 拉取预编译模型。
set -euo pipefail
cd "$(dirname "$0")"
REPO=HY-2012/paraformer-zh.AXERA
if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$REPO" --include "models/**" --local-dir .
elif command -v hf >/dev/null 2>&1; then
  hf download "$REPO" --include "models/**" --local-dir .
else
  tmp="$(mktemp -d)"
  git lfs install --skip-repo || true
  git clone --depth 1 "https://huggingface.co/$REPO" "$tmp/pf"
  cp -r "$tmp/pf/models" .
  rm -rf "$tmp"
fi
echo "models ready -> ./models"
