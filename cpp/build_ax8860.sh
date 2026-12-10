#!/usr/bin/env bash
# Cross-compile the Paraformer C++ runtime for AX8860 (NPU4 models).
# BSP: third_party/arm64_glibc (glibc 2.38) ; toolchain: Arm GNU 13.2.Rel1
set -euo pipefail
CPP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${CPP_DIR}/build/ax8860"
TOOLCHAIN_ROOT="${TOOLCHAIN_ROOT:-/ai_data/AX615/hy/workspace/third_party/arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-linux-gnu}"
BSP_DIR="${BSP_DIR:-/ai_data/AX615/hy/workspace/third_party/arm64_glibc}"
KNF_ROOT="${KNF_ROOT:-${CPP_DIR}/third_party/kaldi-native-fbank}"

for f in "${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-g++" "${BSP_DIR}/include/ax_engine_api.h"; do
  [[ -e "$f" ]] || { echo "ERROR: missing $f" >&2; exit 2; }
done

rm -rf "$BUILD_DIR" && mkdir -p "$BUILD_DIR"
cmake -S "$CPP_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-gcc" \
    -DCMAKE_CXX_COMPILER="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-g++" \
    -DBSP_DIR="$BSP_DIR" -DKNF_ROOT="$KNF_ROOT" -DTARGET_NAME=paraformer_ax8860
cmake --build "$BUILD_DIR" -j"$(nproc)"
mkdir -p "$CPP_DIR/bin"
cp "$BUILD_DIR/paraformer_ax8860" "$CPP_DIR/bin/paraformer_ax8860"
"${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-strip" --strip-unneeded "$CPP_DIR/bin/paraformer_ax8860" || true
echo "Built: $CPP_DIR/bin/paraformer_ax8860"
