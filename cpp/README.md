# Paraformer C++ runtime

纯 C++17 实现：WAV 读取 → kaldi fbank + LFR(7,6) + CMVN → axmodel →
CIF → argmax → 文本。支持：

- 非流式：encoder/predictor/decoder 3 张图；
- 流式：5 个带状态 encoder 子图 + CPU FP32 predictor + CIF + K=1 decoder（16 FSMN cache）。

仅依赖 AX BSP（ax_engine/ax_sys）与随目录附带的 kaldi-native-fbank 静态库。

## 源码

| 文件 | 说明 |
| --- | --- |
| `src/main.cpp` | CLI 与流水线 |
| `src/ax_runner.hpp` | AX_ENGINE 封装（name-based I/O） |
| `src/frontend.hpp` | fbank + LFR + CMVN |
| `src/cif.hpp` | FunASR CIF 的 C++ 移植（离线） |
| `src/stream.hpp` | 真 chunk-state 流式（5 子图链 + CPU predictor + 在线 CIF + decoder cache） |
| `src/tokens.hpp` | tokens.json 解析 + 文本后处理 |
| `src/wav.hpp` | WAV 读取（PCM/float，单声道，重采样） |
| `third_party/kaldi-native-fbank` | aarch64 静态库 + 头文件 |

## 交叉编译

AX650N（Arm GNU 9.2 + AX650 BSP）：

```bash
TOOLCHAIN_ROOT=/ai_data/AX615/hy/workspace/third_party/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu \
BSP_DIR=/ai_data/AX615/hy/workspace/third_party/ax650n_bsp_sdk/msp/out \
bash build_ax650.sh
```

AX8860（Arm GNU 13.2.Rel1 + arm64_glibc BSP）：

```bash
TOOLCHAIN_ROOT=/ai_data/AX615/hy/workspace/third_party/arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-linux-gnu \
BSP_DIR=/ai_data/AX615/hy/workspace/third_party/arm64_glibc \
bash build_ax8860.sh
```

产物：`bin/paraformer_ax650`、`bin/paraformer_ax8860`（约 110–135 KB，已 strip）。

## 运行

```bash
bin/paraformer_ax650  --models-dir models/ax650_npu3  --wav samples/sample00.wav --verbose
bin/paraformer_ax8860 --models-dir models/ax8860_npu4 --wav samples/sample00.wav --verbose

# 流式（目录里有 encoder_g0.axmodel 时自动进入）
bin/paraformer_ax650  --models-dir models/ax650_npu3_streaming  --wav samples/sample00.wav --verbose
bin/paraformer_ax8860 --models-dir models/ax8860_npu4_streaming --wav samples/sample00.wav --verbose
```

流式模型目录：`encoder_g0..4.axmodel` + `decoder_T15_K1.axmodel`，predictor 权重在
`../assets/predictor.bin`（conv1d 512×512×3 + bias + linear + bias，小端 float32 顺序拼接）。

`--tokens` / `--cmvn` 缺省时自动查找 `<models-dir>/../assets/`。
`--verbose` 输出各阶段耗时；输出文本到 stdout。
