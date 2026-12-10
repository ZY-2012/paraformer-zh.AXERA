# Model Convert（Paraformer-zh → AX650N / AX8860）

本目录包含从 FunASR checkpoint 复现 axmodel 的完整脚本：

- 非流式：encoder / predictor / decoder 3 张图；
- 流式：5 个带状态 encoder 子图 + 1 个 K=1 decoder（predictor 在 CPU）。
- 量化工具：Magnetar / Pulsar2 8.0（`pulsar2 version` = 8.0）。

## 环境

```bash
# 转换环境（Linux x86_64）
conda create -n paraformer python=3.10
conda activate paraformer

pip install torch onnx onnxruntime soundfile kaldi-native-fbank

# 板端推理环境（可选；转换本身不需要，在 ARM 板端仓库根目录执行）
pip install axengine-x.x.x-py3-none-any.whl  # https://github.com/AXERA-TECH/pyaxengine/releases/latest
pip install -r python/requirements.txt
```

- Pulsar2 8.0 独立包（Magnetar 安装，非 pip）：`/opt/pulsar2/pulsar2` 或 `$PULSAR2_HOME/bin/pulsar2`
- 上游权重（非流式）：https://huggingface.co/funasr/paraformer-zh
- 上游权重（流式）：https://huggingface.co/funasr/paraformer-zh-streaming
  （本工程使用 FunASR 1.4.29，`Checkpoints/paraformer-zh`）
- 校准语音：AISHELL-3（16 kHz），脚本按 2–17 s 拼接 12 条真实中文语音

> 以下转换命令在 `model_convert/` 下执行；精度验证 / 运行时命令在仓库根目录执行。

## 1. 导出 ONNX（非流式）

```bash
python export/export_onnx.py --T 300 --N 256
```

产出 `export/onnx/{encoder_T300,predictor_T300,decoder_T300_N256}.onnx`，并完成
Torch/ONNX 对分（cos≈1.0、token 全等）。图切分与输入定义见 `docs/implementation.md`。

## 2. 校准集与评测音频

```bash
python export/make_calib.py --T 300 --N 256          # calib/data + calib/packed
python export/make_eval_more.py --n 50               # export/eval50（AISHELL-3 测试子集）
```

校准数据格式：Numpy `.npy`（含 batch 维），每个输入 tensor 一个目录，打成 `tar.gz`。

## 3. 生成 Pulsar2 配置

本包已提供最终配置：`configs/ax650_npu3_*.json`、`configs/ax8860_npu4_*.json`
（由 `compile/make_configs.py` 生成，decoder 使用 MSE 校准）。

两个芯片的关键差异：

- `target_hardware`: `AX650` / `AX8860`
- `npu_mode`: `NPU3` / `NPU4`
- AX8860 需要 `"onnx_opt": {"enable_onnxsim": true}`

> `configs/*.json` 中的 `input`、`calibration_dataset`、`output_dir`、`work_dir` 是制作时的绝对路径，
> 使用前替换为本机路径，或用 `compile/make_configs.py` 重新生成。

## 4. 编译（非流式）

```bash
export PULSAR2_HOME=/opt/pulsar2     # 或 Magnetar 的 8.0 独立包
pulsar2 build --config configs/ax650_npu3_encoder.json
pulsar2 build --config configs/ax650_npu3_predictor.json
pulsar2 build --config configs/ax650_npu3_decoder.json
# AX8860 同理换 ax8860_npu4_* 配置
```

产物：`encoder_T300.axmodel`、`predictor_T300.axmodel`、`decoder_T300_N256.axmodel`。

## 5. 流式（600 ms/块）

官方 `paraformer-zh-streaming` 是带状态模型：encoder 每层 k/v cache（look_back=2，20 帧），
decoder 16 个 FSMN cache；CIF 的 integrate/frame 与位置编码在 host 维护。

### 5.1 导出 encoder 子图

```bash
python streaming/export/export_stream_state_split.py --out stream2/split_onnx
```

5 个 10 层子图，每图 22 个 I/O（hidden + 20 cache），AX650 可稳定加载。

### 5.2 校准

```bash
python streaming/export/make_calib_split.py     # 每组 12 个 chunk（encoder）
python streaming/export/make_calib_stream2.py   # decoder 校准
```

### 5.3 导出 decoder（K=1）

```bash
python streaming/export/export_decoder_ln32.py
```

### 5.4 编译

```bash
pulsar2 build --config streaming/configs/ax650_npu3_enc_g0.json
pulsar2 build --config streaming/configs/ax650_npu3_enc_g1.json
pulsar2 build --config streaming/configs/ax650_npu3_enc_g2.json
pulsar2 build --config streaming/configs/ax650_npu3_enc_g3.json
pulsar2 build --config streaming/configs/ax650_npu3_enc_g4.json
pulsar2 build --config streaming/configs/ax650_npu3_decoder.json
# AX8860: streaming/configs/ax8860_npu4_enc_g*.json / ax8860_npu4_decoder.json
```

> `streaming/configs/*.json` 同样含绝对路径（`input` / `calibration_dataset` / `output_dir` / `work_dir`），
> 使用前替换为本机路径。

产物：`encoder_g0..4.axmodel` + `decoder_T15_K1.axmodel`。

predictor 不量化：CIF alpha 对量化敏感，运行时用 `assets/predictor.bin`（C++）或
`assets/predictor.npz`（Python）在 CPU 以 FP32 计算。

## 6. 精度验证（不仿真，直接上板）

在仓库根目录执行（先 `bash fetch_models.sh` 拉取模型）：

```bash
# 9 条域内测试集（CER、RTF）
python3 python/run_asr.py --eval --eval-dir model_convert/export/eval_wavs --models-dir models/ax650_npu3

# 50 条（先生成）
python3 model_convert/export/make_eval_more.py --n 50
python3 python/run_asr.py --eval --eval-dir model_convert/export/eval50 --models-dir models/ax650_npu3

# 流式
python3 python/run_stream.py --models-dir models/ax650_npu3_streaming --wav samples/sample00.wav

# 逐张量对分（需要 PC 端 FP32 参考）
python model_convert/export/ref_npz.py --eval-dir model_convert/export/eval_wavs --out model_convert/export/ref_npz
python3 python/run_asr.py --eval --eval-dir model_convert/export/eval_wavs --models-dir models/ax650_npu3 \
        --dump-dir model_convert/export/board9
python model_convert/export/compare_dumps.py model_convert/export/board9 model_convert/export/ref_npz
```

## 7. C++ 运行时

```bash
# AX650N
TOOLCHAIN_ROOT=/ai_data/AX615/hy/workspace/third_party/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu \
BSP_DIR=/ai_data/AX615/hy/workspace/third_party/ax650n_bsp_sdk/msp/out \
bash cpp/build_ax650.sh
# AX8860
TOOLCHAIN_ROOT=/ai_data/AX615/hy/workspace/third_party/arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-linux-gnu \
BSP_DIR=/ai_data/AX615/hy/workspace/third_party/arm64_glibc \
bash cpp/build_ax8860.sh
```

产物在 `cpp/bin/`。流式运行：

```bash
bin/paraformer_ax650 --models-dir models/ax650_npu3_streaming --wav samples/sample00.wav --verbose
```

## 8. 评测结果（本包模型）

见仓库 `reports/accuracy.md` 与 `reports/performance.md`。
