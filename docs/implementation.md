# 实现说明（Paraformer-zh.AXERA）

## 1. 图切分

Paraformer 非流式推理拆成 3 张静态 shape 图，CIF（连续积分发射）与 token 截取在 CPU 用 numpy 完成：

| 图 | 输入 | 输出 |
| --- | --- | --- |
| `encoder_T300` | `speech[1,300,560]`, `mask3d[1,300,1]`, `mask4d[1,1,1,300]` | `enc[1,300,512]` |
| `predictor_T300` | `enc[1,300,512]`, `mask[1,300]` | `alpha[1,300]` |
| `decoder_T300_N256` | `enc[1,300,512]`, `enc_mask4d[1,1,1,300]`, `sem[1,256,512]`, `tgt_mask3d[1,256,1]` | `logits[1,256,8404]` |

- `T=300` 为 LFR 帧数（60 ms/帧），对应约 18 s 音频；`N=256` 为解码 token 上限。
- mask 全部由 CPU 生成后作为输入，图内没有动态 shape 或动态 mask 宽度，规避 Pulsar2 的
  静态尺寸限制。
- CIF 使用 `cif_v1` 的 numpy 移植（`python/asr_ax/cif.py`），与 FunASR 逐值一致；
  `tail_threshold=0.45` 在最后有效帧上补齐。

## 2. 前端

Kaldi fbank（16 kHz / 25 ms / 10 ms / 80 mel，dither=0）+ LFR(7,6) + CMVN，实现见
`python/asr_ax/frontend.py`（kaldi-native-fbank，板端无 torch 依赖）。
与 FunASR `WavFrontend`（torchaudio kaldi fbank）逐值一致（最大绝对误差 0）。

## 3. 量化

| 图 | 校准 | 精度（vs FP32） |
| --- | --- | --- |
| encoder | MinMax | enc cos ≥0.994（SNR 19–34 dB，均值 28.5 dB） |
| predictor | MinMax | alpha 最大误差 ≤1.6e-4 |
| decoder | **MSE** | logits cos 均值 0.958，argmax 基本全等 |

统一配置：U16 激活 / S8 权重 / FP32 图输出，开启 SmoothQuant，`highest_mix_precision=false`。

经验：decoder 用 MSE 校准明显优于 MinMax（个别句子 argmax 0.86 → 1.0，CER 3.11% → 2.09%）；
encoder 用 MSE 会崩（cos 0.999 → 0.80），保持 MinMax；Percentile 对两者都更差。

## 4. AX650N 与 AX8860 的差异

- AX650N：`npu_mode=NPU3`，三核。运行时显示 `Model type: 2 (triple core)`。
  encoder 0.039 s、decoder 0.020 s、单句总耗时 0.15 s（RTF 0.037）。
- AX8860：`npu_mode=NPU4`，四核；Pulsar2 8.0 要求 `onnx_opt.enable_onnxsim=true`。
- AX8860 的系统镜像没有 Python `axengine` 包：交付包内 `runtime/ax8860/axengine` 是
  Apache-2.0 的纯 Python（ctypes）运行时，直接调用板端 `/opt/lib/libax_engine.so`；
  `setup.sh` 会把它装入 venv，并安装随包的 aarch64/CPython 3.13 numpy 与 kaldi-native-fbank wheel。
- AX8860 engine 3.0 在解释器退出阶段析构 session 可能 segfault；SDK 提供 `close()`
  提前释放（`run_asr.py` 在结束时调用，实测正常退出）。

## 5. 精度验证方法

- `probe_graph.py`：把 FP32 参考输入喂给单个 axmodel，输出 cos/SNR（逐图归因）。
- `compare_dumps.py`：板端 dump 与 FP32 参考逐张量对比（enc / alpha / logits / argmax / token 数 / 文本）。
- `transcribe_fp32.py`：PC 上 torch FP32 参考管线，用于生成对照文本。
- 测试集：9 条域内 + 50 条 AISHELL-3（带标注，2.5–8 s，多说话人）+ 3 条域外中文 TTS。

## 6. 已知限制

- 单图固定 `T=300`（18 s）：更长音频需先切分，或再编 `T=600` 桶并选桶。
- `N=256` 对短句有冗余；可加 `N=64/128` 桶降低 decoder 耗时。
- 当前未做逐句 VAD；调用方应在送入前完成断句。

## 7. C++ 运行时

`cpp/` 为纯 C++17 实现（WAV → fbank/LFR/CMVN → 3 张 axmodel → CIF → argmax → 文本），
只依赖 AX BSP（`ax_engine`/`ax_sys`）与随包的 kaldi-native-fbank 静态库。

- AX650N：Arm GNU 9.2 + `third_party/ax650n_bsp_sdk/msp/out`
- AX8860：Arm GNU 13.2.Rel1 + `third_party/arm64_glibc`（glibc 2.38）
- 两个二进制约 110–135 KB，`bin/paraformer_ax650` / `bin/paraformer_ax8860`。
- C++ 与 Python 共用同一套 axmodel/CIF/后处理；test50 输出逐字一致（50/50）。
- C++ 端不做 warmup，计时为单进程首跑；RTF 0.023（AX650N）/ 0.014（AX8860）。

## 8. 流式版本

流式采用 **600 ms 步进的增量重解码**，复用已验证的离线 3 图：

- 每 600 ms 对"当前音频前缀"重跑一次 3 图（`T=300` 固定 shape，前缀补零），输出当前完整
  文本（UI 原地替换）；最后对完整音频解码，因此**最终文本与离线逐字一致**
  （test50：AX650N 50/50、AX8860 50/50）。
- 首字：0.6 s 音频 + 一次前缀推理（C++ 0.07 s / 0.03 s），即约 0.67 s / 0.63 s；
  之后每 600 ms 更新；RTF 0.137（AX650N）/ 0.070（AX8860，C++）。
- 代价：每步重算前缀，计算量随音频长度增长，适合 18 s 内的交互式转写（更长音频按 18 s 切段）。
- 我们也尝试了 `paraformer-zh-streaming` 权重 + FunASR 的 chunk-state ONNX 路径：ONNX FP32
  输出可用，但导出图的 U16/S8 量化后 encoder cos 约 0.79（MinMax/Percentile 均不达标），
  因此该权重未纳入发布包；流式功能改由离线权重的前缀增量实现，保证与离线一致的精度。
