# Paraformer-zh.AXERA

![RTF](https://img.shields.io/badge/%E9%9D%9E%E6%B5%81%E5%BC%8F%20RTF-0.023%20%2F%200.014-brightgreen) ![Stream](https://img.shields.io/badge/%E6%B5%81%E5%BC%8F%20RTF-0.066%20%2F%200.054-blueviolet) ![CER](https://img.shields.io/badge/CER-2.34%25%20%2F%202.47%25-blue) ![NPU](https://img.shields.io/badge/NPU-AX650N%20%7C%20AX8860-orange) ![Lang](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87%20%2F%20%E8%8B%B1%E6%96%87-lightgrey)

**0.22B · 中文/英文 · 非流式 + 600 ms 流式 · AX650N / AX8860**

| 项目 | 说明 |
|---|---|
| **支持语言** | 中文、英文 |
| **推理方式** | C++ / Python；非流式 3 图，流式 5 个 encoder 子图 + 1 个 decoder |
| **支持芯片** | AX650N（NPU3）、AX8860（NPU4） |
| **首字** | 流式 **0.06 s**（计算） |
| **实时率** | 非流式 **0.023 / 0.014**；流式 **0.066 / 0.054** |
| **精度** | 非流式 CER **2.34% / 2.47%**；流式 **3.35% / 3.58%** |

- HuggingFace: https://huggingface.co/HY-2012/paraformer-zh.AXERA
- GitHub（源码 + 转换脚本 + C++）: https://github.com/ZY-2012/paraformer-zh.AXERA
- 上游模型（非流式）: https://huggingface.co/funasr/paraformer-zh
- 上游模型（流式）: https://huggingface.co/funasr/paraformer-zh-streaming

## 流式（600 ms/块）

| 实现 | CER（test50） | 首字（计算） | RTF |
|---|---:|---:|---:|
| **C++** | **3.35% / 3.58%** | **0.06 s** | **0.066 / 0.054** |
| Python SDK | 3.50% / 3.72% | 0.31 / 0.13 s | 0.257 / 0.094 |
| PyTorch FP32 | 3.39% | — | — |

```bash
bash run_ax650.sh stream --wav samples/sample00.wav    # AX8860 用 run_ax8860.sh
```

## 获取模型

本仓库不含 axmodel（预编译模型在 HuggingFace）。先拉取模型：

```bash
bash fetch_models.sh
```

## 目录

- [模型转换](#convert)
- [支持平台](#platform)
- [上板部署](#deploy)
- [快速开始](#quickstart)
- [结果（精度）](#results)
- [推理速度](#speed)
- [参考](#refs)
- [标点模型](#punc)

<a id="convert"></a>
## 模型转换

For those who are interested in model conversion, you can try to export axmodel through:

- [The repo of AXera Platform](https://github.com/AXERA-TECH), where you can get the detailed guide.
- [Pulsar2 Link, How to Convert ONNX to axmodel](https://pulsar2-docs.readthedocs.io/en/latest/pulsar2/introduction.html)

完整转换脚本与环境配置（ONNX 导出 / 真实语音校准 / Pulsar2 配置）：[model_convert/README.md](https://github.com/ZY-2012/paraformer-zh.AXERA/tree/main/model_convert)

<a id="platform"></a>
## 支持平台

- AX650N
  - [M4N-Dock（爱芯派 Pro）](https://wiki.sipeed.com/hardware/zh/maixIV/m4ndock/m4ndock.html)
  - [AI Pyramid](https://docs.m5stack.com/zh_CN/ai_hardware/AI_Pyramid-Pro)
  - [M.2 Accelerator Card](https://docs.m5stack.com/zh_CN/ai_hardware/LLM-8850_Card)
- AX8860 DEMO Board

| 芯片 | NPU | 非流式模型 | 流式模型 | 运行时 |
|---|---|---|---|---|
| AX650N | NPU3（三核） | `models/ax650_npu3/` | `models/ax650_npu3_streaming/` | C++ `bin/paraformer_ax650`；Python 板端自带 axengine |
| AX8860 | NPU4（四核） | `models/ax8860_npu4/` | `models/ax8860_npu4_streaming/` | C++ `bin/paraformer_ax8860`；Python 用 `runtime/ax8860/` |

<a id="deploy"></a>
## 上板部署

```text
paraformer-zh.AXERA/
├── bin/                     # paraformer_ax650 / paraformer_ax8860
├── models/
│   ├── ax650_npu3/          # 非流式 3 图
│   ├── ax8860_npu4/
│   ├── ax650_npu3_streaming/
│   ├── ax8860_npu4_streaming/
│   └── assets/              # tokens.json, am.mvn, predictor.npz / predictor.bin
├── python/                  # asr_ax + run_asr.py / run_stream.py
├── runtime/ax8860/          # 纯 Python axengine + wheels
├── samples/
├── reports/
├── setup.sh
└── run_ax650.sh / run_ax8860.sh
```

### Python 环境

```bash
conda create -n paraformer python=3.10
conda activate paraformer

# axengine：https://github.com/AXERA-TECH/pyaxengine/releases/latest
pip install axengine-x.x.x-py3-none-any.whl

pip install -r python/requirements.txt
```

AX650 板端自带 axengine；AX8860 执行 `bash setup.sh` 安装 `runtime/ax8860/` 的 axengine 与 wheels。

<a id="quickstart"></a>
## 快速开始

```bash
# 非流式（C++，跑 samples/ 8 条）
bash run_ax650.sh

# 流式（C++，600 ms/块）
bash run_ax650.sh stream --wav samples/sample00.wav --verbose

# Python SDK
bash run_ax650.sh python-stream --wav samples/sample00.wav
bash run_ax650.sh python --eval --eval-dir samples

# AX8860 用法相同
bash run_ax8860.sh stream --wav samples/sample00.wav --verbose
```

手动调用：

```bash
bin/paraformer_ax650 --models-dir models/ax650_npu3           --wav samples/sample00.wav --verbose
bin/paraformer_ax650 --models-dir models/ax650_npu3_streaming --wav samples/sample00.wav --verbose
python3 python/run_stream.py --models-dir models/ax650_npu3_streaming --wav samples/sample00.wav
```

流式 600 ms/块；非流式单次 ≤ 18 s，流式不限。

<a id="results"></a>
## 结果（精度）

| 指标 | AX650N NPU3 | AX8860 NPU4 |
|---|---:|---:|
| 非流式 CER（test50） | **2.34%** | **2.47%** |
| 非流式文本与 FP32 一致 | 48/50 | 47/50 |
| 流式 CER（C++） | **3.35%** | **3.58%** |
| 流式 CER（Python SDK） | 3.50% | 3.72% |
| encoder cos / SNR（9 条） | 0.9896 / 16.8–30.4 dB | 0.9892 / 16.6–30.7 dB |

- 9 条域内测试集两套模型均与 FP32 文本全等（9/9）。
- C++ 与 Python 非流式运行时在 test50 上逐字一致（AX650N 50/50、AX8860 50/50）。

8 条示例（非流式）：

| 音频 | 标注 | AX650N | AX8860 |
|---|---|---|---|
| [▶](samples/sample00.wav) | 高力国际华南区咨询服务部董事陈厚桥认为 | 高力国际华南区咨询服务部董事陈厚桥认为 | 高力国际华南区咨询服务部董事陈厚桥认为 |
| [▶](samples/sample01.wav) | 妻子网购被骗五万元丈夫冷静分析五步寻回 | 妻子网购被骗五万元丈夫冷静分析五步巡回 | 妻子网购被骗五万元丈夫冷静分析五步巡回 |
| [▶](samples/sample02.wav) | 男孩终究被及时竟救治 | 男孩终究被及时救救治 | 男孩终究被及时救救治 |
| [▶](samples/sample03.wav) | 而且在规划这件工作的过程中 | 而且在规划这件工作的过程中 | 而且在规划这件工作的过程中 |
| [▶](samples/sample04.wav) | 但美国宪法并不允许通过多数票决剥夺公民的权利 | 但美国宪法并不允许通过多数票决剥夺公民的权利 | 但美国宪法并不允许通过多数票决剥夺公民的权利 |
| [▶](samples/sample05.wav) | 它还有脸部表情识别能力 | 他还有两部表情识别能力 | 他还有两部表情识别能力 |
| [▶](samples/sample06.wav) | 这些教练员能够理解中外运动员之间的差距 | 这些教练员能够理解中外运动员之间的差距 | 这些教练员能够理解中外运动员之间的差距 |
| [▶](samples/sample07.wav) | 中国短道队今年的世界杯比赛依然以练兵为主 | 中国短道队今年的世界杯比赛依然以练兵为主 | 中国短道队今年的世界杯比赛依然以练兵为主 |

<a id="speed"></a>
## 推理速度

非流式（含 fbank/LFR/CMVN、3 图推理、CIF 与 argmax，不含进程启动）：

| 芯片 | 实现 | 加载 | encoder | decoder | 总耗时 | RTF（50 条） |
|---|---|---:|---:|---:|---:|---:|
| AX650N NPU3 | **C++** | 0.41 s | 38.3 ms | 20.0 ms | 90 ms | **0.023** |
| AX650N NPU3 | Python | 0.76 s | 39.4 ms | 20.8 ms | 150 ms | 0.039 |
| AX8860 NPU4 | **C++** | 0.48 s | 9.0 ms | 12.7 ms | 54 ms | **0.014** |
| AX8860 NPU4 | Python | 0.77 s | 10.1 ms | 9.4 ms | 112 ms | 0.029 |

流式（600 ms/块）：

| 芯片 | 实现 | 首字（计算） | RTF（50 条） |
|---|---|---:|---:|
| AX650N NPU3 | **C++** | **0.06 s** | **0.066** |
| AX650N NPU3 | Python SDK | 0.31 s | 0.257 |
| AX8860 NPU4 | **C++** | **0.06 s** | **0.054** |
| AX8860 NPU4 | Python SDK | 0.13 s | 0.094 |

<a id="refs"></a>
## 参考

- 上游模型（非流式）：https://huggingface.co/funasr/paraformer-zh
- 上游模型（流式）：https://huggingface.co/funasr/paraformer-zh-streaming
- FunASR：https://github.com/modelscope/FunASR
- Pulsar2：https://pulsar2-docs.readthedocs.io
- AXERA：https://github.com/AXERA-TECH

<a id="punc"></a>
## 标点模型

如需自动加标点：[HY-2012/FireRedPunc.AXERA](https://huggingface.co/HY-2012/FireRedPunc.AXERA)

## License

Apache-2.0（模型与代码）。
