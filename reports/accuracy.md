# 精度报告

测试环境：AX650N（NPU3）与 AX8860（NPU4），板端 axengine 直接推理，不做仿真。

## 测试集

| 集合 | 条数 | 说明 |
| --- | --- | --- |
| AISHELL-3 test50 | 50 | 2.5–8 s，多说话人，带人工标注 |
| 域内 9 条 | 9 | 含 FunASR 官方示例 13 s 音频 |
| 域外中文 TTS | 3 | 与训练/校准域不同音色 |

对照：同管线 PC FP32（Torch）输出；FP32 在 test50 上 CER = 2.89%。

## 汇总

| 指标 | AX650N NPU3 | AX8860 NPU4 |
| --- | --- | --- |
| CER（test50） | **2.34%** | **2.47%** |
| token 数一致（test50） | 50/50 | 50/50 |
| 文本一致（test50） | 48/50 | 47/50 |
| 域内 9 条文本一致 | 9/9 | 9/9 |
| encoder cos（9 条，最小） | 0.9896 | 0.9892 |
| encoder SNR（9 条） | 16.8–30.4 dB | 16.6–30.7 dB |
| decoder logits cos（9 条，均值） | 0.9770 | 0.9760 |
| 流式 CER（C++，50 条，chunk-state） | 3.35% | 3.58% |
| 流式 CER（Python SDK，50 条） | 3.50% | 3.72% |

## 误差分析

- test50 中 9 条存在字错，全部为同音字 / 人名 / 音译边界，例如
  寻回–巡回、幽长–悠长、肖昕–肖欣、格伦代尔–格伦戴尔、恶略–恶劣。
  其中标注“恶略”本身不规范，模型输出“恶劣”更准确。
- 同一条音频在 FP32 和板端可能各自给出不同同音字；量化侧 CER 不高于 FP32
  （2.34% / 2.47% vs 2.89%）。
- 9 条检查集中，两套量化模型的 token 数、argmax 与 FP32 完全一致（9/9）。
- C++ 运行时与 Python 运行时在 test50 上**逐字一致**（AX650N 50/50、AX8860 50/50）。
- 流式使用独立权重（`paraformer-zh-streaming`），真 chunk-state 推理（600 ms/块）。
  C++ CER 3.35% / 3.58%，Python SDK 3.50% / 3.72%，
  PyTorch FP32 流式 3.39% 对照。
- C++ 首字计算 0.06 s / 0.06 s，RTF 0.066 / 0.054；
  Python SDK 首字 0.31 s / 0.13 s，RTF 0.257 / 0.094。
- 流式误差主要来自模型本身的 chunk 模式（同音字），与离线非流式（2.34%/2.47%）差距约 1 个百分点。

## 复现

```bash
python export/ref_npz.py --eval-dir export/eval50 --out export/ref50
python3 python/run_asr.py --eval --eval-dir export/eval50 --models-dir models/ax650_npu3 \
        --json-out results.json
python export/compare_dumps.py <board_dump_dir> export/ref50 --meta export/eval50/meta.json
```
