# 性能报告

测试条件：模型放板端本地存储；Python + axengine；单句 16 kHz mono WAV；计时含
fbank/LFR/CMVN 前端、3 张图推理、CIF 与 argmax，不含进程启动。

## 汇总

| 芯片 | 实现 | 加载 | encoder | decoder | 平均总耗时（2.5–8 s） | RTF（test50） | 17 s 音频 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AX650N NPU3 | **C++** | 0.41 s | 38.3 ms | 20.0 ms | 90 ms | **0.023** | 181 ms |
| AX650N NPU3 | Python | 0.76 s | 39.4 ms | 20.8 ms | 150 ms | 0.039 | 357 ms |
| AX8860 NPU4 | **C++** | 0.48 s | 9.0 ms | 12.7 ms | 54 ms | **0.014** | 151 ms |
| AX8860 NPU4 | Python | 0.77 s | 10.1 ms | 9.4 ms | 112 ms | 0.029 | 319 ms |

- 固定 `T=300`（18 s）：encoder 耗时基本与音频长度无关；短句的 RTF 主要被前端与固定 shape 摊薄。
- `N=256` 对短句有冗余，decoder 时间随 N 线性；可增加 N=64/128 桶进一步优化。

## 流式（600 ms/块）

| 芯片 | 实现 | 首字（计算） | 平均 RTF（test50） |
| --- | --- | --- | --- |
| AX650N NPU3 | **C++** | 0.061 s | **0.066** |
| AX650N NPU3 | Python SDK | 0.313 s | 0.257 |
| AX8860 NPU4 | **C++** | 0.056 s | **0.054** |
| AX8860 NPU4 | Python SDK | 0.132 s | 0.094 |

- encoder 每层 k/v cache（look_back=2，20 帧）作为图输入回灌，拆成 5×10 层子图（每图 22 I/O）。
- CIF predictor 在 CPU 上用 FP32 权重计算：NPU 量化会把 alpha 误差放大到 0.12–0.15，CIF 边界错位导致整句漂移。
- decoder 带 16 个 FSMN cache（norm2(FFN(norm1(sem))) 历史）。
- 首字/RTF 为 50 条均值；实时麦克风首字再加首个 600 ms 窗口。
- AX8860 的 per-token decoder 启动开销对 CPU 负载敏感；空载 RTF 0.054，后台有重负载时可升到 0.13–0.17。
- AX8860 的 NPU4 在大图上明显更快（首字 0.13 s、RTF 0.094 vs 0.31 s / 0.257）。
- 非流式 C++ 走同一套 3 图和 CIF，无 Python 解释/数组拷贝开销，RTF 约为 Python 的 0.6 倍；
  在 test50 上与 Python 输出逐字一致。
