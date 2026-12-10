# 流式实现（paraformer-zh-streaming）

## 为什么不是“前缀重解码”

官方流式权重 `paraformer-zh-streaming` 是带状态的 chunk 模型：

- encoder 每层 attention 保留 k/v cache（`encoder_chunk_look_back`，默认 4，本工程用 2，等价且 cache 更小：20 帧）；
- decoder 保留 16 个 FSMN cache，值是 `norm2(FFN(norm1(sem)))` 的历史，**不是** raw sem；
- CIF 的 `integrate` 与 `frame` 累加器跨 chunk 保留；
- 位置编码按全局帧号 `pe_online` 生成。

无状态（look_back=0）或前缀重解码都会在 2–3 个 chunk 后出现重复字/漂移。

## 图切分

| 图 | 输入 | 输出 | 备注 |
| --- | --- | --- | --- |
| encoder_g0..g4 | hidden + 20 个 k/v cache | hidden_out + 20 个 cache | 5×10 层；每图 22 I/O，AX650 稳定 |
| predictor | — | — | **CPU FP32**：conv1d(512→512,k=3)+ReLU+Linear(512→1)+sigmoid |
| decoder | enc, enc_mask, sem, tgt_mask + 16 cache | logits + 16 cache | T=15，K=1 |

> 关键坑：predictor 若上 NPU，CIF alpha 误差可达 0.12–0.15，边界错位导致整句漂移。
> 改在 CPU 用 FP32 权重算 alpha（约 12 MFLOP/chunk）后，板端文本与 PyTorch FP32 一致。

## 量化

- encoder 子图 / decoder：U16 激活、S8 权重、FP32 图输出，SmoothQuant，MinMax；
- 不需要 FP32 图（AX8860 后端不支持 FP32 Conv/Gemm）；
- 精度：AISHELL-3 test50 CER 3.50%（AX650）/ 3.72%（AX8860），PyTorch FP32 流式 3.39%。

## 复现

1. `export/export_stream_state_split.py` 导出 5 个带状态 encoder 子图；
2. `export/make_calib_split.py` 生成每组 12 个 chunk 的校准数据；
3. `export/export_decoder_ln32.py` 导出 K=1 decoder（LayerNorm 分解为基础算子）；
4. `compile` 下的 configs 编译（AX650 NPU3 / AX8860 NPU4）；
5. 运行时：`python/run_stream.py`（`asr_ax/stream.py`）。

## 运行时

- 每次 600 ms（10 帧）输入；encoder 缓存逐组回灌；
- CIF 在 CPU 维护 `integrate/frame` 与 sem 序列；
- predictor 在 CPU 计算 alpha（`assets/predictor.npz` / `predictor.bin`）；
- decoder 逐 token（K=1）执行并回灌 16 个 FSMN cache。

C++（`cpp/src/stream.hpp`）与 Python（`python/asr_ax/stream.py`）实现同一算法：

| 实现 | test50 CER | 首字（计算） | RTF | 备注 |
| --- | --- | --- | --- | --- |
| AX650 C++ | 3.35% | 0.062 s | 0.066 | 空载 |
| AX650 Python | 3.50% | 0.313 s | 0.257 | |
| AX8860 C++ | 3.58% | 0.056 s | 0.054 | 空载；per-token decoder 对 CPU 负载敏感 |
| AX8860 Python | 3.72% | 0.132 s | 0.094 | |
| PyTorch FP32 | 3.39% | — | — | 对照 |

实时麦克风首字再加首个 600 ms 窗口。
