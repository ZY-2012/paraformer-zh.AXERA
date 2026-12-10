# AX8860 Python runtime

`axengine/` 是 Axera Semiconductor 的 AXEngine Python 绑定（Apache-2.0），
纯 Python + ctypes 实现，运行时加载板端 `/opt/lib/libax_engine.so`。
AX8860 的系统镜像未提供 pip 形式的 axengine，因此随包放置该副本，
由 `setup.sh` 安装到 venv。版权归 Axera Semiconductor Co., Ltd. 所有。

`wheels/` 为 aarch64 / CPython 3.13 的 numpy 与 kaldi-native-fbank 预编译包，
仅用于离线安装。
