# ABI 冻结（2026-12-11）

本文件是 BF16 TP2 运行的唯一 ABI 口径。任何与下表不符的组合都视为未验证，
不再开展“裸节点 + 补库”方向的兼容研发（该方向已由作业 1398144/1398193 判定为
`ISOLATION_INSUFFICIENT_NEED_CONTAINER`：裸节点上 triton 需 GLIBC_2.29、
llguidance 需 GLIBC_2.30，固定 libstdc++ 补不了 glibc）。

## 1. 冻结件

| 组件 | 取值 | 校验 |
|---|---|---|
| 容器镜像 | `/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif` | sha256 `d21b3eaabba4883812f99e68e8d448c605fee3c146580e632830f1d33ae76bc2`，md5 `0a9152b1bf45f56f59190eaab0e13e97`，4,809,699,328 B |
| 容器运行方式 | Apptainer 1.3.4；sandbox `/public/home/scnlt6gwid/q4sandbox`（17 GB，已解包，复用） | 计算节点逐条 `apptainer exec <sif>` 解包实测 9 min/次，不可行 |
| 容器内 glibc | Ubuntu GLIBC 2.35-0ubuntu3.8 | `ldd --version` |
| 容器内 libstdc++ | 6.0.30（GLIBCXX ≤ 3.4.30，**不含** 3.4.32） | `/usr/lib/x86_64-linux-gnu/libstdc++.so.6` |
| 固定 libstdc++ | `libs/gcc13/libstdc++.so.6.0.32` | sha256 `6f727fd953fbd5de42548ce807bc84b5de24e756e9297411b92ec5a977249861` |
| DTK | `/public/software/compiler/dtk-26.04` | 与镜像 `dtk25042` 同代口径 |
| 编译器 | `/public/software/compiler/dtk-26.04/aillvm/bin/clang-18`，`clang version 18.0.0` | sha256 `d18b8d0ecc1e529f220eef1c5dc9c8408f017193deffc2aa45a6e0c39269c756` |
| Python | `$Q4PY` = cpython-3.10.22（`tools/activate_q4env.sh`） | 与 venv310 site-packages 共用 |

## 2. 为什么两件缺一不可

四组对照（作业 1398144 / 1398193，每组用 `/proc/self/maps` 证明实际映射的库）：

| 组合 | 6 个模块加载结果 |
|---|---|
| 裸节点 | triton/llguidance/vllm_fl 全失败（GLIBC_2.29 / 2.30 / libglog.so.1） |
| 裸节点 + 固定 libstdc++ | 仍 4/7 失败，**无一项是 GLIBCXX** |
| 容器（3.4.30）+ glog 别名 | 仅 `vllm_fl._C` 失败：`GLIBCXX_3.4.32 not found` |
| 容器 + 固定 libstdc++ | **6 模块 OK**，worker SKIP（No HIP GPUs，无卡属正常） |

结论：glibc 靠容器，GLIBCXX_3.4.32 靠固定库。

**2026-12-12 修订（重要）**：原先"把 `libglog.so.1` 做成指向 torch 旧 glog 的别名"属于
**SONAME 伪造**（实体 soname 为 `libglog.so.0`），已删除 `libs/alias/` 并在门禁中禁止复发。
现改为**真实构建**：`libs/glog1/lib64/libglog.so.1`（glog v0.6.0 源码 + 上游 CMake，
SONAME 由构建系统写入）。同批补齐 `vendor/src/msgpack/lib/libmsgpackc.so.2`
（DTK `librocblas.so.4` 的 `DT_NEEDED`，集群 DTK 未随带）。

实测（Slurm 1408176，CPU 节点、容器内）：triton/xgrammar/llguidance/torch/vllm/vllm_fl/vllm_fl._C **7/7 导入成功**；
抽掉 glog 目录的对照组精确复现 `ImportError: libglog.so.1`。

## 3. 硬性约束

1. 禁止修改超算宿主机系统库。
2. 禁止用裸节点 + 环境变量组合替代容器。
3. 运行前置固定为：`apptainer exec q4sandbox` + `LD_LIBRARY_PATH` 依次前置
   `libs/glog1/lib64`、`libs/gcc13`、`vendor/src/msgpack/lib`，再并入 torch 与 DTK 子目录。
   启动脚本 `ops/launch/start_hygon.sh` 已内置该顺序，并在 `exec` 前强制执行
   `tools/audit/abi_preflight.py`（失败 `exit 3`）。
4. 生产加载链验证对象：EngineCore、Worker、Triton、`vllm_fl._C`。
