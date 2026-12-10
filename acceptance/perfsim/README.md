# acceptance/perfsim — Qwen4-35B-A3B decode 性能仿真（BW1000 / gfx936, TP2, BF16）

## 目录与复算命令

```bash
# 前置：本地 InferSim 源码位于 /home/user/InferSim（只读导入，不修改上游）
cd acceptance/perfsim

# 三档延迟预算（标准输出摘要；--json 出机器可读 JSON）
python3 qwen4_graph.py
python3 qwen4_graph.py --json --dump latency_budget.json

# 搜索矩阵：7 维剪枝 + 候选排序（本地 CPU；可走 Slurm 批量 --gres=none --cpus-per-task=8）
python3 search_matrix.py --out search_results.json

# 生产反馈闭环：MoE 激活融合等效成本前后对比
python3 feedback_sim.py
```

依赖：Python 3.10+（远端 `$Q4PY`）；仅用标准库 + 上游 InferSim 只读模块（`config/model_config.py`、`flops/flops.py`、`hardware/gpu.py`）。无 GPU/DCU 申请；纯 CPU 仿真。

## 文件清单

| 文件 | 作用 |
|---|---|
| `bw1000.py` | BW1000 硬件描述，运行时注册 `gpu_map['bw1000']`；字段逐条带来源注释；HBM 峰值带宽 N/A 显式留空 |
| `qwen4_config.json` | HF 风格模型配置（`ModelConfig` 可解析）：40 层×(3 GDN+1 QSA)、MoE 256/top-8/shared 1、QSA 16Q/2KV dim256、词表 248320、TP2 |
| `qwen4_graph.py` | 计算图：复用 InferSim 层接口，新增 N-gram 侧流 / MTP 1 层 3 草稿 / gated residual 4-stream / sampling；输出三档预算 |
| `latency_budget.md` / `.json` | 端到端延迟预算表（逐项依据类型 + 来源 + 瓶颈标记） |
| `predictions.md` | 保守/典型/理想三档 tok/s；100 tok/s 诚实判定；MoE T1/T2/T3 分档；MTP 接受率单列 |
| `search_matrix.py` / `search_results.json` | 分块×wave×LDS×MTP×HIP Graph×通信重叠×persistent×MoE 实现 剪枝与排序 |
| `feedback_sim.py` / `feedback_results.json` | 单点改动（MoE 激活融合）仿真前后对比 |
| `production_feedback.md` | 生产代码落点（文件:行号 + 改动 + 预期收益 + 风险）；未改源码声明 |

## 四档标注口径

- **实测引用**：直接引用本仓/上游历史实测值（附 evidence 或报告行号/章节）。
- **实测反推**：由实测原始记录（elements/ms、字节/时间）反推的派生量。
- **解析推算**：按形状、公式、档位假设推算；档位取值在 `qwen4_graph.py` / `search_matrix.py` 顶部集中声明。
- **N/A（无依据）**：无公开规格、无历史实测、找不到来源；缺口与缺什么见 `predictions.md` 与本 README 缺口清单。

> 纪律：找不到依据就写 N/A，禁止编造硬件效率，禁止为凑 100 tok/s 调参。

## 硬件口径要点

- 算力：单卡 122.5 / 双卡 245 TFLOPS（用户指令保守基线）；profile YAML 实测最高 314.56 TFLOPS 并列保留（245 ≈ 314.56 的 78%）。
- 显存：63.98 GiB（本仓实测 total；YAML 标称 64 GiB 并列）。
- HBM 带宽：copy ceiling 1.35 TB/s，`hc_combine_norm` 实测 1.22 TB/s（90%，BoltOPs 官方 gfx936 实测）；为 copy ceiling，非 spec 标称带宽。交叉锚点：G4 gemv 990.53 / 1191.94 GB/s。
- 互联：G5 RCCL 2.22.3 双卡，256MB 107.41 GB/s、64MB 93.06、1MB 8.21；4 KiB 小消息延迟 N/A。

## 环境前置条件（真机/容器验收）

1. 编译器：公开版 clang-17 编不了 Triton HCU 参数；**必须海光 fork clang-18**（`$DTK/aillvm/bin/clang-18`）。
2. `LD_LIBRARY_PATH` 含 `$DTK/.hyhal/rocm_smi/lib`；另需 `$DTK/hip/lib`、`$Q4LIBS`。
3. `ROCM_PATH` 目录名必须恰为 `/opt/dtk`（bind `$DTK:/opt/dtk`）。
4. 详见 `latency_budget.md §6`。

## 已知缺口（N/A 清单）

| 项 | 缺什么 |
|---|---|
| HBM spec 标称带宽 | copy ceiling 1.35 TB/s / 实测 1.22 TB/s 已有；spec 标称值与代际/位宽仍 N/A |
| 4 KiB RCCL 小消息延迟 | 小消息 all_reduce 事件计时（仅有 1/64/256 MB 锚点） |
| decode 逐元素吞吐 | 真机 norm/SiLU 内核 µs；训练 harness 0.25 ms/算子下界不可直接迁移 |
| MTP 草稿接受率 | 真机验证步接受 token 数 |
| T1/T2 MoE 实测 µs | gfx936 真机 grouped GEMM 计时；T3 仅有上游 BoltOPs 官方锚点 |
| N-gram 侧流字节/PCIe 代际 | host→device 查表结果传输量与 PCIe 代际实测 |
| 公开 active 参数口径 | 本仓逐层形状 active ≈1.13B，与 3B 营销口径未对齐（见缺口 #E2） |
