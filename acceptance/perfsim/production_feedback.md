# 结论反向输入生产代码（perfsim → 生产落点）

> 纪律：**本专项未修改任何生产算子源码**。以下为仿真结论与建议落点；改动是否落地、收益大小由生产侧真机 profiling 核对。仿真脚本：`feedback_sim.py`；前后对比：`feedback_results.json`。

## 1. 选取的最大收益点

典型档预算第一大项是 **Kernel launch（6.09 ms，占 47.5%）**，第二是 MoE/权重流（2.35 ms）。在不改调度框架的前提下，单点收益最大、可在算子层落地的改动是：

**MoE routed/shared SiLU 激活 + residual add 融合**：消除 512-wide 激活中间张量的写+读往返，每层少 2 次 launch（routed 激活 1 + shared 激活 1）。

### 仿真前后对比（typical 档，未改源码，等效成本入模）

| 指标 | 基线 | 融合后 | 差异 |
|---|---:|---:|---:|
| 单 token 耗时 | 12.8193 ms | 12.3193 ms | **-0.500 ms** |
| 单用户 tok/s | 78.01 | 81.17 | **+3.16 tok/s** |
| launch 数 | 1218/step | 1138/step | -80/step |
| launch 耗时 | 6.090 ms | 5.690 ms | -0.400 ms |
| 逐元素耗时 | 0.300 ms | 0.200 ms | -0.100 ms |

> 注：该融合只消掉激活往返与 80 次 launch，**不改变权重流字节数**；典型档 100 tok/s 缺口仍主要靠 HIP Graph + 权重流带宽 + 通信重叠补齐（见 `predictions.md §2`）。

## 2. 生产代码落点

### 2.1 MoE 激活融合（主落点）

| 项 | 内容 |
|---|---|
| 文件:行号 | `ops/gfx906/src/moe/moe_mlp.hip:32`（`act_mid_a`：SiLU 后独立写 512-wide `mid`）；`:40`（`down_a`：回读 `mid`）；目标落点 `:68`（`mlp_fused`，单 CTA 激活在 LDS） |
| 改什么 | 把 routed/shared 的 SiLU(gate)·up 与 residual add 合入 `mlp_fused` 路径：激活中间量留在 LDS/寄存器，不回写全局 `mid`；shared 专家走同一融合路径 |
| 预期收益 | 每层 -2 launch（全模型 -80/step）；消除一次 512-wide 激活张量写+读往返；仿真 -0.50 ms/token、+3.16 tok/s（typical） |
| 风险 | ① 融合后 CTA 寄存器/LDS 压力上升，可能压 occupancy（block256×wave16 已在搜索矩阵淘汰）；② SiLU 中间量 dtype 精度需对齐（现 `float mid`）；③ 专家分布不均时单 CTA 负载失衡；④ 需真机 rocProfiler 核对 launch 数与中间张量峰值不突破 0.388 GiB 上限 |

### 2.2 既有融合 op 复用点

| 项 | 内容 |
|---|---|
| 文件:行号 | `ops/gfx906/src/fuse/fuse_ops.hip:131`（`silu_only`）、`:137`（`combine_only`）；目标 `:143`（`hc_fused`：1 CTA 一次读完 x/z/w/g，只写 y） |
| 改什么 | HC/gated residual 路径的 RMSNorm→SiLU→gate mix 已在 `hc_fused` 有融合实现；将 MoE 侧激活对齐到该模式，避免新增分段 kernel |
| 预期收益 | 与 2.1 同源，减少 norm/激活独立 launch；逐元素往返减少 |
| 风险 | 同 2.1；门控 4-stream rank-256 的中间量占用需单独核对 |

### 2.3 N-gram 侧流预取（配套项，非本次仿真改动）

| 项 | 内容 |
|---|---|
| 文件:行号 | `ops/gfx906/src/ple/ngram_transfer.hip:52`、`:58`（`hipMemcpy` + `hipDeviceSynchronize` / 事件记录） |
| 改什么 | 查表结果传输改双缓冲预取 + 事件流水，与 decode 计算重叠；禁止逐层同步往返（预算表 §3 边界：单次往返 >50 µs 进入危险区） |
| 预期收益 | 消除 N-gram 串行 PCIe 往返的关键路径占用；传输字节数与 PCIe 代际当前 N/A，需先补 `hipMemcpy` 事件计时 |
| 风险 | host 表 pinned 内存占用；预取窗口与 draft 调度耦合；预取失效时回退路径 |

### 2.4 调度/图捕获集成点（编排侧）

| 项 | 内容 |
|---|---|
| 文件:行号 | `runtime/q4runtime/controller.py:56`（`start` 进程/任务启动路径）；内核派发侧 `ops/gfx906/src/lib/q4moe_api.hip`、`q4gdn_api.hip`、`q4gemv_api.hip` |
| 改什么 | 在稳定 shapes 的 decode step 上做 HIP Graph 捕获/重放；通信-计算重叠在编排层把 AllReduce 发入独立流并与 MoE 计算流水 |
| 预期收益 | 把单次 launch 压到 3–5 µs 档（预算表 §4 硬结论：<8.21 µs/launch 是 10 ms SLO 的必要条件）；通信 80 次/step 藏入临界路径 |
| 风险 | 图捕获对动态 shape/top-k 专家集合敏感；MTP 草稿位置变化需重新捕获；当前仓库内未见 graph 捕获实现，属新增项 |

## 3. 未改源码声明

- 本专项未编辑 `ops/`、`runtime/`、`src/` 下任何生产源码；未改 InferSim 上游文件；上述行号为远端仓库当前快照静态定位，落地前需对照目标 commit 复核。
- 仿真等效成本（launch -80、逐元素 -0.1 ms）为解析假设，不等同真机实测；收益数字需在 gfx936 真机用 rocProfiler / hipEvents 复测回填。

## 2026-12-11 R08 + BF16 修正（commit 17361e2 / b938ad8）

| 生产代码变化 | Launch 影响 | 已接线 | 需回写的模型 |
| --- | --- | --- | --- |
| GDN decode 合 conv1d+scan 为 1 次发射 | 每层 −1，30 层 −30/step | 是（Q4_GDN_FUSED） | launch_census、q4_dag、DES、Roofline |
| MoE up_gate_silu + down_premult 配对 | 每层 6→2，−160/step | 否（内核就绪） | 暂不计入，待 dispatch |
| hc up_gate_mix + down_silu | 每层 4→2，−80/step | 是（Q4_HC_FUSED） | launch_census、q4_dag |
| from_f NaN 直通 | 无（正确性修复） | 是 | 数值判据文档 |
