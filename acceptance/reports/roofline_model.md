# C06 Roofline 性能模型（gfx936 / BW1000，Qwen4-35B-A3B，TP2）

- 专项：C06 Roofline 性能模型 + 性能候选配置与回退方案
- 口径：**解析上限推算（analytical upper-bound）**，不是真机实测；`llvm-mca` 无 gfx936 调度模型（另一专项结论），离线拿不到精确周期数，本报告只用解析 Roofline + 静态 ISA 计数。
- 模型形状来源：`acceptance/model/formal_config.py`、`acceptance/memory/budget.py`（config.json `text_config` 快照，未加载权重）。
- 静态佐证来源：`acceptance/reports/hsaco_manifest.json`（25 源 / 110 内核 / 72500 指令，离线 `-O3` 修正基线）；生产库解包证据 `acceptance/evidence/hsaco_gfx936/production_libq4moe.json`。
- 机器可读指标：`acceptance/roofline/roofline_metrics.json`；可复算脚本 `acceptance/roofline/roofline_model.py`。

> 纪律：未实测的吞吐/周期/占用率一律标 **N/A（未实测）**；本报告不填估算值冒充实测。算力/带宽峰值在无公开规格时标 **N/A（无公开规格）**，不编造。

## 0. 模型基线与形状（TP2 分片后，每卡）

| 符号 | 值 | 说明 |
|---|---:|---|
| H hidden | 2048 | 隐维 |
| V vocab | 248320 | 词表 |
| L layers | 40 | 10 full-attn + 30 linear-attn |
| E experts | 256 | routed 专家数 |
| top-k | 8 | 每 token 激活专家 |
| I / Is | 512 / 512 | routed / shared 中间维 |
| Q / KV | 4096 / 512 | 16×256 / 2×256 |
| Ki / Vi | 2048 / 4096 | 线性注意力 16×128 / 32×128 |
| TP | 2 | 中间维 / 词表维 / 头维分片 |
| dtype | BF16，2 B/elem | 递归态按 config 为 FP32（4 B） |

每卡分片后：`I_p=256`、`Is_p=256`、`Q_p=2048`、`KV_p=256`、`V_p=124160`。

## 1. 硬件基准与公开规格来源

### 1.1 已引用的公开结构参数（gfx936 档案）

| 项 | 值 | 来源 |
|---|---:|---|
| CU 数 | 80 CU，4 SIMD/CU | FlagGems Hygon gfx936 档案；BoltOPs gfx936 报告（80 CU，约 64 GiB）互证 |
| wavefront 宽 | 64 lanes | 同上 |
| 驻留 wave 上限 | ≤10 wave/SIMD（理论满占用 40 wave/CU） | 同上 |
| VGPR 文件 | 192 KB / SIMD | 同上 |
| LDS | 64 KiB / CU | 同上 |

来源 URL：
- FlagGems, *Hygon optimization*：`https://flagos-ai.github.io/FlagGems/optimization/hygon/`
- BoltOPs, *Fused MoE gfx936 vs Aiter*（E256/N512/K2048/topk=8，BF116 输入输出，CUDA Graph 中位 µs）：`third_party/boltops/docs/ops/fused_moe/performance_report_qwen35_20260919.md`

### 1.2 未取得公开规格的峰值（禁止编造）

| 峰值项 | 值 | 说明 |
|---|---:|---|
| BF16/FP16 峰值算力 | **N/A（无公开规格）** | 本 64 GiB gfx936/BW1000 SKU 的公开资料未钉死每周期 FLOP / 主频 / 峰值 TFLOPS |
| FP32 峰值算力 | **N/A（无公开规格）** | 同上 |
| HBM 带宽峰值 | **N/A（无公开规格）** | HBM 代际/位宽/速率未在公开资料钉死 |
| 主频 / CU 峰值 FLOP/s | **N/A（无公开规格）** | 同上 |

> 注意：公开研报中海光早期 DCU（60–64 CU、4 通道 HBM2、最高 1 TB/s、32 GB）与本 64 GiB / 80 CU SKU **不是同一型号**，不得把 1 TB/s 带宽或早期算力套用到本模型。

### 1.3 既有离线/设备事件计时锚点（prior G4，非本专项实测，仅作静态佐证）

来自 `acceptance/evidence/20261211-003644-G4/perf.json`（device="BW"，30 次中位）：

| 探针 | 中位 ms | 有效带宽 GB/s | 备注 |
|---|---:|---:|---|
| gemv 4096×4096 | 0.0339 | 990.53 | 权重流 GEMV |
| gemv 11008×4096 | 0.0757 | 1191.94 | 权重流 GEMV |
| gdn_decode Hv32 | 0.0379 | 110.67 | 线性注意力递归步 |
| moe M1（rows1） | 83.868 | 1.60 | 单 token MoE，近 launch/延迟受限 |
| moe M8（rows4） | 85.317 | 1.59 | 同上 |
| conv1d T512 C8192 | 1.639 | 10.28 | 卷积 |

这些是**有效带宽实测代理**，不是峰值带宽；MoE M1/M8 有效带宽极低，说明 decode 小 M 下瓶颈不在带宽而在 launch/调度/串行依赖（见 §3.1、§3.3）。

## 2. 建模方法

### 2.1 公式

- 计算量：GEMM/GEMV 按 `2·M·K·N` FLOPs（乘加各计 1 FLOP）；元素wise 算子按逐元素操作计数。
- 读取量：权重 BF16 按 2 B/elem；激活/输出按 2 B；递归态按 FP32 4 B；KV 按 BF16 2 B。
- 算术强度 `AI = FLOPs / Bytes`（FLOP/Byte）。
- Roofline 理论上限：`min(PeakCompute, PeakBandwidth · AI)`。本专项 `PeakCompute`、`PeakBandwidth` 均 **N/A（无公开规格）**，故上限只给公式与归类，不给 TFLOPS/GB/s 数值。
- 瓶颈归类：
  - **compute-bound**：AI 高，算力峰值先到顶；
  - **memory-bound**：AI 低，权重/KV/状态流先到带宽顶；
  - **latency-bound**：M 极小 / grid 极小，launch、同步、串行依赖主导；
  - **occupancy-bound**：寄存器/LDS 压力压低驻留 wave，掩盖访存/计算延迟。

### 2.2 代表性调用口径

- **Decode**：每序列 1 token（M=1），按单 token 计 FLOPs/Bytes；批量 B 序列线性放大总量，单 token AI 不变。
- **Prefill**：M=批内 token 数；权重只读一次，AI 随 M 近似线性上升（见 §3.1 注）。
- 下列 Bytes 为**每卡 TP2** 口径；激活/临时张量相对权重流很小，已在备注中说明。

## 3. 核心算子逐个建模

> 表中「理论上限」一列：因峰值 N/A，统一写 `min(C_peak, B_peak·AI)`；`C_peak`/`B_peak` 见 §1.2。

### 3.1 MoE grouped GEMM（routed 8 专家 + shared + router）

| 项 | 值（每卡 TP2，单 token） |
|---|---:|
| 形状 | routed：`M=1, K=H=2048, N=2·I_p=512`（GEMM1）+ `K=I_p=256, N=H=2048`（GEMM2）；shared 同构 `Is_p=256`；router `H→E=256` |
| FLOPs | 29.36 MF（routed 25.17 + shared 3.15 + router 1.05） |
| Bytes | 28.00 MiB（routed 24.00 + shared 3.00 + router 0.75） |
| AI | **1.00 FLOP/Byte** |
| 理论上限 | `min(C_peak, B_peak·1.00)`；`C_peak`/`B_peak` N/A（无公开规格） |
| 瓶颈归类 | **memory-bound（decode 权重流）**；M=1 叠加 **latency-bound**（G4 moe_M1 有效带宽仅 1.60 GB/s） |

静态佐证（manifest `lib/q4moe_api.hip` / `moe/moe_grouped.hip`，registry-candidate，FP16 签名）：
- 9 内核；源级 ISA 3254 指令（生产 `libq4moe.so` 解包 2874 指令）；`v_mmac=0`、`v_mfma=0`、IR/元数据中无 mmac 调用点；`v_pk_fma=74`、`v_pk_mul=74`（**静态条数，仅作参考，不代表动态执行占比**，见 §5.0）；`lds=210`、`global_loads=40`；最大 VGPR 127 / SGPR 61，LDS 256 B，spill 0。
- 差距：矩阵乘走打包 FMA 标量路径、未用矩阵核（可靠证据是 `v_mmac`/`v_mfma` 计数为 0 且 IR 无 mmac 调用点；见 §5.3）；decode 下每个激活专家权重被流式读出，AI≈1.0，属带宽/延迟敏感，而非算力受限。

Prefill 注：M 增大时权重 Bytes 基本固定、FLOPs 随 M 上升，AI ≈ 1.0·M（M=128 时约 126，M=2048 时约 1626，见 `roofline_metrics.json` 复算）；大 M 下才可能转向 compute-bound。

### 3.2 Dense GEMM（QKV column / O row 投影）

| 项 | 值（每卡 TP2，单 token） |
|---|---:|
| 形状 | Q 投影 `H→Q_p=2048`；O 投影 `Q_p=2048→H` |
| FLOPs | 8.389 MF |
| Bytes | 8.000 MiB |
| AI | **1.00 FLOP/Byte** |
| 理论上限 | `min(C_peak, B_peak·1.00)`；峰值 N/A（无公开规格） |
| 瓶颈归类 | **memory-bound（decode 权重流）** |

静态佐证：离线套件内投影类 GEMM 由 `gemv/gemv_bench.hip`、`moe/moe_mlp.hip` 等朴素 FMA 内核承载；GEMV 探针 VGPR 45–59、LDS 128 B；无 `v_mmac`/`v_mfma`。差距同 §3.1：标量/打包 FMA 路径，decode 权重流受限。

### 3.3 GEMV decode（lm_head H→V）

| 项 | 值（每卡 TP2，单 token） |
|---|---:|
| 形状 | `M=1, K=H=2048, N=V_p=124160`（词表维分片） |
| FLOPs | 508.559 MF |
| Bytes | 485.000 MiB |
| AI | **1.00 FLOP/Byte** |
| 理论上限 | `min(C_peak, B_peak·1.00)`；峰值 N/A（无公开规格） |
| 瓶颈归类 | **memory-bound（单 token 最大权重流）**；末层 logits 投影常叠加 **latency-bound** |

静态佐证：G4 gemv 探针（4096×4096）有效带宽 990.53 GB/s、（11008×4096）1191.94 GB/s，为权重流 GEMV 的离线代理；manifest `lib/q4gemv_api.hip` 3 内核 VGPR 59/48/48、LDS 128 B。lm_head 权重每 token 全量读出，是 decode 单 token 最大的一次性权重流。

### 3.4 QSA（full attention，10 层）

| 上下文 L | FLOPs（单 token/卡） | KV Bytes | AI | 归类 |
|---:|---:|---:|---:|---|
| 128 | 1.049 MF | 0.125 MiB | **8.00** | memory-bound（KV 流） |
| 1024 | 8.389 MF | 1.000 MiB | **8.00** | memory-bound（KV 流） |
| 4096 | 33.554 MF | 4.000 MiB | **8.00** | memory-bound（KV 流） |

- 形状：Q `1×Q_p=2048`；GQA 2 KV 头，KV 维 `KV_p=256`；QK^T + AV 共 `4·Q_p·L` FLOPs；KV 读 `2·KV_p·L·2B`。
- 理论上限：`min(C_peak, B_peak·8.00)`；峰值 N/A（无公开规格）。
- AI=Q_p/KV_p=8.0，与 L 无关；decode 下 KV 读取主导，属 KV 带宽受限；长上下文 prefill 的 `L²` 注意力可能转向 compute-bound（待真机 profiling）。

静态佐证：`qsa/attn64.hip` 3 内核 VGPR 89/105/58、SGPR 80/85/86、LDS 0；`qsa/qsa_ops.hip` 2 内核 VGPR 44/47。无矩阵核；注意力打分/加权为朴素 FMA/规约。

### 3.5 GDN（linear-attention 递归步，30 层）

| 项 | 值（每卡 TP2，单 token） |
|---|---:|
| 形状 |  envelope：`H↔(Ki+Vi)=2048+4096` 两映射，TP2 分片 |
| FLOPs | 25.166 MF（权重包络估计，待真机核对精确投影维） |
| Bytes（权重） | 24.000 MiB |
| AI（权重） | **1.00 FLOP/Byte** |
| 递归态读写 | conv 24.0 KiB + 递归态 1.0 MiB / 序列（递归态 FP32） |
| 理论上限 | `min(C_peak, B_peak·1.00)`；峰值 N/A（无公开规格） |
| 瓶颈归类 | **memory-bound（权重流）**；递归态读写叠加状态带宽；小 M 下偏 **latency-bound** |

静态佐证：`gdn/gdn_ops.hip`、`lib/q4gdn_api.hip` decode 系列：v1 VGPR 74、v2 58、v3 59；LDS 2048 B，私有段 400 B；G4 `gdn_decode` 有效带宽 110.67 GB/s。递归态按 config `mamba_ssm_dtype=float32`，若降 BF16 可减半状态占用（精度须先验证，见候选 C06-08）。

### 3.6 RMSNorm

| 项 | 值（单 token，H=2048） |
|---|---:|
| FLOPs | 10 240（约 5·H） |
| Bytes | 12 288 B（读 H + 写 H + 权重 H，BF16） |
| AI | **0.833 FLOP/Byte** |
| 理论上限 | `min(C_peak, B_peak·0.833)`；峰值 N/A |
| 瓶颈归类 | **memory-bound / latency-bound**（元素wise，极小网格） |

静态佐证：`fuse/fuse_ops.hip` `rmsnorm_only`：275 指令，VGPR 48 / SGPR 66。无算术密度可言，瓶颈在访存与启动。

### 3.7 RoPE

| 项 | 值（单 token，Q+K 头） |
|---|---:|
| 元素数 | `Q_p+KV_p=2304` |
| FLOPs | 9 216（约 4·elem，cos/sin 乘） |
| Bytes | 9 216 B（读+写，BF16） |
| AI | **1.00 FLOP/Byte** |
| 理论上限 | `min(C_peak, B_peak·1.00)`；峰值 N/A |
| 瓶颈归类 | **memory-bound / latency-bound**（元素wise） |

静态佐证：离线套件无独立 RoPE 内核；并入 QSA/元素wise 路径，无独立静态计数（**N/A 静态**）。

### 3.8 Softmax

| 上下文 L | FLOPs | Bytes | AI | 归类 |
|---:|---:|---:|---:|---|
| 128 | 512 | 512 B | **1.00** | memory/latency-bound |
| 1024 | 4 096 | 4 096 B | **1.00** | memory/latency-bound |

- 形状：单条注意力行长度 L；max/sub/exp/sum/div 约 `4·L` FLOPs。
- 理论上限：`min(C_peak, B_peak·1.00)`；峰值 N/A。
- 静态佐证：无独立 Softmax 内核，并入 `attn64` 内核（§3.4）；无独立静态计数（**N/A 静态**）。

### 3.9 Engram / PLE n-gram 查表

| 项 | 值 |
|---|---|
| 驻留表 | 0.90 GiB/卡（待真机实测大小） |
| 单 token 计算 | 可忽略（gather + 小 FC） |
| Bytes | 按需 gather 行；不整表流读 |
| AI | **N/A（查表访问主导，无稳定算术强度）** |
| 理论上限 | 不适用；瓶颈由表查找/访存决定 |
| 瓶颈归类 | **memory-bound / lookup-bound**（表 gather、all-gather/all-reduce 通信） |

静态佐证：`ple/ple_mtp.hip` 7 内核 + `ngram_host/transfer` 2 内核，VGPR 43–47，指令 95–213；表路径含 DP all_gather 与 TP all-reduce（见 memory_audit B18/B24）。

### 3.10 MTP drafter 层（1 额外层）

| 项 | 值（每卡 TP2，单 token） |
|---|---:|
| 形状 | 一层 MoE（routed+shared）+ 一路 Q 投影 + draft verify |
| FLOPs | 37.749 MF |
| Bytes | 36.000 MiB |
| AI | **1.00 FLOP/Byte** |
| 理论上限 | `min(C_peak, B_peak·1.00)`；峰值 N/A |
| 瓶颈归类 | **memory-bound（权重流）**；verify 阶段按 draft 长度叠加 **latency-bound** |

静态佐证：`mtp/verify_multi.hip` 20 内核（套件指令最大单源 39 243 条），最高 VGPR 256 / spill 72；`fc_rows` 2 内核 VGPR 44/45；`state_v2` 1 内核 VGPR 64。verify 多候选分块是寄存器/指令膨胀首要目标（isa_audit §6.1）。

### 3.11 瓶颈归类一览

| # | 算子 | AI (FLOP/B) | 主要瓶颈 | 次要瓶颈 |
|---:|---|---:|---|---|
| 1 | MoE grouped GEMM | 1.00 | memory-bound | latency-bound（M=1） |
| 2 | Dense GEMM 投影 | 1.00 | memory-bound | — |
| 3 | GEMV decode (lm_head) | 1.00 | memory-bound | latency-bound |
| 4 | QSA full attention | 8.00 | memory-bound（KV 流） | prefill 长序列可能 compute-bound |
| 5 | GDN 递归步 | 1.00 | memory-bound | 状态带宽 / latency |
| 6 | RMSNorm | 0.833 | memory-bound | latency-bound |
| 7 | RoPE | 1.00 | memory-bound | latency-bound |
| 8 | Softmax | 1.00 | memory-bound | latency-bound |
| 9 | Engram/PLE 查表 | N/A | lookup-bound / memory-bound | 通信（all-gather/all-reduce） |
| 10 | MTP drafter | 1.00 | memory-bound | latency-bound（verify） |

> 结论：decode 形态下本模型**没有一个算子落在纯 compute-bound**；主导约束是权重/KV/状态的访存流与小 M 延迟。唯一可能转向 compute-bound 的是大 M prefill 的 MoE/GEMM 与长上下文注意力（待真机实测）。

## 4. 专项 A：`gemm_dumma` VGPR 243 对占用率的影响

### 4.1 实测静态参数（manifest，`gemm/gemm_dumma.hip`，唯一矩阵核探针）

| 项 | 值 |
|---|---:|
| 指令总数 | 1597 |
| IR 层 `llvm.amdgcn.mmac` 调用点 | **33**（2 个 K 步 × 16 片 + 1 声明，循环已展开） |
| llc 汇编后静态 `v_mmac` | **5**（循环收紧 re-roll：循环体 1 条，运行时执行 32 次） |
| VGPR / SGPR | **243** / 90 |
| LDS | 18 944 B（128×128 分块，A/B 双缓冲） |
| 私有段 / VGPR 溢出 | 0 B / 0（`vgpr_spill=0`） |
| wavefront | 64 |

> 静态 `v_mmac` 条数受 llc re-roll 影响，**不是矩阵核利用率指标**（见 §5.0）。LDS 访问在本内核走 `flat_load/store` 形式；`ds_` 计数为 0 是编译器选择，**不是 LDS 未使用或访存退化**，不得据此归类。

### 4.2 占用率推算（按 FlagGems gfx936 档案结构参数）

- 每 SIMD VGPR 文件：192 KiB = 49 152 个 32-bit VGPR；单 wave = 64 线程。
- 驻留 wave 数 = `floor(49152 / (64 · VGPR))`，并受 ≤10 wave/SIMD 上限约束。

| VGPR/线程 | 每 wave 占 VGPR | 理论驻留 wave/SIMD | 相对满占用(10) |
|---:|---:|---:|---:|
| 243（当前 dumma） | 15 552 | **3** | **30%** |
| 256（上限） | 16 384 | 3 | 30% |
| 128 | 8 192 | 6 | 60% |
| 64 | 4 096 | 12 → 封顶 10 | 100% |

- 保守括号：若 VGPR 文件按 16 384 VGPR/SIMD（64×256） tighter 预算计，243 VGPR 只能驻留 **1 wave/SIMD（10%）**。真实文件大小与占用率须真机 `waves_per_eu` 复核（**N/A 未实测**）。
- SGPR 90 占用 SGPR 文件，为次级约束；LDS 18 944 B 在 64 KiB/CU 预算内，不是当前限制项。

### 4.3 为什么 243 是占用率杀手

243 距 256 硬上限仅 13 个 VGPR，虽未 spill，但每线程占用接近寄存器天花板，单 SIMD 只能容纳 3 个驻留 wave（满占用 10）。低驻留 wave 无法掩盖访存/指令延迟，矩阵核之外的流水线空档填不满，直接压低有效算力利用率。

### 4.4 降 VGPR 的具体方向

1. **缩小 M/N 分块**：减少每线程累加器数量（累加器 VGPR 是大头）；先试 128→64/32 的输出 tile。
2. **减 K 流水级数**：A/B fragment 双缓冲从两层减一层，缩短 live range；K 循环内 fragment 复用。
3. **中间片落 LDS 而非驻留 VGPR**：必要时主动把暂存 fragment 放 LDS，用 LDS 换 VGPR（注意 64 KiB/CU 预算与 bank 冲突）。
4. **寄存器目标**：VGPR ≤128 → 6 wave/SIMD（60%）；VGPR ≤64 → 满 10 wave/SIMD。改分块后须重测 spill 与 LDS。
5. 扩分块/扩累加器前先核 VGPR/LDS 预算；当前距上限 13 VGPR，无余量。

## 5. 专项 B：矩阵核路径 vs FMA 路径的效率对比（按动态执行量，不按静态条数）

### 5.0 性能度量的正确口径（避免被静态条数误导）

**静态指令条数不是矩阵核利用率指标。** `gemm_dumma.hip` 在 -O3 下经 llc 后端：
- IR 层 `llvm.amdgcn.mmac` 调用点 = **33**（2 个 K 步 × 16 片 + 1 声明，循环已展开）；
- llc 把循环重新收紧（re-roll）后，汇编静态 `v_mmac` 仅 **5** 条——循环体 1 条 mmac，在运行时执行 32 次。

因此：
- 不同内核之间**不可用静态 `v_mmac`/`v_pk_fma` 条数直接对比**；静态计数受 re-roll、展开、向量化程度影响。
- 有效对比必须按 **IR 循环结构推出的动态执行步数**，再按 FLOP 折算（§5.2）。
- 唯一可靠的静态否定证据是**计数为 0 且 IR/元数据无调用点**：`v_mmac=0` 且 IR 无 mmac 调用点，可以判定该内核没用矩阵核；但"74 条 pk_fma 占 2.57%"这类占比**不代表动态执行占比**，仅作参考。

### 5.1 单指令算术密度（硬件能力参考，非实测吞吐）

| 指令 | 操作 | 算术密度 |
|---|---|---:|
| `v_mmac_f32_16x16x16_bf16` | 16×16×16 矩阵片，4096 MAC | **8192 FLOP/wave** |
| `v_pk_fma_f32` | 2 lane 打包 FP32 FMA | ≈2 FLOP/线程·lane（聚合 4 FLOP/inst） |
| `v_pk_mul_f32` | 2 lane 打包 FP32 乘 | ≈1 FLOP/线程·lane |
| `v_fma`（标量/向量） | 单 FMA | 2 FLOP/inst |

上表是单指令峰值算术密度的硬件上限参考；**真实 MFU/吞吐还受驻留 wave、访存带宽、调度与流水重叠约束**，不能用单指令密度直接乘出吞吐。

### 5.2 动态执行量对比（128×128 分块，约简到 K 维）

以 128×128 输出 tile、归约维 K 为例：

| 路径 | 动态执行量（IR 循环结构推得） | 单条算术 |
|---|---|---|
| FMA 版 | 输出 128·128 元素，每元素 K 次 MAC；动态 FMA ≈ `128·128·K` | 2 FLOP/FMA（lane 并行另计） |
| DUMMA mmac 版 | `(128/16)·(128/16)·(K/16) = 64·K/16` 次 mmac | 8192 FLOP/wave |

- 同一块输出的总 FLOPs 相同（`2·128·128·K`）；两条路径的"加速"等于**完成同一动态 FLOPs 所发出的动态指令数之比**，再按上表算术密度折算。
- 该比值受占用率（§4）、权重/KV 带宽、load-mma 流水重叠制约；**实际加速倍率 N/A（未实测）**，须真机 profiling。
- 静态 `v_mmac` 5 条 / 运行 32 次这一现象本身正说明：不能用汇编静态条数判断矩阵核是否被充分利用，要看动态步数与占用率。

### 5.3 生产库口径（`libq4moe.so`，解包 `.hip_fatbin`）

| 项 | 值 | 口径标注 |
|---|---:|---|
| 解包内核 | 9（1 `gemv_m1` + 8 `moe_fused<bits,batch>`） | — |
| 解码指令总数 | 2874 | 静态条数 |
| `v_pk_fma_f32` | 74（2.57%） | **静态条数，仅参考，不代表动态执行占比** |
| `v_pk_mul_f32` | 74（2.57%） | 同上，静态参考 |
| `v_pk_add_f32` | 140（4.87%） | 静态参考 |
| `v_mmac` / `v_mfma` / `v_dot` / `v_mac` | 0 / 0 / 0 / 0 | **可靠**：计数 0 且 IR/元数据无 mmac 调用点 → 未用矩阵核 |
| 签名 | FP16（`__half`） | 与 BF16 模型错配 |

- 非算术开销（静态参考）：`v_cvt_f32_f16` 160 + `v_cvt_f32_f16_sdwa` 160（FP16→FP32 转换）、`ds_bpermute_b32` 160（LDS 重排）、`v_pk_add_f32` 140 等。
- 可靠结论：该库路径**没有调用矩阵核**（mmac/mfma 计数 0 + IR 无调用点）；矩阵乘退化为打包/标量 FMA。至于每条指令换算出的算术密度差距，属 §5.1 的硬件上限参考，不等于实测加速比。

### 5.4 量化结论（修正后）

1. **度量方式**：矩阵核收益必须按动态执行步数（IR 循环结构）+ FLOP 折算评估；静态汇编条数受 llc re-roll 影响，跨内核不可比（§5.0）。
2. **硬件密度参考**：mmac 16×16×16 = 8192 FLOP/wave，打包 FMA ≈2 FLOP/线程·lane；两者单指令密度差距显著，但**实际加速比 N/A（未实测）**，受占用率/带宽/流水重叠门控。
3. **正确性前置阻断**：该库内核签名为 `__half`（FP16），而模型为 BF16；补齐 dtype 匹配与 gfx936 验收记录前，不得在 BF16 模型启用。主线矩阵能力优先对接 BoltOPs 已覆盖的 `fused_experts`，自研 `gemm_dumma` 仅作候选。

## 6. 待真机实测清单（本专项不填估算值）

- [ ] 各算子真机周期、`waves_per_eu`、占用率、LDS bank 冲突（mca 无调度模型，离线不可替代）。
- [ ] MoE/GEMM/GEMV/QSA/GDN 在真实 M 分布下的 MFU、有效带宽与瓶颈归属。
- [ ] `gemm_dumma` mmac 变体数值正确性（bf16 输入、fp32 累加、fp32 输出）与占用率实测。
- [ ] 生产 vllm_fl（Triton/FlagGems）默认 MoE 路径的 ISA/占用率 profiling；本报告静态佐证仅覆盖离线套件与 `libq4*.so` 候选。
- [ ] 递归态 FP32→BF16 精度损失与占用权衡（候选 C06-08）。
- [ ] Engram/PLE 表驻显存实测大小与 gather 访存。

## 7. 口径对照（避免混用）

| 口径 | 本报告状态 |
|---|---|
| 解析模型推算 | 本报告 Roofline 公式、AI、归类 |
| 静态 ISA 统计 | manifest 指令分布 / VGPR / SGPR / LDS / scratch |
| CPU 实测 | 算术在 CPU 单测验证（budget.py / formal_config） |
| 真机实测 | **全部 N/A（未实测）**，以真机 profiling 为准 |
