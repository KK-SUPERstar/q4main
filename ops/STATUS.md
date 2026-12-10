# Qwen4 海光适配 · 16 板块研发状态

更新：2026-12-09 第三轮。平台：超算 gfx906（研发），gfx936（生产目标，未上机）。
状态口径以实际证据为准：BASELINE ≠ OPTIMIZED，PORTED ≠ HW_VERIFIED，NO_GAIN 必须带证据。

## 卡时账本

| 日期 | 作业 | 内容 | 卡时 |
|---|---|---|---|
| 2026-12-09 | 130658752 | 真实形状 GEMV+MoE 首轮 | 43 s |
| 2026-12-09 | 130658916 | Array 3 任务（GEMV 定型 / MoE gate_up / down） | 48 s |
| 2026-12-09 | 130660052 | Array 3 任务（GDN / QSA / 融合）首轮 | 17 s |
| 2026-12-09 | 130660163 | 同上，修复后重跑 | 15 s |
| 2026-12-09 | 130660317 | 同上，二轮修复 | 13 s |
| 2026-12-09 | 130661060 | Array 8 任务，`GROUPS` 与 bash 内建冲突 -> rc=127 | 11 s（废） |
| 2026-12-09 | 130661129 | Array 8 任务，漏 source env.sh -> 无设备 | 20 s（废） |
| 2026-12-09 | 130661167 | Array 8 任务（attn64/ple_mtp/router_diag/moe_mlp ×2） | 28 s |
| 2026-12-09 | 130661318 | Array 4 任务（router_v2/fc_rows ×2） | 5 s |
| 2026-12-09 | 130661634 | Array 6 任务（MTP ssm/verify/reject × 普通/压力） | 10 s |
| | | **累计** | **210 s = 0.0583 DCU·h** |

编译全部在 login01（CPU 节点）完成，未占卡。作业结束即释放，无空闲驻留。
数组并发上限 2–4，单任务硬超时 6–8 min，分区 `kshdnormal`。
两次废作业共 31 s，原因已在 `r7.sbatch` / `r8.sbatch` 模板中固化修复。

## 板块状态

| 编号 | 板块 | 状态 | 关键证据 |
|---|---|---|---|
| A01 | DCU 硬件能力 | BASELINE | 64 CU / 15.98 GiB / launch 3.04 µs / **warpSize=64**；频率功耗 UNMEASURABLE |
| A02 | CPU、NUMA、存储 | BASELINE | NUMA dist 20/36 |
| A03 | HBM 及 PCIe | BASELINE | D2D 645 / copy 661 / read 721 / write 644 GB/s；H2D 13.0 / D2H 14.1 |
| A04 | 编译器及 ISA | **OPTIMIZING** | dcc 26.04.0 / clang 17；gfx936 目标编译 rc=0；**wave64 是硬约束，按 32 lane 写的 warp 代码会 VMFault** |
| B01 | FP16 GEMM/GEMV | **OPTIMIZED** | 15 真实形状 2.9577 ms vs hipBLAS 26.8232 ms（9.07×） |
| B02 | 基础算子及 HC | BASELINE | RMSNorm+SiLU+gate 融合 30.0 µs vs 37.1 µs（1.24×），误差 0 |
| B03 | MoE Router | **OPTIMIZED** | 完整路由 260.6 → **21.87 µs（11.9×）**；dot 8.08 µs / 130 GB/s，top-8 14.33 µs |
| B04 | MoE Experts | **OPTIMIZED** | gate_up M=1 51.1 µs（2.06×）；down 32.8 µs（3.80×）；**MLP 全融合实测慢 62%，不做** |
| B05 | Gated DeltaNet | **OPTIMIZING** | decode 664.1→53.8 µs（12.3×），误差 5.96e-08；conv1d 66 GB/s 受布局限制 |
| B06 | QSA 及 Attention | **OPTIMIZING** | indexer T=32/B=8192 462 µs；sparse attn 已跑通（192.8–746 µs，split-K4 3.8×），1.4–1.6 GB/s 是结构上限 |
| C01 | 专家缓存及 Offload | **NO_GAIN**（gfx906） | 重叠 1.5%，copy:compute 11.8:1；gfx936 待重测 |
| C02 | N-gram 及 PLE | **OPTIMIZING** | 查表 wave/行 4.39–6.38 µs（9–17.6×）；gate×conv 融合 1.46–1.49×（353 GB/s） |
| C03 | 原生执行链及 Graph | **NO_GAIN**（gfx906） | 8 算子链 replay 1.027×，kernel 时间 ≫ launch 开销 |
| C04 | MTP（P0） | **OPTIMIZING** | fc 20.7×；SSM 多槽 K=4 +22%（L2 工作集）、显存 +300 MiB、回滚 0 成本；verify 只 1.53×（寄存器 spill，待模板化）；rejection 融合负收益 |
| D01 | 多卡通信 | **BLOCKED** | 无多卡资源授权 |
| D02 | 完整模型及服务 | **BLOCKED** | 无 gfx936 真机与完整模型授权 |

## 已确认的硬事实（跨板块通用）

1. **gfx906 是 wave64**。任何"每 warp 32 lane"的假设都会导致错误结果或
   VMFault，尤其配合 `if (lane_slot >= total) return` + 全 mask shuffle。
   正确做法：`__lane_id()`、全 wave `__shfl_xor`、永不提前 return。
2. **带宽上限由布局决定，不由算式决定**。同为 4-tap depthwise conv：
   GDN conv1d（单流、跨 16 KiB stride）66 GB/s；PLE gate×conv（四流顺序）
   353 GB/s。差 5 倍，与 kernel 质量无关。
3. **融合只在实现吃满带宽后才有意义**。MTP fc 朴素版融合是 −5%，
   rowvec 版融合是 +19%。先量带宽利用率，再谈融合。
4. **中间张量小于 L2 时，融合基本无收益**。MoE MLP 的 2 KiB 中间值本来就在
   L2，全融合反而损失并行度（−62%）。

## BLOCKED 明细

- **D01/D02**：无授权资源。
- **QSA sparse attention 的进一步提速**：不是 BLOCKED，是结构上限——每 key
  必须做一次全 wave 归约，shuffle 串行。要突破需 mfma 或 key-parallel 重排，
  属于架构级改写，已记录不继续调参。

## 统一优化注册与自动放行（新增）

`ops/common/opt_registry.py` + `ops/common/test_opt_registry.py`（9 组 24 项断言全 PASS）。

- 已登记 **14 项**，覆盖 B01/B03/B04/B05/B06/C02/C03/C04 八个板块。
- 每项记录：status / hw / preconditions / correctness / speedup（必须写基线）/ default_policy / fallback / acceptance。
- 四态：EXPERIMENTAL → BENCH_VERIFIED → HW_VERIFIED→（或）REJECTED（终态，即使 policy=ON 也不开）。
- **自动放行**：某架构 acceptance 完整 → 即使 default_policy 是 OFF 也自动启用，reason 写 `auto-promoted`，无需手改启动参数。
- **反向告警**：验收通过却被关闭 → 写入 warnings，并由回归测试覆盖。
- **调用验证**：`assert_effective()` 只认 `enabled 且 calls>0`，开关开着但从未进入优化路径一律算未启用。
- 启动日志逐条输出 arch/warpSize/cu/dtype/tp，以及每项的 ON|off、status、backend、reason。

**未完成**：还没接进 vLLM 启动路径；gfx936 acceptance 全 False（未上机），
因此 gfx936 上不会有任何功能被自动提升；`detect()` 的架构探测仅基于 hy-smi 输出匹配。

## 与生产实现的对照缺口（重要）

GEMV 的 9.07× 是相对 `hipblasGemmEx(m=1)`。Qwen4 生产侧是 Triton 融合 kernel，
gfx906 超算节点无 torch/triton，无法同机对照。所有算子级收益都**不能**直接
换算成端到端加速，真实对照只能在 gfx936 真机上做。

## 架构隔离

```
ops/common/     跨架构共用：真实形状清单 qwen4_shapes.txt
ops/gfx906/     源码、编译脚本、实测结果（gdn/qsa/fuse/gemv/moe/ple/mtp/diag/bench）
ops/gfx936/     目标架构编译产物与参数（仅 README，无 HSACO）
```
禁止跨架构复用 HSACO / 动态库。`gemv_dispatch.h` 的阈值与各 kernel 的 grid 配置
是 gfx906 实测值，gfx936 必须重测。

## 与生产主线的边界

`ops/` 为旁路目录，不参与 vLLM 构建，不改变 TP1/TP2 执行路径。
冻结 tag `freeze-20261209-singlecard-ready` 未改动。
