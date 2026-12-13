#!/usr/bin/env python3
"""patch_ledger_t.py — 第十三段台账：五处修正 + 数学工具实战 + R 编号统一。幂等。"""
from pathlib import Path

p = Path("docs/MASTER_TASK_LEDGER.md")
s = p.read_text()
if "## T. 2026-12-11 第十三段（五处修正" in s:
    print("skip")
    raise SystemExit(0)

# Q 段标题：R08 -> R04/R05（编号统一）
s = s.replace("## Q. 2026-12-11 第十段（R08 GDN conv1d+scan 闭环 / BF16 NaN 修正 / 资源约束表）",
              "## Q. 2026-12-11 第十段（**R04/R05** GDN conv1d+scan 闭环 / BF16 NaN 修正 / 资源约束表；原误标 R08）", 1)

s += """
## T. 2026-12-11 第十三段（五处修正 + 数学工具实战求解 + R 编号统一）

### T.1 MTP 数学模型修正（用户复算指正，已改源码）

- E[N] 改为几何和 Σ_{i=0..k} a^i：k=4,a=0.7 → **2.7731**（旧 1+a·k 给 3.8 作废）。
  用户复算"13.691 ms → 202.55 tok/s"经脚本复核确认（`mtp_model_v3.py` user_check）。
- verify 发射模型改正：批量前向下 GEMM/逐元素一次 launch 吃 T 个 token，
  只有因果 conv 与递推 scan 逐 token 串行 → GDN verify 无 C=330+30T，有 C=360。
- **C2 真实收益 = 30(T−1) 次发射**：k=4 时 0.48 ms/step(4µs) / 0.288(2.4µs)，
  折 0.104 ms/token（旧口径 4.32 ms/step、3.388 ms/token 高估 15~33 倍，作废）。
- 盈亏平衡 a*（scipy 求根，verify 与基线同 Graph 档）：

| 基线 | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| F_off (6.7596ms) | 0.166 | 0.251 | 0.323 | 0.384 |
| F_on40 (5.5628ms) | 0.193 | 0.289 | 0.368 | 0.431 |
| F_on60 (4.9644ms) | 0.211 | 0.314 | 0.396 | 0.461 |

- MTP 修正预测（T_DRAFT=0.7，graph 40%）：k=1 256.2 / k=2 286.8 / k=3 293.4 /
  k=4 287.8 tok/s @a=0.7；@a=0.5 依次 226.1/229.2/217.1/201.1。T_DRAFT 与 a 均 UNMEASURED。
- R09 自适应 MTP 控制器初版（EWMA+安全边际+滞回）在 AR(1) 轨迹上：
  adaptive **241.45** tok/s vs 固定 k 最优 231.64（k=2）、211.02（k=4）。控制器已跑通，待真机接受率接入。

### T.2 三基线（整改第 3 条；`baselines_v3.py`，家族分解自洽口径）

| 基线 | 发射数 | per_us | total | tok/s |
|---|---|---|---|---|
| P 已接线（现状可宣称） | 1108 | 4.0 | 8.1996 ms | **121.96** |
| F 全接线 Graph 关 | 748 | 4.0 | 6.7596 ms | **147.94** |
| F 全接线 Graph 40% | 748 | 2.4 | 5.5628 ms | **179.77** |
| F 全接线 Graph 60%（目标档） | 748 | 1.6 | 4.9644 ms | **201.43** |

- 748 = GDN 11×30 + QSA 25×10 + MoE 4×40 + head 8。CP-SAT 独立求解给出
  **OPTIMAL n=748**，与解析一致（互证）。
- 旧"193.09 = 关 Graph"的归属错误已纠正：那是 40% Graph + MoE 未接线的混合行。
- 口径遗留：1218(pre)/1038(post)/1108(台账)/1008(post已接线) 四口径并存，
  与家族分解 748 的闭合关系**仍待生产图逐算子核对**（列入 30 项整改，不标 PASS）。

### T.3 带宽预算：必要 vs 充分（整改第 4 条；`budget_v3.py`）

- 权重流在 1.35 TB/s 下的最短时间 2.462 ms；200 tok/s 允许的不可隐藏开销
  **≤ 2.538 ms**。用户示例复核：h=1.5ms → 窗口 3.5ms → 需 949.7 GB/s（脚本复现一致）。
- 充分条件逐基线（总时长 = 权重最短 + 发射 + elem + other + comm + state + sampling）：

| 基线 | 不可隐藏开销 | 总时长下界 | tok/s | 200 判定 |
|---|---|---|---|---|
| P 无重叠 | 8.760 ms | 11.222 | 89.1 | 不可达 |
| P 重叠 | 5.160 | 7.622 | 131.2 | 不可达 |
| F_748 无重叠 | 7.320 | 9.782 | 102.2 | 不可达 |
| F_748 重叠 | 3.720 | 6.182 | 161.8 | 不可达 |
| F_748 g40 重叠 | 2.523 | 4.985 | 200.6 | **可达（前提全成立）** |
| F_748 g60 重叠 | 1.924 | 4.387 | 228.0 | 可达 |

- **结论：200 tok/s 的充分条件 = 全部内核接线 + Graph ≥40% 折扣成立 + RCCL 通信
  全重叠，三者缺一不可。** 通信不重叠时即使全接线也只有 161.8（F 行），
  这正是 R07 必须启动的量化理由（AR 15µs×160 次 = 2.4 ms + MoE a2a 1.2 ms 串行项）。

### T.4 数学工具实战（整改第 5/6 条；全部真跑，非冒烟）

| 工具 | 问题 | 结果 |
|---|---|---|
| OR-Tools CP-SAT | S1 融合分组最优（VGPR/LDS 硬约束） | **OPTIMAL n=748**（Bconv_11+grouped_4+census_25），与解析互证 |
| OR-Tools CP-SAT | S2 双 Rank 40 层 + AR 重叠调度 | OPTIMAL makespan：P 7.88 / F 6.44 / g40 5.24 / g60 4.64 ms |
| Z3 | conv_scan 索引/形状 20 项证明 | **全 PASS**（S 行覆盖、q/k/v 通道上界、quad 同行、写者唯一、全缓冲无 OOB） |
| SALib Sobol | 9 参数 20480 行全局敏感性 | 单 token 主导：launch_us 0.452 / graph_share 0.367 / gdn_variant 0.155；MTP 主导：accept_a 0.836 |
| SimPy | 双 Rank 2000 token 离散事件 | 与解析互验（F_off 重叠 147.97 vs 解析 147.94）；无重叠损失 11~22 tok/s |
| SciPy | a* 求根、带宽充分条件求解 | 见 T.1/T.3 |
| Hypothesis | conv_scan 映射/覆盖/quad 归并属性 | 3 项 PASS（20000/5000/2000 例；两次 __shfl_xor 合成整行点积复验） |
| OR-Tools CP-SAT | R08 层内缓冲复用 | OPTIMAL：静态 2.06 MiB → 复用峰值 0.99 MiB（省 1.07 MiB）；KV 池：余量 5.92 GiB → 单序列 310,117 token |

### T.5 R01~R11 编号统一（整改第 8 条）

- GDN conv1d+scan 归 **R04/R05**（Q 段标题与 commit 17361e2 的描述已勘误）。
- **R08 = 显存布局与生命周期**（本轮启动：mem_reuse 求解器 + KV 池核算）。
- **R07 = RCCL 通信**（本轮启动：budget 通信项 + SimPy 双 Rank + CP-SAT 重叠调度；
  分块归约与真机双 Rank 验证仍待 GPU）。
- **R09 = 自适应 MTP**（本轮启动：控制器初版 + AR(1) 轨迹仿真）。
- 生产发射数 1108 为静态推导口径，非 profiler 实测；Profiler 实测列为真机准入项。

### T.6 状态与口径

- 17 项准入维持 **7/17**，不提前标 PASS；G0-G9 仅 CPU 侧。
- 208.56 / 277.56 两数作废；新的可宣称数字以 T.2 表为准，全部标 PREDICTED。
- 本轮文件：`baselines_v3`、`mtp_model_v3`、`budget_v3`、`cp_sat_schedule`、
  `sobol_arch`、`simpy_tp2`、`mem_reuse`（perfsim）；`z3_conv_scan_proof`、
  `htest_conv_scan`（math）；cfgdn_semantics 二次修正。
"""
p.write_text(s)
print("patched")
