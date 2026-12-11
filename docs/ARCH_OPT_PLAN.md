> ⚠️ 勘误（2026-12-11，30 项差异整改）：本 v1 中以下内容已作废/修正，以 docs/ARCH_OPT_PLAN_v2.md 为准：
> ① MoE 复用率公式 → 无放回 TopK（commit 19192f8）；② 权重预算 13% → 25%（v2 §2.4）；
> ③ “每层减少80次Launch”口径 → 全模型口径（launch_closure.json）；④ BF16 判据 1e-2 作废（BF16_ACCEPTANCE.md）；
> ⑤ 341 节点全在关键路径 ≠ 无并行空间（v2 §2.1）；⑥ CPM/Optuna 2.2% 仅为模型一致性（v2 §2.2）。

# Qwen4-35B-A3B / gfx936 BW TP2 架构优化方案（v1，CPU 阶段）

生成时间：2026-12-11　基线 commit：见 `git log`（本文件同一次提交）
数据来源：全部为**集群实测锚点或逐字节台账**，无外部推测参数；凡未实测项在文中标 `UNMEASURED`。

---

## 0. 结论先行

1. 用真实 config + 权重台账重建的 40 层 decode DAG，CPM 关键路径 = **7.744 ms（129.14 tok/s）**，与 Optuna 2500 轮最优 7.9196 ms（126.27 tok/s）相差 2.2%。两套完全独立的模型互证，说明基线预算可信，不是拟合出来的。
2. **关键路径覆盖全部 341 个节点**——单 token decode 在本模型里是一条纯串行链，没有任何可并行的兄弟节点。结论：靠重排、并行、通信重叠拿不到收益（`comm_stream` 开关对 makespan 影响为 0，因为 AllReduce 是严格依赖）。
3. 因此 200 tok/s 只有一条路：**降低单点成本**。把每层发射次数压到 1，模型给出 **4.824 ms / 207.31 tok/s**；压到 3 是 170.54 tok/s；压到 6 是 157.64 tok/s。
4. 全局敏感性（Saltelli-Jansen，4096 样本）排序：`fusion` S1=0.634 > `bw` 0.256 > `launch_us` 0.131 > `overlap` 0.000。**融合是唯一一阶主导变量**，与缺口归因一致（GDN 家族 780 次占 75.1%）。

---

## 1. 现状核验（本轮新增的独立校验）

| 项目 | 数值 | 来源 |
|---|---|---|
| 单卡单 token 权重读取 | 3.324e9 B | `weight_audit.json` 逐字节 |
| 权重流时间 | 3.138 ms @1059.4 GB/s | lm_head GEMV 实测锚点 |
| 发射次数 | 1038（GDN 780 / QSA 250 / head 8） | launch 普查 |
| 发射成本 | 4.0 µs/次（5 µs 实测 × 0.8） | 实测 |
| CPM makespan | 7.744 ms | 本轮 `q4_dag.py` |
| Optuna 最优 | 7.9196 ms | `b13_results.json` |
| 偏差 | 2.2%（模型略微偏快，缺 elementwise 明细） | 两模型互证 |

同时核出一处对外数字不闭合：**291,311 KV token 在 5.556 GiB 口径下复算为 291,294**，差 17 token（348 KB）。属舍入误差级别，但对外应改口径为 291,294 或标注“含 5.5563 GiB 精确值”。已在 `math_models.json` 固化，测试 `test_kv_capacity_claim_is_checkable` 会拦住回归。

---

## 2. 预算拆解与各路线收益上限

| 模块 | 当前 | 200 tok/s 预算 | 可达性判断 |
|---|---|---|---|
| 启动/调度 | 4.152 ms | 0.800 ms | 需发射次数 ≤ 200 且单次 ≤4 µs；只有持久化能做到 |
| 权重读取 | 3.138 ms | 2.900 ms | 需有效带宽 ≥ 1146 GB/s，**高于 lm_head 实测 1059.4**，只能靠减少重复读（MoE 权重复用、融合消除中间张量） |
| 逐元素 | 0.300 ms | 0.200 ms | 融合可及 |
| 其他 | 0.330 ms | 0.300 ms | 稳定 |
| 合计 | 7.920 ms | 4.200 ms | 238 tok/s |

注意右侧是**目标预算**，不是预测。权重 2.900 ms 需要 1146 GB/s，超过现有任何实测锚点；只有当 MoE 复用把 1.007e9 B 的实际读取压到 ~0.87e9 B 时才可能。这一条必须标注为“依赖 R06 复用率 ≥13%”，否则不可达。

---

## 3. 执行架构优化路线（按收益/风险排序）

### R04 算子融合（第一优先，S1 最高）

- 目标：每层发射从 26/25 压到 ≤6，模型 → 157.64 tok/s；压到 1 → 207.31 tok/s。
- 抓手顺序：① `hc_combine + RMSNorm + residual`（已核实生产 `_hc_combine_norm_kernel` 已融合，不再重复开发）② `SwiGLU`（shared expert）③ `GDN conv1d + scan`（生产 decode 已有 aiter fused 单步内核；本专项补无 aiter 回退路径）④ `QSA paged attention + o_proj`（需处理 KV 索引，风险中）。
- **发射削减口径（修正）**：P1 原写"每层 −80"是笔误——每层发射总数仅 26~31，不可能减 80。
  正确口径：全步 1038 次中 C4 80（=2 边界 ×40 层，down/up epilogue 融合）+ C5 40 + C6 40，
  目标是把全步 1038 压到 850 以下（对应每层 26→21 左右），不是"每层 −80"。
- 数学验证：SymPy 证 `y = W_d(SiLU(W_g x) ⊙ W_u x)` 的分块等价；数值侧用 BF16 逐元素差分，容差按 `2^-8` 相对误差。
- 交付：`ops/gfx936/src/fused_*.{hpp,cpp}` + 单测 + HSACO 离线产物。

### R05 Persistent Kernel（第二优先，仅 GDN 家族）

- 只对 GDN 层做，不动 QSA（QSA 250 次里含 attention 与 KV 索引，依赖复杂）。
- 分级：A 逐元素融合 → B 状态更新+输出融合 → C 单层多阶段常驻 → D 跨层（仅可行性分析）。
- 约束：常驻块数必须留出至少 1 个 CU 给 RCCL，否则集合通信饿死；跨 block 同步需硬件 barrier 支持，gfx936 上的可用性 `UNMEASURED`。
- 模型：C 方案（每层 1 次发射）计入 0.2 ms 同步开销后为 5.120 ms / 195.33 tok/s。

### R03 HIP Graph（第三优先，单独不足以过 200）

- Graph 只压单次成本、不改次数：单独用最多把 126 推到 143 附近（`joint_sim.json`）。
- 已落 `DecodeGraphRunner v2`：六元组缓存键、`StepParams` 参数改写、dirty 状态机、含 RCCL 禁单边回退、pool `UNKNOWN` 不参与准入。
- 待真机：参数改写覆盖面、RCCL 可捕获性、pool 实测大小。

### R06 BF16 MoE Grouped GEMM

- 现状：唯一锚点 106 µs@M=4 是 INT8，**不能当 BF16**。
- 复用率模型：`ρ(n) = nk / (E(1-(1-1/E)^{nk}))`，E=256、k=8 时 n=1→1.015、n=64→2.31；即单 token 时几乎无复用，只有 MTP/多 token 才有价值。
- 结论：单用户 decode 场景，MoE 的收益不在复用，而在**把 256 个专家的读取路径按 top8 紧凑化**（避免读整张表）。

### R07 RCCL 通信

- 现状：AllReduce 严格在关键路径上，`comm_stream` 开关 makespan 不变（已实测于本模型）。
- 唯一可做的：把 `o_proj` 的 AllReduce 与下一层 `qkv` 的权重预取重叠——需要权重预取独立 stream，属于 R08 范畴。

### R08 显存布局

- 0.92 下 KV 5.556 GiB / 291,294 token；HIP Graph capture pool `UNKNOWN`，必须真机回填后才能定最终并发。
- 布局动作：PLE 表保持分片（禁整表复制）、权重预转置一次、临时区按区间图着色复用。

### R09 自适应 MTP

- 盈亏平衡：d=1 时 a1 > 11.9%(Tv=0) ~ 13.2%(Tv=0.10)；d=3 时 29.4%~31.7%。
- 自适应策略：先测 a1，再按 `argmax_k R(k)` 选草稿数，k ∈ {0,1,2,3}；k=0 即关闭 MTP。
- 风险：GDN 状态与 PLE 历史在拒绝后必须回滚，需状态版本号。

---

## 4. 数学建模与自动化测试（本轮落地）

离线集群无 `simpy / ortools / z3 / SALib / scipy`（已探明），不做联网安装，改用等价自研实现，能力差异如实标注：

| 需求 | 计划工具 | 实际实现 | 差异 |
|---|---|---|---|
| 离散事件仿真 | SimPy | `des_engine.py`（heapq，资源=提交队列/设备/通信流） | 缺少 SimPy 的容器/中断语义；对本模型足够 |
| 调度求解 | OR-Tools CP-SAT | `schedule_list()` 资源约束列表调度 | 只对“单设备串行+单提交队列”证明最优；多资源一般情形未证 |
| 约束验证 | Z3 SMT | 有限网格穷举 + 闭式边界（`constraints()`） | 无法处理符号化 shape；给出反例列表 |
| 敏感性 | SALib | `sobol()` Saltelli-Jansen | 仅一阶+总效应，无二阶 |
| 数值/符号 | SciPy/SymPy | SymPy 1.14 已在；SciPy 缺 → 用二分/解析 | 无特殊函数优化器 |

测试套件 `acceptance/math/test_math_models.py`：10 项全过，含字节闭合、发射普查 1038、CPM ≤ 串行和、Sobol 指数范围、KV 口径可复算、MTP 截断几何闭式、MoE 复用率单调性。

---

## 5. 分阶段实施计划

| 阶段 | 内容 | 出口判据 | 依赖 |
|---|---|---|---|
| P1（本周） | R04 ①②：`hc_combine+RMSNorm+residual`、`SwiGLU` 融合 kernel | 离线编译通过 + BF16 差分 ≤1e-2 相对 + 发射数 −80/层 | 无 |
| P1 | R05-A/B：GDN conv+scan 融合、状态更新融合 | 同上 + 资源占用表（LDS/VGPR） | R04 经验 |
| P2 | R05-C：单层多阶段常驻 | 常驻块数留 CU 给 RCCL + 死锁检查脚本通过 | B |
| P2 | R06：BF16 MoE Grouped GEMM 生产路径 | 替换 INT8 锚点，字节流闭合 | 无 |
| P2 | Decode GEMV 小 M 路径 | 达到 lm_head 实测 1059.4 GB/s 的 ≥95% | 无 |
| P3 | R03 真机 Graph 捕获 | capture pool 实测回填、RCCL 捕获验证 | 真机授权 |
| P3 | R09 自适应 MTP | 实测 a1 后选 k，净吞吐 ≥ 关闭时 | R03 |
| P3 | R10 联合寻优 | Optuna 同时搜架构与参数，输出 Pareto + 鲁棒候选 | P1-P3 |

进入下一阶段的前置：每项必须有生产代码、独立 commit、调用链、数学/数值正确性、离线编译产物。

---

## 6. 明确的不可信项（禁止在报告中当结论用）

1. `graph host share 0.6`、`persist sync 0.2 ms`、`AR_ALPHA_US 5.0`——全部 `UNMEASURED`，只作场景参数。
2. HIP Graph capture pool 大小未知，`UNKNOWN` 不得参与准入计算。
3. 全部 MTP 接受率未实测，表中任何 tok/s 都是“给定假设下的值”。
4. MoE 106 µs@M=4 是 INT8 锚点，不得用于 BF16 预算。
5. 291,311 应改为 291,294（或标注精确 KV 字节）。
6. 2.900 ms 权重预算需要 1146 GB/s，超过所有实测锚点，属“需 R06 兑现复用率才成立”的条件目标。

---

## 7. 与 17 项准入的关系

本次不改变 17 项准入状态（仍 7/17）。本方案新增可验证项：
- A-06：DAG 与字节流闭合（已过）
- A-07：CPM/调度模型与 Optuna 模型互证（已过，2.2%）
- A-08：数学测试套件 10 项（已过）
- B-14：融合 kernel 发射数下降（待 P1 交付）
- C-06：Graph capture pool 实测（待真机）
