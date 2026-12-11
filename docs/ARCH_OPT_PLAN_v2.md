# ARCH_OPT_PLAN v2 —— 架构优化实施方案（2026-12-11 差异整改后）

> **定位**：v1（`docs/ARCH_OPT_PLAN.md`）是阶段性成果，**不得以 v1 替换或缩减原始总纲**。
> 本 v2 按《30 项差异整改指令》重写，R01～R11 与全部强制约束继续有效。
> 口径铁律：GPU/DCU 侧数字一律标注「仿真预测」；「实测」只指华中超算 [REDACTED_CLUSTER] 分区
> CPU 侧真实测量。单用户速度与多用户聚合吞吐分开；TP2 两卡跑同一请求严禁乘 2。

---

## 一、整改执行状态（30 项，逐项）

| # | 整改要求 | 状态 | 证据 / 去向 |
| --- | --- | --- | --- |
| 1 | R01 DAG 重审计，拆分算子内部依赖/专家并行/预取/双 Rank/提交队列 | 进行中 | §3.1，P2 建模 |
| 2 | R02 逐层逐算子 Roofline | 进行中 | §3.2，P2 |
| 3 | 数学软件离线 wheel（OR-Tools/Z3/SimPy/SALib 等） | **完成** | commit `19192f8`，`vendor/wheels/SHA256SUMS` |
| 4 | 自研工具只作基线，不称等价于完整求解器 | **完成** | §3.4 |
| 5 | 双卡/CU/HBM/LDS/通信/提交队列资源约束模型 | 进行中 | `res_opt.json` 已有，CP-SAT 待接入 |
| 6 | 形式化索引验证、符号 Shape、随机属性测试、反例数据库 | 进行中 | 反例库已建（0001/0002），Z3 冒烟通过 |
| 7 | 2.2% 只作模型一致性，不作硬件可信证明 | **完成** | §2.2 |
| 8 | 5µs/4µs 无实测证据则标 UNMEASURED | **完成** | commit `19192f8` |
| 9 | MoE 复用率公式修正（单 token = 1） | **完成** | commit `19192f8`，§2.3 |
| 10 | 权重预算 25% 而非 13% | **完成** | §2.4 |
| 11 | 发射口径统一（全模型/每层/每 Rank/每 Step） | **完成** | `launch_closure.json`，§2.5 |
| 12 | 6/3/1 发射方案延迟预算逐项闭合 | **完成** | `launch_closure.json`，§2.5 |
| 13 | BF16 判据统一 2⁻⁸，加近零绝对误差与 GDN 长序列 | **完成** | `docs/BF16_ACCEPTANCE.md` |
| 14 | Sobol 参数范围依据/总效应/交互/不确定性 | **完成** | `sobol_arch.json`（9 参数 20480 行，S1/ST/置信，`a1744ec`） |
| 15 | Decode Dispatcher + 静态执行计划 + 回退路径 + ModelRunner 接线 | 排期 | §4，P2 |
| 16 | HIP Graph、固定地址参数缓冲、GPU 原生调度、融合、Persistent | 进行中 | Graph v3 设计就绪，接线 P2 |
| 17 | GDN A/B/C 继续；MoE 持久化与 GPU 工作队列可行性研究 | 进行中 | A/B/C 内核已交付；MoE 持久化排 P2 |
| 18 | BF16 MoE GEMM/Decode GEMV/QSA/PLE/Engram/GPU Sampling 研究或实现，淘汰需留据 | 进行中 | MoE/GEMV 已交付；其余 P2，淘汰记录入 LEDGER |
| 19 | 张量生命周期分析器、区间图着色、显存复用求解器 | **完成（首版）** | `mem_reuse.json` CP-SAT OPTIMAL：2.06→0.99 MiB；KV 池 310,117 token |
| 20 | R09 MTP 自适应控制器 + KV/GDN/PLE 提交/回滚验证 | 排期 | P2/P3 |
| 21 | B-2/B-3/B-4、T2/T3 区间模型、7ms 缺口定量分析 | 进行中 | P2 |
| 22 | 新 DAG/DES/约束/Roofline/融合分组/敏感性接入 Optuna | 排期 | P3 |
| 23 | 联合搜索（p50/p99/显存/吞吐/鲁棒） | 排期 | P3 |
| 24 | Pareto 最优集/最优界/求解状态/合法性证明/反例输出 | 排期 | P3 |
| 25 | 最优方案落生产代码 + Dispatch 后再仿真搜索 | 排期 | 每算子闭环 §5 |
| 26 | 原始文档逐条映射表 | **完成** | `docs/REQ_TRACE_MATRIX.md` |
| 27 | 历史任务纳入 LEDGER，已有实现不重复开发 | **完成** | `docs/RECTIFICATION_LEDGER.md` + MASTER 台账 |
| 28 | 10000 轮结果/饱和分析/独立真机 Benchmark/17 项准入 | 进行中 | 万轮已饱和；准入仍 7/17 |
| 29 | 0.92/0.95/ABI/BF16 精度/TP2/OpenAI API 兼容；禁虚拟登记显存、禁静默降级 | **完成** | §6 强制约束 |
| 30 | main 提交 v2 + 继续实际研发 | **完成（本轮）** | 本文件 + `19192f8` 等 |

---

## 二、数学模型修正（六处，全部落地）

### 2.1 串行 DAG ≠ 无并行空间

v1 的 341 节点/340 边 DAG 全部落在同一关键路径，**只能说明第一版建模粒度（算子级、单流）下该图是串行的**，不构成"Qwen4 decode 不存在并行性"的任何证明。判定成立范围：

- 未建模：算子内部 tile 并行、路由专家与共享专家并行、权重预取、双 Rank 独立操作、
  GPU 提交队列与 RCCL 资源、GDN 各 head 之间的天然并行（32 个 v head 互不依赖）。
- 整改：R01 v2 按四个粒度分层重建（算子级 → 节点内张量级 → 专家级 → tile 级），
  显式引入两类资源（HBM 带宽、SM/CU 占用）与双 Rank 提交队列；用 CP-SAT 求合法
  调度，用 CP（关键路径）验证下界。结论将以"在 XX 粒度下存在/不存在并行收益"的形式给出。

### 2.2 两模型 2.2% 差异 = 一致性，不是硬件验证

CPM 129.14 tok/s 与 Optuna 126.27 tok/s 共享：1038 次 launch、相同权重字节量、
相同带宽假设、相同启动成本假设。**它们只互相验证模型实现，不验证硬件**。
本文所有 tok/s 一律带「仿真预测」标签；真机锚点另行定义（§7）。

### 2.3 MoE 专家复用率（已修，commit `19192f8`）

TopK 单 token 选择 k 个**不同**专家，n 个独立 token 的权重读放大率：

\[
\rho(n)=\frac{nk}{E\left[1-(1-k/E)^{n}\right]}
\]

- n=1：\(\rho=1\)（旧公式 \(1-(1-1/E)^{nk}\) 给 1.015，与机制矛盾）。
- 单调不减；测试 `test_math_models.py::test_moe_reuse_ratio_bounds` 已按新式 PASS。

### 2.4 权重读取预算（已修：25%，非 13%）

\[
D_{\text{target}}=1059.4\times 0.0029 = 3.07226\ \text{GB}
\]

\[
\Delta = 3.324 - 3.07226 = 0.25174\ \text{GB}
\]

MoE 权重读取 1.007 GB 全部承担时：\(0.25174/1.007 \approx 25\%\)。提高有效带宽是另一条独立技术路线，两者可叠加，**不得再把预算改善全部押在 MoE 复用上**。
664.8 GB/s（3.324 GB÷5 ms）只是 200 tok/s 的**必要条件**，不是单独验收判据；
充分条件见 §7 预算分解（`budget_v3.py`：不可隐藏开销 ≤ 2.538 ms 且权重流按
1.35 TB/s 完成 2.462 ms，两者同时成立才可达）。

### 2.5 发射口径与闭合预算（已修）

- 每层 26/25 次与"每层减少 80 次"矛盾 → 统一口径：**全模型每 step（TP2 每 Rank）**。
- 已接线（CPU 侧已验证接线，真机未跑）：`1218 − 80(hc) − 30(GDN) = 1108`；
  仿真口径 1038 仅参考，两者分列。
- 闭合预算（4µs 为 UNMEASURED 解析假设）：

| 方案 | 全模型发射 | launch 成本 | 相对 1218 节省 |
| --- | --- | --- | --- |
| 现状 | 1218 | 4.872 ms | — |
| 融合 6/层 | 40×6+8 = 248 | 0.992 ms | 3.880 ms |
| 3/层 | 128 | 0.512 ms | 4.360 ms |
| 1/层 persistent | 48 | 0.192 ms | 4.680 ms |

- v1"只减 1.4 ms"的不闭合来源：联合仿真的总延迟下降（7.92→4.843 ms）=
  launch 节省 + 带宽达成率变化 + 调度项，三者必须逐项列出。
  **4.843 ms / C+Graph 预测已作废**（C 级跨步收益在普通 decode 下为 0，
  见 `joint_sim.json` invalid_rows 与台账 S 段）；有效下界以 `baselines_v3.json` 为准：
  P 已接线 8.1996 ms / F_off 6.7596 / F_on40 5.5628 / F_on60 4.9644 ms（全部 PREDICTED）。

### 2.6 BF16 数值判据（已修，见 `docs/BF16_ACCEPTANCE.md`）

- 统一 2⁻⁸ = 0.00390625，禁止无证明放宽到 1e-2；近零输出绝对误差条款 1e-4；
- GDN 长序列 128/512/2048 状态 ≤ 1e-3 且无增长趋势；
- RMSNorm 含归约，**"零风险"表述废除**，需 10 组随机差分；
- `moe_down_premult` 旧口径（≤1e-2）作废，按新判据重测 L1/L2 后恢复状态。

---

## 三、数学建模能力补齐（R01/R02/R11）

### 3.1 R01 v2：分层 DAG

| 层 | 粒度 | 节点规模估计 | 用途 |
| --- | --- | --- | --- |
| L0 | 算子级（现 341 节点） | 341 | 与 v1 兼容、CPM 复核 |
| L1 | 节点内张量级 | ~2k | 融合分组、依赖分析 |
| L2 | 专家级（MoE 8 路由 + 1 共享） | ~5k | 专家并行、负载均衡 |
| L3 | tile 级 + 双 Rank + 预取 + 通信资源 | ~20k | 资源约束调度、重叠求解 |

L3 的资源集合：每 Rank 的 CU/HBM/LDS/提交队列 + 双卡互联带宽 + 主机提交线程。
CP-SAT 求合法调度与最优 makespan，CP 验证关键路径下界一致。

### 3.2 R02 v2：逐算子 Roofline

字段：FLOPs / 算术强度 / HBM 读字节 / LDS 流量 / 计算上界 / 带宽上界 / 实测锚点 /
资源占用 / 是否 UNMEASURED。以现有 8 个锚点（HBM copy 1.35 TB/s、lm_head 1059.4 GB/s
等）为标定，其余算子标 UNMEASURED 待真机。首版覆盖：lm_head GEMV、MoE up/gate/down、
GDN conv/scan、QSA indexer、hc 三链、RMSNorm、Sampling。

### 3.3 R11 v2：成熟求解器落地（commit `19192f8`）

| 工具 | 版本 | 用途 | 冒烟结果 |
| --- | --- | --- | --- |
| z3-solver | 4.15.4 | 形状/索引/资源约束合法性 | sat/unsat 判定 ✓ |
| ortools | 9.11.4210 | CP-SAT 调度、融合分组、重叠求解 | 4 任务 2 机 OPTIMAL 9 ✓ |
| simpy | 4.1.2 | 离散事件（提交/通信/状态池） | 双资源串行 0.5/0.8 ✓ |
| SALib | 1.6.0 | Sobol 总效应/交互 | S1 主效应 + ST 交互捕获 ✓ |
| scipy | 1.15.3 | linprog/milp/数值优化 | 8/3 最优 ✓ |
| hypothesis | 6.168.5 | 随机属性测试/反例生成 | 20,000 例 RNE 全域 ✓ |

安装路径 `vendor/pylibs`（`--target`，不动系统 site-packages），激活
`source tools/activate_q4math.sh`；17 个 wheel 哈希在 `vendor/wheels/SHA256SUMS`。
自研列表调度、64 点穷举、简化 DES **保留为基线对照**，不宣称与求解器等价。

### 3.4 反例数据库（已启用）

`acceptance/math/counterexamples/`：0001（bf16 NaN→−0）、0002（GDN v1 寄存器溢出）。
每个反例要求可复现输入、错误行为、修复 commit、回归测试。工具
`tools/record_counterexample.py`。后续 Z3 形状反例、CP-SAT 不可满足调度反例入同一库。

---

## 四、Qwen4 专用 Decode 执行引擎（总图与状态）

```
OpenAI API ── vLLM 前端
   │
Qwen4 Decode Dispatcher（按 batch/context/MTP/硬件能力选计划）  [P2 排期]
   ├── 静态快路径（Graph v3 + 融合内核 + 固定地址参数缓冲）      [v3 设计就绪，接线 P2]
   └── 通用回退路径（vLLM 原生，Q4_*_FUSED=0 一键回退）          [已可用]
GPU 专项执行层：
   Fused MoE（up_gate_silu + down_premult）  内核✓ 接线P2  Decode GEMV ✓
   GDN Fusion（conv+scan 单发射）            已接线 17361e2
   QSA Fusion / PLE Lookup / Engram 专项     排期 P2（淘汰需留据）
   MTP Verify（回滚验证）                    排期 P2
GPU 原生调度：Python 循环/路由/索引/元数据更新下沉              [研究项，P2]
RCCL 分块归约 / 显存生命周期求解 / GPU 工作队列 / GPU Sampling  [排期 P2/P3]
```

**关于 GPU 原生调度**：当前每步仍在主机侧更新 token 位置、序列长度、KV 索引与路由
元数据。Graph v3 已设计固定地址设备端参数缓冲（`decode_graph.hpp` DeviceParamBuffer），
主机每步只写一次参数块、kernel 读同一地址；禁止逐节点 `hipGraphExecKernelNodeSetParams`
（每 token 大量 API 调用会重新引入 CPU 调度开销）。下一步：Graph v3 接正式
ModelRunner（`GraphRunner` → `ModelRunner` 调用链），统计每步 API 次数与开销；
TP2 双 Rank 用 abort_epoch 协调终止/恢复，CPU 模拟 + 故障注入验证状态机。

---

## 五、研发计划（P1/P2/P3 继承 + 整改新增）

### P1（生产融合，状态）

- hc_combine+RMSNorm+residual：生产已融合，不重复开发 ✓
- SwiGLU：`q4_moe_down_premult` **内核已开发**（离线编译 rc=0、VGPR 33/60/73）；
  **数值路径待验证**（去 bf16 中间舍入 |Δlogits| 量级 0.0516 > 半个 bf16 步长 0.03125，
  见台账 S.5，不能宣布等价）；**生产接线未闭环**；**正式路径保留 `bf16(G⊙U)` 中间舍入**，
  fp32 寄存器消费仅作可关闭候选（`Q4_MOE_PREMULT=0` 回退）。
- GDN conv1d+scan：`q4_gdn_conv_scan` 定版 + 生产接线 ✓（commit `17361e2`）
- GDN 状态更新与输出融合（B 级）：内核交付 ✓

### P2（本轮整改重点，顺序 = 优先级）

1. BF16 MoE Grouped GEMM **生产 Dispatch 接线**（`fused_experts` 指针级接线 + 回退 +
   调用链测试），接线后把 −160 发射计入已接线口径。
2. GDN/HC 已接线项的调用链测试与回退验证（真机前用 CPU 侧 guard 单测全覆盖）。
3. Graph v3 接正式 ModelRunner + TP2 双 Rank 协调 + 故障注入状态机。
4. R01 v2 分层 DAG + R02 逐算子 Roofline + CP-SAT 调度模型（用已装工具）。
5. 张量生命周期分析器 + 区间图着色 + 显存复用求解（linprog 起步）。
6. MTP 自适应控制器（控制器初版已跑通：AR(1) 轨迹 adaptive 241.45 vs 固定 k 最优 231.64 tok/s；
   盈亏平衡 a* 以 `mtp_model_v3.json` 为准：k=4 时 0.384(F_off)/0.431(g40)/0.461(g60)；
   旧 T=4.843ms→a*=20.4% 随 C+Graph 一并作废）。
7. MoE/GPU 工作队列持久化可行性研究（结论无论做与不做都入 LEDGER）。
8. QSA/PLE/Engram/GPU Sampling 研究；不适合的方案记录淘汰依据。
9. B-2/B-3/B-4 与 T2/T3 区间性能模型、7ms 缺口定量分析。
10. 显存生命周期与 KV 池（291,294 token 理论值）真机核验口径定义。
11. **R07 RCCL 通信优化**：分块归约、双 Rank 调度、通信重叠。已量化：串行项
    AR 2.4 ms（4 流×40 层×15µs）+ MoE a2a 1.2 ms；CP-SAT S2 重叠调度与 SimPy 双 Rank
    仿真已建模（`cp_sat_schedule.json`/`simpy_tp2.json`），真机双 Rank 验证待 GPU。
12. **GDN A/B/C 生产 dispatch + 无 aiter 回退路径**，两者分别验收；A/B/C 的
    预计算 gate/beta 语义与生产 sigmoid 门控差异必须先澄清再接线。
13. **通用 Decode GEMV（`q4_gemv_bf16`）生产接线 + 40 层全量逐层差分**（CPU 差分先行）。

### P3（数学驱动闭环）

- 联合寻优输入已切换为 **B13 v3 口径**：`baselines_v3.json`（三基线）、
  `mtp_model_v3.json`（E[N]=Σa^i 条件接受率公式、a* 表）、`arch_model_v3.py`
  （joint 目标 = max(单 token, MTP)）、`cp_sat_schedule.json`（OPTIMAL 748 互证）、
  `sobol_arch.json`（主导项 launch_us 0.452 / accept_a 0.836）。旧 b13 万轮已饱和，不加轮次。
- 新 DAG/DES/约束/Roofline/融合分组/Sobol 接入 Optuna（同上口径）。
- 联合搜索目标：p50/p99 延迟、峰值显存、有效吞吐、鲁棒性（对 UNMEASURED 参数区间）。
- 输出 Pareto 集 + 最优界/求解状态 + 合法性证明 + 反例 + 场景候选。
- 最优方案落生产代码与 Dispatch，再仿真再搜索，禁止只交数学报告。

---

## 六、强制约束（继承并重申）

1. 0.92 初始候选；0.95 仅作历史基线对照，不作为达标路径。
2. 禁止自动降低显存利用率；禁止 external_weight_memory 虚拟登记。
3. 固定 Apptainer 与 ABI（DTK 26.04 直接绑定，不重建 sandbox），环境指纹入
   `docs/ABI_SANDBOX_FINGERPRINT.txt`。
4. BF16 完整精度（判据见 BF16_ACCEPTANCE）；FP32→BF16 状态压缩未获批，仅独立实验。
5. TP2 口径不乘二；OpenAI API 兼容不破坏。
6. 每项算子闭环：生产实现 → Dispatch 接线 → 数学验证 → 数值差分 → 离线编译 →
   资源审计 → 性能建模 → 待真机验证；缺一环即"未完成"。
7. 主 Agent 单线研发，Slurm CPU 并行（编译放 CPU 节点、同算子多候选合并作业、
   不占 DCU），GPU/DCU=0，不连 [REDACTED_PORT]，未经授权不启真机。
8. 宁可交付可信的 127 tok/s 预测，也不要虚假的 200 tok/s。

---

## 七、上机验收（G0-G9 + 17 项准入 + 预算分解）

预算分解（**v3 充分条件口径**，`budget_v3.json`；旧 C+Graph 4.843 ms 预算表已作废）：

| 项 | 值 | 来源 / 状态 |
| --- | --- | --- |
| 权重流最短（1.35 TB/s 下界） | 2.462 ms | 3.324 GB ÷ 1.35 TB/s |
| 686 GB/s 达成率损失 | **+2.3833 ms** | 3.324÷0.686 = 4.8455 ms，减 2.4622 = 2.3833（用户核算，脚本复核；旧 ≈1.10 ms 错） |
| 200 tok/s 允许的不可隐藏开销 | ≤ 2.538 ms | 5.0 − 2.462 |
| P 已接线（1108×4µs）不可隐藏 | 5.160 ms | 不可达（89.1~131.2 tok/s） |
| F_748 重叠（2.992 ms launch） | 3.720 ms | 161.8 tok/s，不可达 |
| F_748 g40 重叠 | 2.523 ms | **200.6 tok/s，可达（前提全成立）** |
| F_748 g60 重叠 | 1.924 ms | 227.96 tok/s，可达 |

结论：664.8 GB/s 只是 200 tok/s 的**必要条件**；充分条件 = 全内核接线 + Graph ≥40%
折扣成立 + RCCL 全重叠，三者缺一不可（明细见 `budget_v3.json`）。

G0-G9 执行序与判定规则沿用 v1 §7（环境指纹→显存准入→逐层差分→MoE 对拍→Graph
重放统计→TP2 故障注入→带宽必要条件下界 664.8 GB/s（**非单独判据**）→MTP 接受率
扫描→准入清单打勾）；任一失败回退上一稳定实现并保留证据，不改口径掩盖差异。
17 项准入当前 7/17；**剩余 10 项的 CPU/真机分类见 `docs/ADMISSION_17.md`**，
其中 P0.6 参数口径核对为纯 CPU 任务、P0.1/P0.2/C03 的 CPU 部分已完成，
不得笼统归为硬件依赖。

## 附：复算入口

| 内容 | 路径 |
| --- | --- |
| 需求追踪矩阵 | `docs/REQ_TRACE_MATRIX.md` |
| 整改台账 | `docs/RECTIFICATION_LEDGER.md` |
| BF16 判据 | `docs/BF16_ACCEPTANCE.md` |
| 反例库 | `acceptance/math/counterexamples/` |
| 数学工具冒烟 | `acceptance/math/smoke_math_tools.py`（`activate_q4math.sh`） |
| 发射闭合 | `acceptance/perfsim/launch_closure.json` |
| 资源约束 | `acceptance/perfsim/res_opt.py/.json` |
| 联合仿真 | `acceptance/perfsim/joint_sim.py/.json` |
