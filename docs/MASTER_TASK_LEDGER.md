# 全局研发任务台账（唯一来源）

维护者：主 Agent（单线）。最后更新：2026-12-11 09:30（含 B13 2500 轮重评分）。
状态口径见 `AGENTS.md §4`；作废结论见文末，不删历史。

## A. 基础设施（阶段 A）

| ID | 任务 | 状态 | 证据 |
|---|---|---|---|
| A01 | 统一运行环境（Q4PY / venv310 / activate 脚本） | CPU 已验证 | `tools/activate_q4env.sh` |
| A02 | ABI 冻结（容器 + 固定 libstdc++ + DTK 26.04 + clang-18） | CPU 已验证 | `docs/ABI_FREEZE.md`；作业 1398144 / 1398193 |
| A03 | 生产加载链（EngineCore / Worker / Triton / `vllm_fl._C`） | 待硬件验证 | 容器内 6 模块 OK，worker 需 HIP 卡 |
| A04 | L3.1 27/27 kernel 编译链 | CPU 已验证 | 历史作业记录 |
| A05 | 权重清单（33 分片、双路径 SHA256 一致、硬链接只读） | CPU 已验证 | `docs/evidence/plans/WEIGHTS_MANIFEST.md` |
| A06 | G0-G9 验收框架（161 项检查） | CPU 已验证 | 全套 165 passed / 1 skipped |
| A07 | 历史证据迁移（15 文件 + PROVENANCE） | CPU 已验证 | `2ec4393` |
| A08 | 遗留测试归档 + 覆盖映射（uncovered=0） | CPU 已验证 | `2ec4393`、`docs/evidence/legacy-tests/MAPPING.md` |

## B. P0 阻塞项

| ID | 任务 | 状态 | 证据 |
|---|---|---|---|
| P0.1 | GLIBCXX / glibc 阻塞定位 | CPU 已验证（并入 A02 冻结） | 四组对照矩阵 |
| P0.2 | 显存归因 + 安全清理（pid 复核、dry-run） | CPU 已验证 | `gpu_gate.py`、`test_vram_attribution.py` 12 条，`a86de06` |
| P0.2b | 逐字节显存准入（0.92 候选） | CPU 已验证 | `vram_bytes.py`、`vram_admission.json` |
| P0.3 | Supervisor SEGV/SIGKILL 竞态 | CPU 已验证，阶段关闭 | 4 单元用例 + 100 轮 ×3 = 300 判定，`failures: 0`（作业 1398261），`3c0604a` |
| P0.4 | 激活/权重真实核算 | CPU 已验证（口径待补 A09） | `weight_audit.py`、`calibrated_budget.py`，`3c0604a` |
| P0.5 | PLE 真实 TP2 分片与峰值显存验证准备 | 进行中 | 分片类 `PLEVocabParallelEmbedding`（vocab 维切分）已确认；峰值需真机 |
| P0.6 | 参数口径核对（主体 / PLE / MTP / 激活） | 进行中 | 见 §F 参数拆分 |

## C. 性能研发（阶段 B）

| ID | 任务 | 状态 | 证据 / 缺口 |
|---|---|---|---|
| B12 | 性能仿真模型 | 仿真预测（已重建） | 权重段按字节流；带宽 gain 上限钳到 ≤1.0 |
| B12b | 校准预算扫档（BW × launch × MTP） | 仿真预测 | `calibrated_budget.json` |
| B12c | launch 目标反解 | 仿真预测 | `launch_targets.json` |
| B13 | Optuna 自动寻优 | 进行中 | 2500 trial 完成；10000 轮作业 1398343 运行中 |
| B13a | Pareto 空集根因 | 已修复 | 实测 49 点非空；续跑只统计本轮子集 → 改 study 全量重算（`c5751d0`） |
| B13b | 换口径后重建 study | 已完成 | `b13_decode_v2` + `--warm-start` 只继承参数点（`a135ef3`） |
| B01 | BoltOPs 生产 dispatch 接线 | CPU 已验证（功能） | `6490534` 24/24；性能待硬件 |
| B02 | BF16 MoE Grouped GEMM（生产算子） | 未开始 | 待 B13 结果回灌 |
| B03 | Decode GEMV（生产） | 未开始 | 同上 |
| B04 | HIP Graph 生产执行链 | 未开始 | 需验证动态 shape / KV 地址稳定 / RCCL 捕获 / MTP 路径 / 额外显存 |
| B05 | Persistent Kernel | 未开始 | 与 B04 同批 |
| B06 | Kernel Fusion（C1/C4/C5/C6） | 未开始 | launch 减法核算已就绪 |
| B07 | MTP 接受率 / 草稿 / 验证联合建模 | 未开始 | 禁止用吞吐乘数 |
| B08 | 通信重叠（TP2 all-reduce） | 未开始 | 预算按 0 / 80×10 µs 两档 |
| B09 | 7 ms 缺口逐段定量归因 | 进行中（第一层完成） | 4 段已定量；发射按家族拆开：GDN 780 次=3.120 ms(75.1%)、QSA 250 次=1.000 ms(24.1%)、head 8 次=0.032 ms；`gap_attribution.json` |
| B-2 | GDN/QSA/GR 形状重做 | 未开始（接管） | 原 sub-agent 未开工 |
| B-3 | stock fused_experts 重复测试 | 未开始（接管） | 同上 |
| B-4 | run34 集成验收（无卡部分） | 未开始（接管） | 同上 |

## D. 验收与交付（阶段 C）

| ID | 任务 | 状态 |
|---|---|---|
| C01 | 全量逐层差分 | 未开始 |
| C02 | 生产调用链验证 | 待硬件验证 |
| C03 | G0-G9 一键验收脚本 | CPU 已验证（无卡部分） |
| C04 | 17 项真机准入 | 7 / 17 |
| C05 | 最终冻结 Tag | 未开始（按纪律） |

## E. 关键数字（截至本轮）

**显存（单卡 63.984 GiB，空闲 59.667 GiB，驱动常驻 4.31 GiB 已在 free 内，不二次扣）**

| util | requested | 门禁余量 | 扣权重后 | 扣 act+comm 后 KV | KV token | 2048 ctx 并发 |
|---|---|---|---|---|---|---|
| 0.95 | 60.785 | −1.118 | 7.864 | 7.476 | 391,949 | 108 |
| 0.93263 | 59.674 | −0.007 | 6.753 | 6.364 | 333,680 | 92 |
| 0.93 | 59.505 | +0.162 | 6.584 | 6.196 | 324,857 | 89 |
| **0.92** | **58.866** | **+0.801** | **5.945** | **5.556** | **291,311** | **80** |
| 0.90 | 57.586 | +2.081 | 4.665 | 4.277 | 224,218 | 61 |

**性能（最佳配置，仿真预测）**

```text
7.9196 ms = 126.27 tok/s
launch 4.152 | 权重 3.1376 | elementwise 0.300 | other 0.330
```

**launch 预算反解（fixed = 3.7676 ms）**

| 目标 | launch 总预算 | 均摊 @1218 | 均摊 @1038（full fusion） |
|---|---|---|---|
| 100 | 6.232 ms | 5.117 µs | 6.004 µs |
| 150 | 2.899 ms | 2.380 µs | 2.793 µs |
| 200 | 1.232 ms | 1.012 µs | 1.187 µs |
| 250 | 0.232 ms | 0.191 µs | 0.224 µs |

## F. 参数拆分（核查 35B 标称口径）

| 组成 | 字节 | 参数 |
|---|---|---|
| PLE n-gram 表 | 38.148 GiB | 20.480B |
| 路由专家（256×40 层） | 60.000 GiB | 32.212B |
| 其余（注意力/HC/共享专家/head/vision） | 6.095 GiB | 3.271B |
| MTP 层 | 1.599 GiB | 0.859B |
| 合计 | 105.842 GiB | 56.82B |

56.82 − 20.48(PLE) = 36.34B；再扣 MTP 0.86B ≈ **35.48B**，与“35B”标称一致。
结论：更可能是官方口径不含大型 n-gram 表，而非标称错误。待官方定义核对（P0.6）。

## G. 作废与修订（保留历史）

| 日期 | 原结论 | 现状 | 原因 |
|---|---|---|---|
| 12-10 | 权重 33.082 GiB/卡 | 作废 → 52.921 | 漏算 PLE 表 38.148 GiB |
| 12-10 | 显存预算 48.208 GiB | 作废 → 60.781 | 旧预算与 0.95/0.92 口径不一致 |
| 12-10 | `BASE_WEIGHT_MS=2.3488`、other=0 | 作废 → 字节流 3.1376 ms | 漏掉 GDN/QSA/lm_head 稠密权重 |
| 12-10 | B13 best 149.64 tok/s | 作废 → 126.27 | 用了 INT8 权重锚点当 BF16 |
| 12-10 | launch 预算 8.21 µs | 作废 → 3.889 µs | 算术错误 |
| 12-10 | TP2 聚合吞吐乘二 | 作废 | 两卡协同同一请求 |
| 12-11 | “35B-A3B 标称不成立” | 修订为口径问题 | 扣 PLE 后 ≈35.48B |
| 12-11 | 3.324 GB / 1059.4 = 3.064 ms | 修正 → 3.1376 ms | bw_gain 含 >1 因子，已钳制 ≤1.0 |
| 12-11 | 200 tok/s 需 1.26 µs | 修正 → 1.012 µs@1218 / 1.187 µs@1038 | 混用了融合后发射次数 |
| 12-11 | 显存从 free 扣权重 | 修正 | 4.31 GiB 已在 free 内，二次扣减 |

## H. 2026-12-11 第一段（生产链启动）

- **B-07 MTP 联合建模（完成）** `acceptance/perfsim/mtp_model.py` + `mtp_model.json`。
  不再用乘数，改成逐位置接受率：E[tokens]=1+a1+a1a2+a1a2a3。草稿成本按
  MTP 层 0.800 GiB/卡 @1059.4 GB/s = 0.811 ms + 26 次发射/位置。结论：
  单草稿开销 0.915 ms 只有基础步 7.9196 ms 的 11.5%，**接受率 > 11.5% 即净赚**；
  a1=0.80 单草稿 → 203.75 tok/s，3 草稿 a1=0.70 → 218.49。接受率仍是输入假设，
  未实测，不作为性能承诺。
- **A-05 sandbox 指纹（完成）** `tools/sandbox_fingerprint.sh` + `docs/ABI_SANDBOX_FINGERPRINT.txt`。
  17,685,390,001 B / 111,638 项；libstdc++ 6.0.30 `41c4cd10…`、libc `5955dead…`、
  libgcc_s `39c9bb84…`、python3.10 `b94e9b56…`。
- **A-05b 重大发现（待处置）** sandbox 内 `/opt/dtk` 实际解析到
  `dtk-25.04.2-beta-bugfix-0921-ubuntu20.04/hip/lib/libgalaxyhip.so`
  （`cafce39a…`），而编译侧用宿主 dtk-26.04 clang-18（`d18b8d0e…`）。
  全部 sbatch 只 `--bind /public/home/scnlt6gwid`，**没有把 26.04 绑进容器**。
  即 HSACO 用 26.04 编、运行时走 25.04.2-beta 的 galaxy 运行库，是真实 ABI 风险。
  两种处置待定：① `--bind <dtk26.04>:/opt/dtk` 覆盖；② 重建 26.04 sandbox。
  定案前 ABI_FREEZE 只能声称“编译 ABI 已冻结”，运行 ABI 未闭环。

## I. 2026-12-11 第二段（ABI 绑定实测 + Graph v2 + MTP v2 + 联合仿真）

- **A-05c DTK 26.04 绑定验证（作业 1398530，COMPLETED）**
  容器默认：`/opt/dtk` -> `libgalaxyhip.so.5.2.25376.1548-cee1779e`，sha `cafce39a…`（25.04.2-beta）。
  加 `--bind $DTK26:/opt/dtk` 后同一路径读出 `5.2.26113.2065-6699a1f0`，sha `76d89dde…`
  = 宿主 26.04 同一个二进制。即绑定生效，运行库已是 26.04。
  注意：realpath 字符串仍显示 25.04 目录名（旧 symlink 前缀），判据一律用 sha256，不看路径名。
  本次 build_ops rc=0，产物 `release/lib_gfx936/{libq4gdn,libq4gemv,libq4moe}.so`，
  导出 `__device_stub__` 14 个（gdn 7 / gemv 4 / moe 3）。**这不是 27/27**，
  27 项矩阵口径要用同一脚本重跑后才可声明。
- **B-07b MTP v2（完成）** 计入 T_verify / 状态提交 / 回滚重采样后，
  d=1 盈亏平衡 a1 = 11.9%(Tv=0) / 12.5%(Tv=0.05) / 13.2%(Tv=0.10) / 14.4%(Tv=0.20)；
  用户给的 12.6% 对应“旧基线 7.8462 + Tv≈0.05”，两口径差在基线与验证代价，不是算错。
  d=2 平衡点 21.4~25.1%，d=3 为 29.4~34.0%。三位置各 0.7 → 2.533 token（与递减假设 2.330 分列）。
- **B-09b 三机制联合仿真（完成）** `joint_sim.py`：fusion 减次数 → persistent 归零 →
  graph 只压剩余单次成本，禁止相加。S0 126.27 / A 143.69 / B 160.27 /
  B+Graph 177.11 tok/s（**有效行**）。
  ~~C 195.33 / C+Graph 206.48 / C+Graph(0.6) 212.55~~ **已作废（第九段）**：
  C 的 T 步循环在普通 decode 下 T≡1，跨步摊销为 0，不得计入单 token 预算。
  取 `joint_sim.json` 的 `invalid_rows` 为准。
  C 已计入 0.2 ms 持久化同步开销；graph 主机提交占比 0.6 为未实测场景参数。
- **Graph v2（完成，离线可编）** CacheKey 六元组、StepParams 参数改写、
  dirty 状态机 + ack、含 RCCL 时禁单边回退、pool UNKNOWN 不参与准入。
  c++17/c++20 `SYNTAX_OK`。真机仍需验证：参数改写是否覆盖全部 kernel、RCCL 捕获兼容、池实测大小。

## J. 2026-12-11 第三段（R01/R02/R10/R11 数学建模落地）

- **R01 计算图（完成）** `acceptance/math/q4_dag.py`：341 节点 / 340 边，
  字节 3.324e9（与台账闭合，断言保证）、发射 1038（普查闭合）。
  CPM makespan **7.744 ms = 129.14 tok/s**，与 Optuna 7.9196/126.27 差 2.2%，两模型互证。
  **关键结论：cp_nodes=341 = 全图**，单 token decode 是纯串行链，无兄弟节点可并行；
  comm_stream 开关不改变 makespan（AllReduce 严格在链上）→ 并行/重叠无收益，只能降单点成本。
- **R02 场景**：每层发射压到 1 → 4.824 ms / 207.31 tok/s；压到 3 → 170.54；6 → 157.64。
- **R05/R04 DES（完成；原误标 R07）** `des_engine.py`：jitter 0/5%/10% 下 p50 7.744~7.755、p99 7.744~7.873 ms。
- **R10 敏感性（完成）** `sensitivity.py`：Sobol S1 = fusion 0.634 > bw 0.256 > launch_us 0.131 > overlap 0.000；
  ST = fusion 0.687 > launch_us 0.273 > bw 0.270 > overlap 0.068。融合是唯一一阶主导。
- **R11 约束（完成）** 网格 64 点全可行；LDS≤64 KiB、VGPR≤256。
  **口径修正：291,311 KV token 在 5.556 GiB 下复算为 291,294（差 17 token / 348 KB）**，对外改口径。
- **工具缺口（事实）** 离线环境无 simpy/ortools/z3/SALib/scipy；已用 heapq DES、列表调度、
  穷举+闭式边界、Saltelli-Jansen 自研替代，能力差异写入方案文档，未联网安装。
- **测试套件（完成）** `acceptance/math/test_math_models.py` 10 项全过。
- **方案文档** `docs/ARCH_OPT_PLAN.md` v1：预算拆解、各路线收益上限、P1-P3 实施计划、不可信项清单。

## K. 2026-12-11 第四段（GDN A/B 生产内核 + 口径纠正）

- **B-15 GDN A 级（完成，离线编译）** `ops/gfx936/lib/q4gdn_fused_api.hip` `q4_gdn_decode_a`：
  v3 语义 + 输出门 SiLU 就地融合 + per-head decay/beta 只算一次（原每 CTA 重算 4 次）。
- **B-16 GDN B 级（完成，离线编译）** `q4_gdn_decode_b<4,32>`：state 与 k 常驻寄存器，
  状态矩阵只写一次（原两次），写流量减半。VGPR 需按函数逐一定位复核（见待办）。
- **状态误差（CPU，按内核同一顺序复算）** bf16 状态 eps_s = 1.66e-3，
  128/512/2048 token 分别为 1.657e-3 / 1.651e-3 / 1.656e-3 → **不随生成长度累积**；
  A/B 运算顺序与参考实现 eps_s = eps_y = 0。注意：状态改 bf16 会改数值路径，
  属需授权变更，未采纳，仅记录可行性。
- **发射台账（闭环）** `launch_census.json`：1218 = 30×30(GDN) + 10×31(QSA) + 8(head)；
  融合 180 = C1 20 + C4 80 + C5 40 + C6 40；逐层规则 GDN 30→26、QSA 31→25；合计 1038。
- **Graph v3（完成，离线可编）** `DeviceParamBuffer`：固定设备地址 + 每步 1 次 32 B 异步上传，
  节点 `SetParams` 归零；`abort_epoch` 供 TP2 双 Rank 协调终止。
- **口径纠正（重要）** 17 项准入当前 7/17 → **剩余 10 项**；此前口头“剩余 14 项”作废。
- **Kernel 三口径（新增文档）** `docs/KERNEL_MAPPING.md`：源码 / 14 导出 stub / **26 个 hsaco**；
  历史 27/27 与现存 26 差 1 项，未归因前不得再声明 27/27。

## L. 2026-12-11 第五段（R04 hc GEMV epilogue 融合 + B16 对照 + 占用表）

- **R04 现状核实**：hc_combine+RMSNorm+residual 在生产里**已经融合**（Triton
  `_hc_combine_norm_kernel`，hyperconnection/ops/hc.py，含“先物化再归一”的舍入边界）。
  C1 的发射削减在生产代码中已存在；真正缺的是 down/up GEMM 的 epilogue 融合（C4/C5）。
- **B-17 hc GEMV epilogue 融合（新，离线编译 rc=0）** `ops/gfx936/lib/q4_hc_gemv.hip`：
  `q4_hc_gemv_down_silu`（[M,K]×[K,256+4+pad]→silu(x/4) 仅前 256 列，injection/pad 原样）
  `q4_hc_gemv_up_sigmoid`（[M,256]×[256,2048]→sigmoid）。M=1..16 小 M decode 专用。
  bf16 用显式 uint16 RNE 转换（DTK 26.04 `__hip_bfloat16` 头差异，见代码注释），
  与 CPU 差分脚本逐位一致。CPU 差分：silu 2.7e-4~4.0e-4，sigmoid 3.9e-3（=输出≈1 时
  1 ulp bf16 量化差），均 < 1e-2 容差。**未接线**：hc.py 的 down+inject/up GEMM 需按
  M≤16 走新入口，属调用链待办（C 级前完成）。
- **B-16b B16 对照（新）** `q4_gdn_decode_b16`：NW=8×ROWS=16，VGPR **123**（B<4,32> 为
  **238**/256=93%）。占用表（`--save-temps` 逐函数，as 反汇编实测）：
  | kernel | VGPR | LDS | threads |
  |---|---|---|---|
  | gdn_decode_a<4> | 23 | 1024 B | 128 |
  | gdn_decode_b<4,32> | 238 | 1024 B | 128 |
  | gdn_decode_b<8,16> | 123 | 1024 B | 256 |
  | hc_gemv 两 epilogue | 15 | 0 | 128 |
- **口径**：R05 的 A/B 完成的是 decode 侧（输出门 SiLU 融合、状态单写）；
  conv1d+scan 融合仍未开工（C 级一并做）。

## M. 2026-12-11 第六段（C 级持久化 v1 + 口径修正 + scratch 审计）

- **B-18 GDN C 级持久化 v1（新，离线编译 rc=0）** `q4_gdn_decode_c`：
  一次 launch 跑同一层 T 个 decode 步，每 head 一 CTA 常驻，步间 __syncthreads 完成依赖，
  无全局 barrier。每步语义与 v3 完全一致 + A 级输出门 SiLU 融合。
  CPU 复刻证明：**T 步循环 vs T 次独立单步 eps_s = 0.0（位一致，同一运算顺序）**。
  占用实测：VGPR **30**（A=23 / B=238 / B16=123），LDS 1024 B，**无 scratch**
  （asm 私有栈访问计数 0）→ occupancy 只受 CTA 槽位限制，是四个候选里最轻的。
  发射收益：GDN 家族 780 次 → 每层 1 次 × 30 层 = 30 次（理论下界，未含输入前置
  GEMM 与标量搬移；那些仍在 C 内核外，由 Graph v3 覆盖）。
- **口径修正（作废留痕）** ARCH_OPT_PLAN 第五节 P1 原写“每层减少 80 次 Launch”为笔误：
  每层发射总数 26~31，减 80 不可能。正确口径：全步 1038 中 C4 80（2 边界 ×40 层）+
  C5 40 + C6 40，目标全步 ≤850。原错误表述在 docs/ARCH_OPT_PLAN.md 已改正。
- **B 级 scratch/occupancy 审计补完** B<4,32> 238 VGPR <256 且 asm 私有栈访问 0 →
  无 scratch；但 238/256=93% 使每 CU 仅 ~2 CTA，B 级定位为“单写状态的高占用候选”，
  与 B16(123)/C(30) 并列进真机三版对照。
- **状态压缩** FP32→BF16 状态压缩未被批准进生产；bf16 状态误差 1.66e-3 不随长度累积
  的结论保留为独立实验数据（gdn_state_error.json），不进入任何生产路径。

## M2. 第 27 项 HSACO 缺口归因（闭环，无真实缺失）

归因结果：**不存在缺失产物**，此前“26 vs 27”是两个不同集合混比造成的假缺口。

- L3 27/27 指旧仓 `docs/l3/GFX936_KERNEL_COMPILE_MATRIX.md` 的 Triton AOT 矩阵：
  27 行 COMPILED = 25 个唯一名 + `_ple_conv_kernel` 两行（v1 8856 B / v2 9584 B）。
  产物在 `docs/l3/artifacts/`：27 个目录 27 个 hsaco，**零个 0 字节**，
  逐项 sha256 与矩阵记录完全吻合（如 gate_up 4b6487f3038b、ple_conv v2 d0f81e6e5f99）。
  → 27/27 声明重新成立，验收口径原样保留。
- 之前数出的“26”来自 q4main `acceptance/evidence/hsaco_gfx936*`（25 个 C++ gfx936
  手写内核）+ 1 个 triton_cache bf16_dot_kernel——这是另一套产物，从未声称 27/27。
- 结论：HSACO 缺口关闭。L3 AOT 证据以旧仓 artifacts 目录为准；q4main C++ 内核
  证据以 hsaco_gfx936 目录为准，两套口径在 KERNEL_MAPPING.md 分列，不再交叉计数。

## O. 2026-12-11 第八段（**R04 追加**：hc 融合生产接线 + up_gate_mix 内核；原误标 R07）

- **新内核** `q4_hc_up_gate_mix`（q4_hc_gemv.hip 扩展，离线编译 rc=0）：
  up GEMM + sigmoid + gate_mix 三合一。L[M,256]×W[256,2048]→σ 加权 xn[M,2048]
  →OUT[M,512]，fp32 gate 不量化（比生产多保留一次舍入）。VGPR 25、无 scratch。
  至此 HC decode 链 4 次发射（2 GEMM + 2 Triton elementwise）压到 2 次 HIP 发射。
- **生产接线（venv 已生效，py_compile OK，备份 .q4bak）**：
  - 新增 `amd/ops/hc_fused.py`：`hc_decode_fused()` 统一入口；M≤16/bf16/HC=4/
    HD=512/K=256 启用；无 GPU/无 .so/rc!=0/形状不符一律 None → 回退原路径。
    权重转置按张量缓存（静态权重仅一次，约 2.1 MiB/边界 ×80 边界 ≈169 MiB/卡，
    在 0.92 静态预算余量 +0.801 GiB 内，已记账）。
  - `hyperconnection.py` mix/combine_and_mix 两处插入融合 dispatch，原路径完整保留。
  - 受控副本镜像 q4main `production_overlay/vllm/models/qwen4_exp/amd/`；
    补丁脚本 `tools/patch_hyperconnection.py`（幂等）。
- **数值验证（acceptance/math/test_hc_fused_e2e.py，ALL_PASS）**：
  判据=融合链距 fp64 参考误差 ≤ 生产链误差（不降精度）。实测 bi：
  m=1 相同 2.35e-2；m=4 2.21e-2<2.42e-2；m=8 2.72e-2<2.91e-2；m=16 3.79e-2<4.04e-2；
  injection 路径逐位一致；lora 9.5e-4~1.6e-3。up_gate_mix 单核 vs 生产 bf16-gate
  偏差 1.5e-3~3.2e-3（test_hc_gemv.py 扩展）。
- **状态**：真机逐层差分与端到端吞吐仍是硬件待验证；Q4_HC_FUSED=0 可一键回退。

## P. 2026-12-11 第九段（SwiGLU 闭合：down_premult）

- **新入口** `q4_moe_down_premult`（q4_moe_bf16_grouped.hip 扩展，离线编译 rc=0）：
  Y[e,m,n]=Σ_k(G[e,m,k]·U[e,m,k])·W[e,n,k]，G/U 为 up_gate_silu 输出，
  乘积 fp32 寄存器内消费（生产语义为 bf16(G⊙U) 中间张量，本内核少一次舍入）。
  VGPR：M1 33 / M2 60 / M4 73，无 scratch。与 up_gate_silu 配对后
  **每层 MoE 完整 FFN 仅 2 次发射**（P1 SwiGLU 融合项闭合）。
- CPU 差分（test_moe_bf16.py 扩展，ALL_PASS）：vs 生产 bf16(G⊙U) 语义偏差
  linf 4.27e-3 ≤ 1e-2（方向为更精确），分组不变、乱序不变。
- P1 剩余口径更新：hc_combine+RMSNorm+residual（生产已融合）、SwiGLU（内核已开发，数值待验，接线未闭环）、
  GDN conv1d+scan（生产 aiter fused 单步内核已有，无 aiter 回退路径仍缺）、
  GDN 状态更新与输出融合（B 级已交付）。P1 仅剩 GDN conv1d 回退路径一项。

## Q. 2026-12-11 第十段（**R04/R05** GDN conv1d+scan 闭环 / BF16 NaN 修正 / 资源约束表；原误标 R08）

- **内核定版** `q4_gdn_conv_scan`（17361e2）。v1（128 线程 × 每线程整行 128 float）实测
  **VGPR 256 打满 + private 256~260 B**，寄存器溢出，废弃；定版改 512 线程 = 128 个 v 行 × 4 个 k 段，
  每线程 32 float，kv/o 在 quad 内两次 `__shfl_xor` 合并。实测 **VGPR 128 / SGPR 48~52 /
  LDS 1280 B / scratch 访问 0 条**（6 实例 = 3 dtype × 2 VPERK）。grid=HV=32 → 1 CTA/CU、8 wave/CU，
  属带宽受限而非占用受限，不按 occupancy 调参。
- **dtype 模板**：`bb`（bf16 入 + bf16 conv_state）/`bf`（bf16 + fp32）/`ff`（全 fp32）；
  生产不再需要 fp32 中转张量。
- **差分**（CPU fp64 按 packed_decode 语义逐项复刻）：T=1/8/32 的 y_rel ≤6.6e-16、S_rel ≤1.6e-16、
  conv_state 绝对差 0.0；256/1024 token 状态有界（|S|_F 4.99/5.04）；bf16 状态 32 token 相对 6.15e-4
  （独立实验，不进生产）。
- **接线**：`amd/ops/gdn_fused.py`（ctypes 17 参签名 + 三 dtype 符号），guard 覆盖 token 数、
  连续性、conv_state 布局（SD transpose 视图必回退）、ssm dtype、索引越界、dtype 组合；
  `Q4_GDN_FUSED=0` 回退。插入点 `qwen_gdn_linear_attn.py::_forward_core_decode_non_spec` 单 token 路径，
  返回 False 继续原两发射；补丁幂等与回退演练均通过。
- **发射三口径**（只计已接线代码）：源码可接线 1218；**已接线 = 1218 −80(hc) −30(GDN) = 1108**；
  仿真预测 1038 仅参考。MoE 6→2 的 −160 因生产 dispatch 未接，**不计入**。
- **BF16 判据**：新增 15 项边界（ALL_PASS，torch 交叉 0 差异）；捕获真实缺陷——`from_f` 朴素 RNE 使
  `0x7FFFFFFF → 0x8000(−0)`，已修 `q4_moe_bf16_grouped.hip` / `q4_hc_gemv.hip`（指数全 1 直通、
  NaN 尾数保非 0），三库重编 rc=0、moe 差分 ALL_PASS、hc 数值不变。判据两级：转换原语逐位 /
  算子误差 ≤ 生产链误差（放宽到 1e-2 必须给量化地板证明）。
- **资源约束表** `acceptance/perfsim/res_opt.py/.json`：13 个候选的 CTA/CU、wave/CU、寄存器文件占比、
  瓶颈项。B32(238 VGPR/4 wave) 与 B16(123 VGPR/8 wave) 并列，不认定任一最优。
- **P1 状态**：hc_combine+RMSNorm（生产已融合）、SwiGLU（已闭合）、GDN conv1d+scan（本段闭环）
  全部闭合；余项转入 P2：MoE 生产 dispatch、Graph v3 正式 ModelRunner 接线、TP2 协调。

## R. 2026-12-11 第十一段（30 项差异整改 v2）

- **模型修正**（19192f8）：MoE 复用率改无放回 TopK rho=nk/(E(1-(1-k/E)^n))，单 token=1；
  launch 5us/4us/0.8 折扣全部标 UNMEASURED；发射闭合预算 launch_closure.json
  （1218=4.872ms / 248=0.992 / 128=0.512 / 48=0.192ms）；test_math_models PASS。
- **数学工具链离线落地**（19192f8）：Z3-4.15.4、OR-Tools-9.11.4210、SimPy-4.1.2、
  SALib-1.6.0、SciPy-1.15.3、Hypothesis-6.168.5 装入 vendor/pylibs（--target 隔离），
  17 个 wheel 哈希 vendor/wheels/SHA256SUMS；tools/activate_q4math.sh；
  冒烟全 PASS（CP-SAT OPTIMAL 9、Z3 sat、Sobol S1/ST、linprog 8/3、Hypothesis 20k）。
- **判据与反例库**：docs/BF16_ACCEPTANCE.md 统一 2^-8 + 近零绝对误差 + GDN 长序列；
  acceptance/math/counterexamples/ 启用（0001 NaN→-0、0002 v1 寄存器溢出，均已修）。
- **v2 方案**：docs/ARCH_OPT_PLAN_v2.md（六处数学修正 + 引擎总图 + P1/P2/P3）；
  docs/REQ_TRACE_MATRIX.md（R01-R11 与组件逐条映射）；docs/RECTIFICATION_LEDGER.md（30 项状态）。
  v1 加勘误头。自研求解工具降级为基线，不宣称与 Z3/CP-SAT 等价。
- **继续有效**：R01-R11 总纲、P1/P2/P3、17 项准入（仍 7/17）、G0-G9、
  GPU/DCU=0、主 Agent 单线、main 提交、未经授权不启真机。

## S. 2026-12-11 第十二段（GDN C 级适用域审计 + B13 v3 复用新口径）

### P.1 GDN C 级持久化：架构适用域判定（用户提出，已独立复核）

**结论：C 内核不能削减普通单 token 自回归 decode 的发射次数。**

理由：decode 第 t+1 个 token 的 `q/k/v/beta/g` 要等第 t 个 token 走完 40 层 + LM Head +
Sampling 才存在；一次 launch 跑 T 步时必须预置 T 组输入 → 单 token decode 下 T≡1 →
跨步摊销恒为 0。`__syncthreads()` 只同步线程块，不构成 GPU 级或双 Rank 级同步。

三方向必须分开计收益（`acceptance/perfsim/cfgdn_semantics.json`）：

| 方向 | 语义 | 结论 |
|---|---|---|
| C1 单 token 层内多阶段 | conv+scan 合入同 kernel，层内 12→11 次 | 1038→1008 次，省 0.12 ms，126.27→128.21 tok/s |
| C2 已知多 token 循环 | MTP verify / prefill 的 T 个 token | k=3,T=4 时 GDN 1440→360，省 4.32 ms/step（a=0.7 折 2.541 ms/token） |
| C3 完整模型跨 token 设备端 | 需 device-side sampling + 状态回写 | **可行性研究，本轮不实施** |

单 token 无 MTP 的解析上界（B+convscan，12−1=11 次/层）：6.12 ms = 163.41 tok/s（Graph off）。

### P.2 B13 v3：旧万轮冻结 + 新评分函数真跑

- 冻结：`b13_study_v2.db`（10000 trials，best 7.8462 ms / 127.45 tok/s，top5 全同=饱和）
  状态标 `FROZEN_OLD_SCORING`，**不再作为新生产代码的性能预测**。
- 新建 `acceptance/perfsim/arch_model_v3.py`：单 token 与新 MTP 两条路径分别评分；
  变量含 GDN 变体(A/B32/B16/B+conv/C2)、MoE(none/M1/M4)、Graph(off/v3 40%/v3_opt 60%)、
  QSA 每层发射数、VGPR/LDS/scratch 硬约束（超限 prune）。
- 实跑 Optuna 600 trial（TPE, seed 20261211），非注释更新。

单 token 预测（解析，launch 4 µs UNMEASURED）：

| GDN | Graph | MoE | 发射数 | total | tok/s |
|---|---|---|---|---|---|
| B+conv | v3 40% | M4 | 428 | 4.795 ms | **208.56** |
| B32/B16 | v3 40% | M4 | 458 | 4.867 ms | 205.47 |
| B+conv | v3 40% | none | 588 | 5.179 ms | 193.09 |
| A | v3 40% | M4 | 638 | 5.299 ms | 188.72 |

Optuna best 230.39 tok/s（B+conv / M1 / graph 60% / qsa 18 次每层）——60% 图覆盖属目标档，UNVERIFIED。

MTP 路径（verify 内 C2 生效，Δd=0.988 ms）：k=4,a=0.7 → 13.691 ms 产 3.8 token = 277.56 tok/s，
盈亏接受率 a*=40.6%；k=3,a=0.7 → 266.99 tok/s，a*=34.3%。**a 未实测，仅参数化。**

### P.3 对目标的影响（诚实口径）

- 200 tok/s **不再依赖 C3**：单 token 路径在 MoE 正式接线 + Graph ≥40% 覆盖时解析可达 205~208。
- 但 205~208 的前提是两条**尚未接线**：MoE grouped GEMM 进 `FusedMoE`、Graph v3 进 ModelRunner。
  两者未接前，可宣称的是 P.2 表中 `graph=off` 对应的解析值与已接线实测值。
- 203/208 这类数字一律标 `PREDICTED`，不进 G0-G9 实测栏。

### P.4 R07 编号归属修正

- R07 = **RCCL 通信优化**（分块归约、双 Rank 调度、合法重叠）——本轮**未启动**，状态 pending。
- HC 融合（hc_gemv / hc_up_gate_mix）归 **R04 算子融合**；台账 O 段标题与 169 行已改。

### S.5 SwiGLU 去中间舍入：端到端影响量级（`swiglu_logits_bound.py`，ANALYTIC/MC）

用户第 4 条要求"不能仅凭更接近 FP64 宣布数学语义等价"。本轮给出量化结论：

- 单元级（2000 次蒙特卡洛，随机 bf16 量级权重）：单层 FFN 输出差 mean 3.56e-3 / p99 5.24e-3 / max 7.26e-3。
- 传播级（40 层残差流，gain=0.9）：|Δlogits| 量级 **0.0516**；bf16 在 |logit|≈30 处步长 0.0625，
  半个步长 0.03125 → **0.0516 > 0.03125**。
- 判定：**存在改变 argmax 的可能，不能宣布等价**。差异与 bf16 自身量化噪声（相对 2^-9）同阶，
  既不能判"无害"也不能判"有害"——**必须真机逐层差分 + 最终 logits + 贪心/采样生成行为对比**
  才能准入。生产路径默认保留 `bf16(G⊙U)` 中间舍入；`down_premult` 的 fp32 寄存器消费作为
  可关闭的候选路径（`Q4_MOE_PREMULT=0` 回退）。
- 该结论是随机权重的量级估计，不是严格上界，不替代实测。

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

## U. 2026-12-11 第十四段（v2 十项补充修正落实）

1. **C+Graph 4.843 ms / 206.48 tok/s 引用清理**：v2 §2.4/§2.5/P2 #6/§7 全部改写或标作废；
   有效下界以 `baselines_v3.json` 为准（P 8.1996 / F_off 6.7596 / F_on40 5.5628 / F_on60 4.9644 ms）。
2. **686 GB/s 损失修正**：3.324÷0.686 = **4.8455 ms**；相对 1.35 TB/s 下界 2.4622 ms
   损失 **2.3833 ms**（旧 ≈1.10 ms 错，v2 §7 预算表已改）。
3. **664.8 GB/s 仅必要条件**：v2 §2.4/§7、REQ_TRACE_MATRIX 均已标注；充分条件 =
   不可隐藏开销 ≤2.538 ms 且权重流按 1.35 TB/s 完成（`budget_v3.json` 六行表）。
4. **SwiGLU 状态改**：内核已开发（VGPR 33/60/73）、数值路径待验证（|Δlogits|≈0.0516
   > 半个 bf16 步长，见 S.5）、生产接线未闭环；**正式路径保留 `bf16(G⊙U)` 中间舍入**。
5. **P2 扩充**：#11 R07 RCCL 分块归约/双 Rank 调度/通信重叠；#12 GDN A/B/C dispatch +
   无 aiter 回退（分别验收）；#13 通用 Decode GEMV 接线 + 40 层逐层差分。
6. **CP-SAT 分层求解**：S1 融合分组 / S2 双 Rank 重叠（Phase1 串行链求上界 → Phase2
   重叠决策带 hint），输出 status/objective/best_bound/gap/wall_time，全部 OPTIMAL gap 0%
   （F_748：串行 7.04→重叠 6.44ms；g40：5.84→5.24ms；wall 0.01~0.015s）。
   联合寻优 `arch_v3_joint.json`（TPE 400 轮，设计变量寻优 + 9 档场景栅格鲁棒，
   E[N]=Σa^i）：最优设计 S0_26/Bconv_11+grouped_4+g60+qsa20，栅格均值 374.4、
   最差场景 252.85 tok/s（全部 PREDICTED）。
7. **P3 接入 B13 v3**：joint 目标 = max(单 token, MTP·E[N]=Σa^i)；Optuna 新轮
   （`arch_v3_joint.json`），输入 baselines_v3/mtp_model_v3 口径。
8. **30 项整改统计**：v2 逐行 13✅/10🔄/7📅 → 本轮 #14（Sobol）、#19（复用求解器）完成，
   现 **15✅/9🔄/6📅**（RECTIFICATION_LEDGER 与 v2 §一 逐行核对一致；交接指令中 15/8/7 与仓库不符，以仓库为准）。
9. **17 项准入分类**：`docs/ADMISSION_17.md` 逐条区分 CPU 可完成 / 必须真机；
   剩余 10 项中 P0.6 为纯 CPU 任务，P0.1/P0.2/C03 的 CPU 部分已完成，不得笼统归硬件依赖。
10. **三文档同步**：v2 方案、REQ_TRACE_MATRIX（R07/R08/R09/R10/R11 行更新）、
    MASTER_TASK_LEDGER（本段）全部回写；main 提交。

## V. 2026-12-11 接管轮（主 Agent 接管，HEAD ed95fd6 → 5bd0811）

- **接管核验（八项复测）**：HEAD ed95fd6 工作区干净；smoke_math_tools ALL_PASS=True；
  test_math_models 10 passed；baselines_v3 复算 121.96/147.94/179.77/201.43 逐字一致；
  Slurm [REDACTED_CLUSTER] 69 节点/8832 核；git fsck 无 error。SSH 凭据文件（用户渠道）就位。

- **R06 MoE 生产接线（完成，CPU 已验证）**：交接阻塞点（quant_method.apply 内含
  routing）经数学建模解决——modular 路径 forward_modular 接收预计算 topk_ids，
  无需触碰 routing。新增间接索引内核 q4_moe_bf16_grouped_indirect.hip：
  expert-id 间接索引（权重零拷贝；权重复制方案 Roofline 否决：+1.28 GiB/step）。
  down 单输入 SwiGLU 变体（h 寄存器内消费）。同库编译 libq4moe_bf16.so（RC=0）。
  CPU 差分（作业 1403532）ALL_PASS=True：量化地板 linf≤3.7e-3、成对置换乱序不变量
  逐位一致、边界形状全过。Z3（作业 1403598）ALL_PROVEN=True：守卫语义下
  W/Y/X 索引必在界内、eid 守卫前提 UNSAT、ROWS4 尾部块守卫必要性 SAT。
  生产接线：moe_fused.py ctypes 守卫层 + patch_moe_fused.py 幂等 patch
  （venv unquantized_fused_moe_method.py forward_native，.q4bak 备份）。

- **GDN A/B/C 数学决策（完成，语义澄清）**：生产 output_gate_type=sigmoid
  （config.json 实测），RMSNormGated(sigmoid) 在 _output_projection——与 v3
  的 silu 输出门不同语义。A 内核 silu 门控融合不适用；A/B/C 无门控版缺 conv1d
  严格劣于已接线 conv+scan（q4_gdn_conv_scan.hip 已含 conv+scan+门控前计算）。
  C 级（T 步单 launch）保留为 MTP 多 token 专用候选（适用域审计支持单 token
  收益 0）。**结论：A/B 级不接线（数学依据：语义不匹配+无增益），C 级待 MTP
  场景再评估**——不因"内核已完成"强行接线。

- **GDN 无 aiter 回退（核验完成）**：decode 回退链 causal_conv1d_update
  （vLLM 原生 ops/causal_conv1d）+ fused_recurrent_gated_delta_rule_packed_decode
  （FLA Triton）均无 aiter 依赖；forward_hip 的 aiter 仅用于投影，缺失时走
  forward_cuda（torch）。回退结构已满足"无 aiter"要求。

- **R07 前置（完成）**：MoE All-to-All 不存在于 Qwen4Exp TP2 生产路径
  （use_ep=moe_parallel_config.use_ep，Qwen4Exp 未启用 EP；all2all_utils 仅
  EP 配置使用）。R07 通信预算中 MoE a2a 项应剔除（待真机复核后修订台账）。

- **质量门禁（用户规范落地）**：tools/preflight.py 六模式统一入口（py/shell/
  upload/patch/z3/submit）；ruff 0.17.7 离线部署（--break-system-packages）；
  AGENTS.md §8 超算规范 + §9 质量门禁；同类错误根因（Z3 变量×2、引号×4、
  上传错乱×1、参数顺序×3）已建自动化防护。build_ops.sh gfx936 增强段。

- **Slurm 作业台账**：1403092/1403229/1403338/1403353/1403498/1403532（CPU 差分
  迭代）1403579/1403598（Z3 证明）；全部 --gres=none、8/4 核、git_sha 头。

## 2026-12-13 13:35 TP2 逐级优化
- OPT1 GDN 设备索引基线、OPT2 HC 预判与诊断、OPT3 MoE 安全分派及真机差分。进行中，基线 cd88f66，证据 q4tmp/opt_20261213_1335。
- OPT1–3 已接入并完成阶段实机验证，采用原生 GDN / MoE、HC 预判、原生分片词表投影和仅解码整图。512 token 实测 19.502 tok/s，跨批次差异、100 tok/s 目标与完整数值验收仍待处理，详见 TP2_DECODE_20261213.md。

## 2026-12-13 TP2 QSA decode TopK

- QSA block selection experiment on 2fc644f. Isolated gfx936 graph replay and exact index comparisons passed for widths 64-2048 and row counts 1 and 4. Trial and evidence: q4tmp/opt_20261213_1335/qsa_topk/. Live TP2 acceptance pending.
- Live TP2 acceptance passed via the AMD FlagOS fallback. The initial NVIDIA compatibility hook never activated and was reverted. Both AMD workers dispatched 2112-column, 512-block selection during graph capture.
- Exact synthetic indices for ties, empty rows and negative infinity. At 2112 columns and one row, isolated graph replay improved from 202.37 to 130.55 us. API median improved from 19.594 to 19.827 tok/s with six exact serial output hashes. For a 2304-token prompt plus 128 generated tokens, hashes matched and TPOT improved from 51.524 to 49.640 ms. The preexisting batch-vs-serial difference persists. Evidence: q4tmp/opt_20261213_1335/qsa_topk_amd/.
- GDN gated RMSNorm isolated replay improved from 26.16 to 2.14 us for one token, but batches of 4 and 16 differed in 3 BF16 elements each. This candidate stays experimental. Evidence: q4tmp/opt_20261213_1335/qsa_topk/bench_gdn_norm.log.

## 2026-12-13 GDN gated RMSNorm decode

- Study launched from b20035c. Match the live sigmoid gate, FlagGems mean and reciprocal-square-root semantics, and BF16 output before considering TP2 activation. Evidence: q4tmp/opt_20261213_1335/gdn_norm_exact/.
- Accepted the single-token gfx936 fused sigmoid gated RMSNorm. The production entry matched 1,048,576 BF16 elements in the strided gate smoke test and measured 25.435 to 2.127 us per graph replay. TP2 median 19.827 to 20.22 tok/s, six serial SHA matches. Long context TPOT 49.64 to 48.836 ms with exact output. The existing kernel remains the batch and layout fallback. Q4_GDN_SIGMOID_NORM=0 disables the fast path.

## 2026-12-13 GDN Q/K history repair

- Repair all Q/K channels and remove cross-block history races in the experimental HIP kernel. Verify actual GPU outputs and history before accepting the source. Artifacts: q4tmp/opt_20261213_1335/gdn_history/.
- gfx936 standalone regression passed for 1, 2, 3 and 5-token launches, Q/K-to-V ratios 1 and 2, BF16/FP32 history, plus 4 consecutive graph replays. All Q/K and V history channels matched after every replay. Reproduce with acceptance/math/verify_gdn_history_gfx936.py LIBRARY. The live GDN recurrence still uses the native device-slot path.

## 2026-12-13 HC tracing and TP2 graph control

- Optional HC diagnostics are local-only, atomic and throttled to one snapshot per second. The capture/compile guard and disabled path passed isolated verification.
- TP2 startup pins one configuration snapshot per launch. q4ctl file edits and graph epochs are staged until restart. Verified isolated rank imports across file mutation, CLI CPU checks, and a live TP2 restart on 8101. Both QSA and single-token GDN dispatch remained active. Serial token hashes matched, with 20.518 tok/s in this validation run. Artifacts: q4tmp/opt_20261213_1335/gdn_history/.

## 2026-12-13 BF16 MoE Top-8 repair

- Isolate a versioned Top-8 expert ABI for TP2. Compare broadcast input, gate/up split, BF16 SwiGLU and FP32 router weighting to the framework. Evidence: q4tmp/opt_20261213_1335/moe_top8/.
- User reprioritized: preserve the isolated MoE prototype as an experiment, stop implementation work, and use the framework route for numerical records.

## 2026-12-13 RCCL A/B and GDN shared-input linear projection
- ProcessGroupNCCL graph recapture A/B used the live Torch/RCCL path, with 83 BF16 4 KiB AllReduce calls, 36 KiB and 8-byte AllReduce, and vocabulary AllGather. Default and repeat were 14.797/14.855 us per 4 KiB call. Ring+LL 15.508, Tree+LL 14.843, Ring+Simple 26.771, LL with one channel 16.778 us. All elementwise comparisons passed. Tree+LL regressed 36 KiB and LL/one channel regressed AllGather. Keep default runtime communication settings.
- Historical 12 s trace union: device idle 34.43%/20.77% across TP0/TP1. The profile accumulated kernel time is not a measured communication-only speedup budget. No live throughput gain claimed from the configuration sweep.
- GDN projection experiment gathers QKVZ (6144 rows) and BA (32 rows) with the same 2048-wide input on each rank. Eight-layer graph microbench: 83.467 to 55.202 us per layer at one token; 84.125 to 56.020 us at four tokens. Exactly matched 3,952,640 synthetic BF16 elements. Live TP2 validation in progress. Artifacts: q4tmp/opt_20261213_1335/rccl_ab/.
- Grouped the historical trace by HIP API 263 (hipGraphLaunch). Each of 199 complete decode replays had 443 linear_kernel events and 81 Generic_4 events per rank; generic payload size was not recorded in the RCCLOPS table. Median replay spans were 38.055/41.342 ms, with near-zero median gaps between recorded GPU operations inside a replay. The 20.77% idle sample is a whole-window statistic, not a measured graph-internal idle budget.
- The packed GDN pair reached actual TP2 graph capture at 52.94 GiB model residency per rank. Serial and 128-token long-context hashes remained exact, but median was 20.482 vs 20.518 tok/s and long-context TPOT was 48.709 vs 48.836 ms. Its two installed files were restored byte-for-byte. No model projection or RCCL settings change is enabled.
- Restored baseline concurrency gate: greedy seed 123 at concurrency 2/3/4, three rounds, 24 generated tokens per case. 19/27 matched serial; eight diverged, with all four serial post-checks exact. Divergence seen at all three requested concurrency levels. Example: prompt 2 changed at token 11 from 96718 to 111728 and the top candidate log probabilities reordered. Root cause remains unassigned; MTP stays disabled. Raw evidence: rccl_ab/concurrency.log.

## 2026-12-13 TP2 graph submission skew

- Paired 198 historical decode graphs by identical ordered kernel names and nearby GPU completion, then verified matching collective boundaries. The paired TP1-minus-TP0 graph span was +3.272 ms. The noncollective sum was -0.054 ms. The first Generic_4 AllReduce took 0.020/3.291 ms (TP0/TP1) and finished within about 1 us. The TP1 host hipGraphLaunch began 3.268 ms earlier. Each rank reached its first collective about 0.420 ms into the graph.
- Repeated on the live split-K config from cc845e3. The primary profiler A/B/A windows contained 127/127/126 matched pairs, each with 1,991 kernels and 81 Generic_4 events per rank. In the second default window the paired host submit skew was -3.254 ms, first AllReduce duration delta +3.254 ms, and graph finish skew +0.001 ms. Paired noncollective deltas across these windows were +0.052 to +0.081 ms. The first default window showed a smaller 1.240 ms submission skew. The skew is present before graph execution, and graph-start latency after hipGraphLaunch entry was about 20 us per rank.
- Both cards sampled at 1500 MHz SCLK and 1800 MHz MCLK under the unprofiled decode workload. On the restored normal service, local NUMA binding of the two worker launch threads measured 35.348 / 33.537 / 34.619 tok/s (default / pinned / default), with an identical 256-token SHA. Both worker masks were restored to 0-127. Keep the existing TP2 layer and tensor layout.
- The prior 10.1 ms/token is an aggregate trace duration that includes waiting and multiple collective types. The isolated 14.8 us measurement is for a 4 KiB AllReduce. Generic_4 events do not expose their payload size in these trace records. The paired result identifies wait at the first collective, with little difference between the ranks' compute, and does not establish an end-to-end speedup budget.
- Evidence under q4tmp/opt_20261213_1335/tp2_balance/: historical/ and profile_A, profile_B, profile_A2 contain per-family and per-position CSVs. splitk_profile.db is the preserved trace. The exploratory files named unprofiled_A/B/A2 still contain trace events after the DTK stop command and are treated as profiled. The normal_A/B/A2 files were recorded on a fresh process without the profiler. Service health returned 200 with Q4_GEMV_SPLITK=1.

## 2026-12-13 split-K per-token kernel accounting

- Recomputed arithmetic means from all events in 126 paired steady M=1 graphs. Each graph has 1,991 events, including 1,910 noncollective kernels and 81 Generic_4 collectives. Noncollective totals are 13.990964/14.128927 ms/token on TP0/TP1. Top 17 names cover 91.15% of TP0 compute and top 20 cover 95.36%. The GEMV main and reduce kernels each launch 443 times and sum to 5.416737 ms/token (38.72%). All 37 noncollective names and both ranks are recorded in reviews/TP2_KERNEL_TOP20_20261213.md and the adjacent CSV.
- Across 124 complete neighboring graph intervals after removing an interval with an unmatched graph, each rank additionally launches 62 kernels outside the graph. This sample therefore has 2,053 events per decode cycle. The reported 2,081 count is not reproduced in this trace window. Trace source: q4tmp/opt_20261213_1335/tp2_balance/splitk_profile.db, profile_A2. Mean durations include profiling overhead and can differ from earlier per-graph medians.

## 2026-12-13 merge single-partition GEMV output

- For a real split count of one, the gfx936 GEMV main kernel now performs the reducer's FP32 zero-add and BF16 RNE store directly. This removes one kernel launch and the intermediate scratch round trip for each eligible GEMV. The ABI and existing per-layer scratch reservation are retained.
- Same-device baseline/candidate checks passed for 10 shapes and M=1,2,3,4,8,16, covering 5,014,592 BF16 elements. Row-zero M-invariance and graph replay with changed inputs were exact. Graph microbench examples: 2048x2048 11.415 to 9.907 us, 4096x2048 18.942 to 17.075 us, 6144x2048 25.452 to 23.430 us.
- Live 8101 A/B with the same split-K configuration: median over five 48-token requests 34.792 to 35.189 tok/s (+1.14%). The 256-token request measured 35.229 to 35.907 tok/s (+1.92%), TPOT 28.385 to 27.850 ms. All six serial hashes and the 256-token SHA matched the baseline exactly. These are one before/after service experiment, with measurement noise still possible.
- The candidate three-request concurrency check had same_batched=[false,true,true], with all serial reuse checks exact. The known concurrency reproducibility issue remains open. Source: q4tmp/opt_20261213_1335/gemv_s1_merge/ (baseline.so, candidate.so, verify_merge.py, verify_merge.log, baseline_live.jsonl, candidate_live.jsonl, baseline_256.jsonl, candidate_256.jsonl).

## 2026-12-13 concurrent GDN first-divergence investigation

- Inspected in user order. All 1,620 actual same-input sigmoid norm comparisons matched. First finite matching-prefix discrepancy occurs in core_attn_out before norm, at zero-based layer 4 on TP1 and layer 9 on TP0, during decode mixed with another request's prefill. The four-request eager run reproduced token 3 changing 17 to 16, so graph padding is not required for this case.
- Observed state slots remained stable and distinct. Actual linear inputs were contiguous with rows 1-10, with no GEMV/GEMM threshold crossing. Deployed QSA top-512 same-row tests passed for rows 1/2/3/4/16/64, tied/zero/random scores and six visibility lengths.
- Pure and mixed decode dispatch different recurrent implementations. With identical FP32 initial state and inputs, the packed and generic kernels wrote 91,008 / 67,363 / 44,310 different state elements in three seeds (max 7.45e-9). Later BF16 outputs differed during repeated state updates. Convolution-only output/state comparisons passed those seeds. This establishes a GDN numerical state-drift mechanism, with common-path end-to-end verification still pending.
- Evidence and diagnostic limitations are in docs/evidence/reviews/GDN_CONCURRENT_FIRST_DIFF_20261213.md. Raw snapshots and probes are under q4tmp/opt_20261213_1335/concurrency_layers/. Initial step=-1 diff files were superseded by embedding-aligned comparisons. Production 8101 restored to normal graph configuration with split-K enabled and health 200.

## 2026-12-13 GDN recurrent consistency and MTP activation

- User requested repair and MTP activation. Unify standalone decode with the mixed/speculative recurrent arithmetic, preserving BF16 activations and FP32 state. Artifact directory: q4tmp/opt_20261213_1335/gdn_fix_mtp/. Concurrency, graph replay, speculative state rollback and live output checks remain required before enabling MTP.
- GDN-only live gate improved to 23/27 but failed one four-request group. The four prompt lengths are 4/6/3/6 tokens (19 total), crossing the prior 16-row Linear dispatch boundary. An opt-in Q4_GEMV_SPLITK_PREFILL path reuses resident scratch in at most 16-row chunks. Three real weight shapes passed exact output checks at rows 1/2/4/16/17/19/24/32/64/129 and three 19-row graph replays. Framework GEMM differed at 7/4/9 BF16 elements in the 19-row controls. Full-chain attribution and MTP activation remain pending.
- With shared recurrence plus opt-in all-row GEMV, the short gate passed 27/27 at true concurrency 2/3/4. Extended 128-token mixed-arrival tests passed 13/14: the AI-history request diverged at token 22 when a long prefill was admitted after 1 second; the long request remained exact. Full mixed-prefill/decode correctness remains unresolved. Following the user-approved single-user mitigation, proceed with max_num_seqs=1 and one-token MTP, with concurrent API callers queued, and require cross-mode token identity before accepting activation.
- Accepted single-user MTP after fixing VLLM_GDN_DECODE_KERNEL=triton: eight serial comparisons / 1,536 final tokens exact against repaired non-MTP; repeated serial results exact; 27/27 queued short checks and 14/14 queued long/delayed-arrival checks exact. Median 48.098 tok/s; four 256-token measurements 49.429/48.007/49.119/48.092 tok/s. Accepted draft count 1,906 of 2,350 (81.106%). The earlier automatic CUDA fused GDN MTP launch failed all eight baseline comparisons and is rejected; its 49.932 tok/s is not an accepted result. Normal-vs-fused standalone Norm fixtures were exact, so the internal cause of that complete fused-branch mismatch is not assigned to Norm alone.
- Canonical tools/serve_tp2_decode.sh now enables one-token MTP, split-K and its prefill extension, pins Triton GDN, and limits admission to one request. Other API requests queue. BF16/FP32 precision, 8192 context and 0.92 memory utilization remain unchanged. Q4_MTP_TOKENS=0 opts out on restart. Source/installed byte identity, library SHA, shell/Python preflight and health 200 verified. APIServer 224829 is the validated process. Source repair: 6e10500; details: docs/evidence/reviews/GDN_MTP_ENABLE_20261213.md. General mixed-batch consistency and 100 tok/s remain incomplete.

## 2026-12-13 reboot and public OpenAI API experience

- User requested external port 6666. Start the verified single-user MTP backend on loopback 8101, with an authenticated /v1-only gateway on 6666. Credentials are outside Git, mode 0600. Startup and chat/stream/auth checks pending. Evidence: q4tmp/openai_experience_6666/.
- Public experience accepted at HTTPS c-2130966537216475138.[REDACTED_HOST]:58043, internal gateway 6666 -> loopback backend 8101. API Key required for /v1; unauthenticated models=401, /invocations=404, health=200. Actual Windows direct requests passed authenticated model listing, nonstream Chinese chat and incremental SSE (55 content events over 2060.9 ms, DONE received). System proxy unchanged.
- Resolved the initial missing-template HTTP 400 by selecting the checkpoint-supplied tokenizer-compat and Jinja template. A matching config.json metadata copy enables vLLM tokenizer config discovery. No model tensor or numerical kernel changed. BF16 TP2 / FP32 state / MTP=1 / max_num_seqs=1 / 8192 / 0.92 remain pinned. APIServer 3208, gateway 719. Reusable tools/start_openai_experience.py and tools/openai_experience_gateway.py pass Python preflight; served JavaScript passes node syntax verification; launcher is idempotent on the running service. Details: docs/evidence/reviews/OPENAI_PUBLIC_API_6666_20261213.md.
- User reported tool_choice=auto HTTP 400 on the public API. Added enable-auto-tool-choice and the built-in qwen3_xml parser matching the checkpoint XML tool format. A CPU-only parser fixture returned multiply(a=6,b=7) with integer types preserved. Backend reload in progress; real auto-tool round trip and streaming tool-call verification remain pending. Model settings, endpoint and API Key remain unchanged.
- Auto-tool public integration passed after reload: multiply(6,7) -> client tool result 42 -> assistant 42; streamed multiply(8,9) emitted four tool deltas and finish_reason=tool_calls/DONE; plain chat replied OK. Normal gateway chat/SSE regression passed on backend 8205. The original missing-auto-tools HTTP 400 is fixed; a later independent 400 is awaiting updated client error details. Details and evidence are appended to OPENAI_PUBLIC_API_6666_20261213.md.
- Classified the later 400s: the client first requested max_completion_tokens=128000 against an 8192 context; a direct 2048-budget request passed. Subsequent request-shape-only diagnostics captured two oversized inputs: system content 6358 characters, manual user content 2 characters, three additional user-role contents (1006/4832/262 or 1006/4832/1802 characters), 35 tool schemas totaling 36680 JSON characters, bodies 48955/50532 bytes, output budget 1. A control request containing only 12 passed with 25 prompt tokens. This establishes client-assembled input overhead, not the two digits themselves. No message text or API Key was recorded. Temporary diagnostic gateway restored to normal after capture; backend unchanged.


## 2026-12-14 no-card HIP candidate repair

- User prioritized the previously modeled HC, MoE and GDN conv+scan HIP kernels. No `/dev/kfd` and no 8101/6666 listener; this round used source review, CPU math checks and gfx936 offline compilation only. All three are `待硬件验证`; no production library or default dispatch was activated.
- HC candidate now targets real 4x2048 geometry, preserves BF16 Linear-to-SiLU and Linear-to-sigmoid rounding, tiles up/mix 128 columns per CTA, and rejects pre-v2 libraries. The existing opt-in is additionally gated by `Q4_HC_HIP_CANDIDATE=1`; default behavior is unchanged.
- MoE candidate now broadcasts the input over routed experts, separates gate/up, rounds BF16 SwiGLU intermediate, validates `N1=2*K2`/`N2=K` and Top-8, and retains FP32 router weights. The prior CPU test modeled `silu(h)*h`; it now includes a distinct gate/up counterexample and passes. Current monolithic MoE dispatch remains native.
- GDN candidate adds an indexed BF16/FP32 ABI with device int32 slot pointer and separate conv/SSM slot strides. Current native conv+recurrent production path remains selected pending graph replay, rollback and full-chain equivalence.
- Three isolated shared libraries compiled for gfx936 under `q4tmp/hip_candidates_20261214`; `tools/build_hip_candidates.sh` passes shell preflight and reproduces the libraries under `repro/` without replacing production libraries. Python compile and corrected MoE CPU tests pass. Overlay and installed Python bytes match. `tools/preflight.py py` passes for the CPU reference; standalone import smoke of overlay modules is blocked by package-relative imports/missing GPU runtime in the no-card environment. Details: `docs/evidence/reviews/HIP_CANDIDATES_20261214.md`.
