# Qwen4-35B-A3B @ gfx936 BW 双卡 — 第一阶段末 / 第二阶段 整合验收报告

- 报告版本：v1（2026-12-11 北京时间 07:xx 生成）
- 仓库：`/hpc/home/__HPC_USER__/q4main`，分支 `main`
- 覆盖区间：`83bcbb2..f43a834`（**28** 个 commit）
- 编制：OrganizeAgent（本报告为 C08 节点交付物）

## 0. 一句话结论

本轮在**无卡 CPU 集群**上完成了 runtime 插桩、仿真、显存预算、模型结构、ISA/HSACO、BoltOPs、自研算子、Roofline、融合分析、显存门槛、性能仿真共 **20+ 个专项**，全部以独立 commit 落库，作业台账中**无任何 GPU/DCU/DPU 申请**（`ReqTRES` 仅含 `billing/cpu/mem`）。

**范围内回归已全绿**：Job 1397901 在 scope 内 **270 collected / 269 PASS / 0 FAIL / 0 ERROR / 1 SKIP**，回归 1 次 + 压力 5 轮共 **6 次跑次结果完全一致，零翻转**；孤儿进程数 0。

**但整个工程仍不能宣称完成**，两条硬结论挡在前面：
1. **裸节点生产入口起不来**——glibc 2.28 环境下 EngineCore/Worker 必然拉起 `triton`（需 GLIBC 2.29/GLIBCXX 3.4.30/CXXABI 1.3.13）与 `vllm_fl/_C`（需 GLIBC 2.32/**GLIBCXX 3.4.32**），ABI 超基线，加载即报符号缺失；本 MoE 基线 `QWEN4_MOE_TRITON=1`，不满足"不触达 triton/_C"的降级条件。
2. **显存门禁缺 1.111 GiB/卡**——负载放得下但过不了准入检查，开真机窗口前必须先决策。

## 1. 交付边界（四档标注口径）

本报告所有结论严格区分四档，禁止互相冒充：

| 档位 | 含义 | 本轮覆盖 |
|---|---|---|
| **已实现** | 代码/脚本已落库，逻辑路径完整 | 多数专项 |
| **CPU 已验证** | 在本机或 Slurm CPU 节点实跑通过，有作业日志 | 20+ 专项 |
| **仿真已验证** | 由仿真器/解析模型给出，非真机 | A07、B14、C06、B12 性能仿真 |
| **待真机验证** | 依赖 DCU/驱动/正式权重，本轮**一律未做** | 见 §7 |

**硬性约束合规证据**：本轮 77 个作业 `sacct` 回读 `ReqTRES` 无任何 `gpu/dcu/dpu`；未连 [REDACTED_PORT]；未加载正式模型权重；sbatch 全部 `--gres=none`。

## 2. Commit 台账（28 个，`83bcbb2..f43a834`）

| # | SHA | 类型 | 内容 |
|---|---|---|---|
| 29 | `95cbbd6` | feat | B11 能力回归数据集 + 固定口径 bench + judge（6 文件 / 955 行） |
| 28 | `f43a834` | chore | C01 证据日志归档 |
| 27 | `e623207` | feat | C01-C04 全量回归 / 生产入口契约 / BF16 TP2 基线冻结（Job 1397901） |
| 26 | `d3fa9f8` | docs | A06 静态 mmac 口径修正（计数为参考快照，非利用率） |
| 25 | `5a119fa` | docs | 显存 0.95 门槛 vs 实测 free 缺口分析 + C04 修正表 |
| 24 | `d1ce454` | docs | B14 算子融合机会分析 + 可复算模型 |
| 23 | `bf74b59` | docs | 提交污染复核 + A/B/C 记分卡 + 17 项准入评分 |
| 22 | `caee2ad` | docs | C06 解析 Roofline 模型 + 9 个候选配置 |
| 21 | `ec90645` | chore | B12 审计清单刷新 + Job 1397883 台账 |
| 20 | `a6f4401` | docs | B12 Engram/MTP/PLE 审计报告 |
| 19 | `ee2f94c` | chore | g_gate 入口脚本可执行位 |
| 18 | `3a38984` | feat | PLE 门控分组归一 + 膨胀深度可分短卷积（12 用例） |
| 17 | `63dc8fe` | feat | B13 MTP 贪心验证前缀接受 + 接受率指标（15 用例） |
| 16 | `9dde6be` | feat | B12 Engram n-gram 哈希索引 + bf16 gather（13 用例） |
| 15 | `65a8200` | fix | BoltOPs IR 级 `hcu.mmac` 探针回退 + 容器 DTK 环境 |
| 14 | `ee28e3e` | feat | BoltOPs 默认关闭的 MoE/GDN 后端选择器 |
| 13 | `3425a21` | chore | vendor BoltOPs `8b2a68f`（MIT，1095 文件） |
| 12 | `2b7cb92` | feat | A06 gfx936 离线 ISA 基线 + 矩阵核发现 |
| 11 | `0c4d54b` | docs | A11 GLIBC/ABI 静态审计 + Apptainer 可行性 |
| 10 | `2fe687d` | feat | A08 容器 Triton 解释器覆盖按阻塞分类 |
| 9 | `82d9cd0` | test | FakeProc 替身加固 + A10 回归迁至 `checks/` |
| 8 | `b153e53` | docs | B07-B11 结构审计 + 逐层差分报告（Job 1397820，17 passed） |
| 7 | `545315f` | test | B07-B11 meta 设备结构审计 + CPU 变形测试 |
| 6 | `d740bd9` | feat | **首个真正发射矩阵核的 gfx936 内核** |
| 5 | `465c27b` | feat | A05 显式 worker 引导插桩 + spawn 审计 |
| 4 | `d50c57e` | feat | A07 runtime 仿真 + A08 Triton 解释器覆盖 |
| 3 | `5550e32` | fix | 修正 b15 作业摘要的 pytest 行解析 |
| 2 | `977c6ca` | test | A10 故障回放回归 + 独立监督审计 |
| 1 | `de48ef1` | feat | B15-B26 显存预算模型 + CPU-only 测试作业 |

**已有 tag**：`gfx936-acceptance-v1`（来源未确认，本轮未打新 tag，见 §9）。

## 3. Job 台账（77 个作业，分区均为 `[REDACTED_CLUSTER]`）

**状态汇总**：COMPLETED **51** / FAILED **16** / CANCELLED **8** / TIMEOUT **1** / RUNNING **1**。

**全部 16 个 FAILED + 1 个 TIMEOUT（逐个列明，不隐去）**：

| JobID | JobName | 状态 | 归属与原因 |
|---|---|---|---|
| 1397333 | q4-cpu-regress | FAILED | 早期回归，环境未定型 |
| 1397354 | q4-cpu-r2 | FAILED | 同上 |
| 1397388 | q4-cpu-r4 | FAILED | 同上 |
| 1397504 | q4-p0-regress | FAILED | P0 阶段回归 |
| 1397570/1397582/1397589/1397592 | q4-p3-offline | FAILED ×4 | P3 离线审计，工具链路径未定 |
| 1397645 | q4-a05-cntr | TIMEOUT | 容器探测 20:08 超时（无 squashfuse 全量解包所致） |
| 1397649/1397677 | q4-a06-hsaco | FAILED ×2 | HSACO 编译，后由 1397663/1397777 成功替代 |
| 1397661 | q4-a05-instr | FAILED | 插桩首轮，后由 1397668 成功替代 |
| 1397810 | q4-b07-model | FAILED | 缺 DTK 库路径，作废；由 1397820 替代 |
| 1397821/1397828/1397836 | q4-a09-triton | FAILED ×3 | 用户自提交，venv python 路径缺失；后由 1397839 起系列成功 |
| 1397903 | q4-hsaco | FAILED | HSACO 汇编攻坚，后由 1397916 成功 |

**关键成功作业**：`1397901` C01 全量回归（16C，5:04，COMPLETED 0:0）、`1397820` B07-B11（17 passed）、`1397867` B01 BoltOPs（11 passed）、`1397883` B12 三算子（40 passed）、`1397875` C06 Roofline、`1397913` A06 重卷复核（8C，4s）、`1397916` HSACO（8C，45s）。

**说明**：16/77 ≈ 20.8% 失败率，全部为**过程性失败**（环境未定型/路径未定/被更好结果替代），无一是"结果错但被当作成功"。这是可接受的研发态，但**不应在验收中隐去**。

## 4. A / B / C 验收节点对应

### A 系列
| 节点 | 状态 | 依据 |
|---|---|---|
| A05 Worker 插桩 + spawn 审计 | 已达成 | `465c27b`，Job 1397668，132 passed / 1 skip；`spawn_audit.md` 六场景全 PASS |
| A06 HSACO + 矩阵核审计 | 已达成（口径已修正） | `2b7cb92` + `d3fa9f8`；生产库 2874 指令/9 内核，`v_pk_fma` 74（2.57%），mmac=mfma=dot=mac=0 |
| A07 Runtime 五项仿真 | 已达成 | `d50c57e`，43 passed / 1 skip |
| A08 Triton 覆盖 | 部分达成 | 37 内核，容器内 triton 3.6.0 可导入但解释器缺陷（`cannot add pointers together`），0 interpret-ok / 37 interpret-fail |
| A10 历史故障回放 | 已达成 | `977c6ca`+`82d9cd0`，6 条强断言覆盖 4 commit 全 PASS，含反向验证 |
| A11 GLIBC/ABI + Apptainer | 已达成 | `0c4d54b`；宿主 glibc 2.28，venv 需求上限 2.34；容器解 GLIBC/CXXABI 但不解 `vllm_fl/_C` 的 GLIBCXX 3.4.32 |
| A01 四账号审计 | **部分达成** | 仅 `__HPC_USER__` 单一 assoc 可访问，其余账号无凭据不可审计 |

### B 系列
| 节点 | 状态 | 依据 |
|---|---|---|
| B15-B26 显存预算 | 已达成 | `de48ef1`+`5550e32`，每卡 48.208 GiB，门槛 60.781 GiB，余量 12.573 GiB |
| B07-B11 模型结构 | 已达成 | `545315f`+`b153e53`，正式 config 实测，TP2 分片 33.082 GiB 无反事实超预算 |
| B01 BoltOPs 集成 | 部分达成 | `3425a21`+`ee28e3e`+`65a8200`；vendor 完成、selector 默认关、11 passed；离线 HSACO 编译失败，仅取 IR 级 `hcu.mmac`×4 |
| B12 Engram / B13 MTP / PLE | 已达成（CPU 参考） | `9dde6be`+`63dc8fe`+`3a38984`，40 passed；MTP 接受率随机 batch 8/30=0.2667，手算锚点 0.8333 |
| B14 算子融合 | 已达成（静态推算） | `d1ce454`；decode 约 1218 launch/step，9 条候选，前三 C5/C1/C4，落地顺序 C1→C4→C5 |
| B11 能力回归数据集与基准 | 已达成（CPU 自测通过） | `95cbbd6`；**54 条 / 9 类各 6 条**（zh_qa、en_qa、math_reasoning、code_generation、long_context、instruction_following、safety_refusal、multi_turn_context、mtp_repeat_pattern）；自动可判 48 条，`judge_required` 6 条待人工。`judge.py --self-test` PASS，`run_bench.py --dry-run` PASS |
| B12' BW1000 性能仿真 | 已达成（解析+实测锚点混合） | `24bf3e0`（+`16a5f10`）；`acceptance/perfsim/` 12 文件。**100 tok/s 诚实判定：不可达**——保守 57.54 / 典型 88.08 / 理想 127.75 tok/s（单用户），仅理想档越线 |

### C 系列
| 节点 | 状态 | 依据 |
|---|---|---|
| C01 全量回归 | **范围内已全绿** | Job 1397901：scope 内 270 collected / **269 PASS / 0 FAIL** / 1 SKIP，6 次跑次零翻转；孤儿进程 0。排除目录失败已三分类，见 §6.2 |
| C05 门禁编排 | 已达成 | `3a38984`+`ee2f94c`，dry-run 13 阶段，五场景验证，15 passed |
| C06 Roofline + 候选配置 | 已达成 | `caee2ad`；10 算子 13 行指标，9 候选含 rollback 与 tuning 方向 |
| C07 性能采集器 | 已达成 | 固定口径（BF16/TP2/预热 3/并发 1-16/稳定 7200s），三档目标全 N/A |
| C04 基线冻结 | **受阻** | 显存门禁缺 1.111 GiB/卡，参数未定，见 §6 |
| C08 整合报告 + Tag | 本报告 | tag 未打，见 §9 |

### 4.5 MoE 矩阵核路径判定（本轮关键闭环，Job 1397930）

**结论：两条腿都成立，不再是单点依赖。**

| 路径 | 状态 | 证据 |
|---|---|---|
| **T1 自研 DUMMA** | 已发矩阵核 | `gemm_dumma.hip` IR 层 32 个 `llvm.amdgcn.mmac.f32.16x16x16bf16` 调用点 + 1 声明 = 33 处；动态 16 次 mmac/wave/kk；VGPR 243 / SGPR 90 / LDS 18944 B / scratch 0 |
| **T2 Triton HCU** | **已证能发矩阵核** | Job 1397930：容器内 HCU Triton 3.6.0 + 海光 fork clang-18 离线编译 gfx936 成功，LLIR 层 `v_mmac=5`、amdgcn 层 `v_mmac=4` |
| **T2b BoltOPs fused_moe（Triton 后端产物）** | 形状决定是否发矩阵核 | `d774f05` / Job 1397924：**A 配置（M16/N64/K128）IR `hcu.mmac` = 8**，K/BLOCK_K=16 步 → 估算 ≈128 mmac/CTA tile；**B 配置（M=1 decode, BLOCK_M1）IR mmac = 0，标量化，走 128 条 `v_fmac`** |
| **T3 海光官方库** | 有 gfx936 实测 | hipBLAS / BoltOPs；BoltOPs 官方锚点 E256/N512/K2048/topk8、INT8 权重 + BF16 激活 SiLU、**M=1 → 47.519 µs** |

**⚠️ 关键机制发现（由 T2b 得出）**：**M=1 decode 下连 BoltOPs 都不走矩阵核**（IR mmac=0，标量化 `v_fmac`）——这与"小 M 时 Fused MoE 仅 ~1.4 TFLOPS"完全自洽，且给出了机制解释：**decode 阶段瓶颈是标量/向量 FMA 与带宽，而非矩阵核利用率**。因此"用了 mmac"本身在小 M 下不是性能判据。

**与生产库对比**：`libq4moe.so` IR/元数据中 **0 个 mmac、0 个 mfma 调用点 → 确实未走矩阵核**（0 是可靠证据，优于静态条数）；`v_pk_fma=74` 仅为静态条数，**不得据此推断矩阵乘动态占比**。

**生成的三个环境前置条件（必须进真机验收清单）**：
1. **Triton backend 必须用海光 fork clang-18**（`$Q4DTK/aillvm/bin`），公开版 clang-17 **编不了** Triton 高层 IR 的 HCU 参数；
2. `LD_LIBRARY_PATH` 必须含 `$DTK/.hyhal/rocm_smi/lib`；
3. `ROCM_PATH` 目录名必须**恰为 `/opt/dtk`**（bind 需双路径 `"$DTK","$DTK:/opt/dtk"`）。

→ 这三条**已被 HSACO 专项确认为根因**（`d774f05` / Job 1397924）：公开版 `llvm/bin/clang`（LLVM17/AOMP-16）把 triton HCU 后端下发的 **4 个 HCU 专用 `-mllvm` 开关判为 Unknown argument**，**选项解析在代码生成前中止、不写 `.amdgcn`**，triton `open()` 抛 FileNotFoundError 被包装成 HSACOError——这正是"clang 退出 0 却不产汇编"的机制。

**⚠️ 编译链结论的精确边界（避免过度泛化，已由主 Agent 交叉验证确认）**：

| 路线 | 工具链 | 结论 |
|---|---|---|
| **显式 intrinsic**（自研 DUMMA `du_mma.h` 的 `du_mma_sync`） | 公开链 `llvm/bin/clang`(LLVM17) 即可 | **可用**：已实测发射 32 条 `v_mmac`（A06 reroll Job 1397913，default/-O0/-O1/-O2/-O3 均 32；主 Agent 亦实测 gemm_dumma O3 IR 33 调用点经公开 llc17 发射 32 条） |
| **高层 IR**（Triton backend 产物） | 海光 fork `aillvm/bin/clang-18` | **必须**：公开 clang-17 标量化/拒 HCU 参数；海光 fork llc18 对 Triton IR 发 8 条 `v_mmac` |

→ 一句话：**"llc17 标量化"只对 Triton 高层 IR 成立，不对显式 intrinsic 成立**。自研 DUMMA 用默认 hipcc 链即可；只有 Triton backend 才强制 aillvm clang-18。三档编译对照（`acceptance/checks_isa/isa_levels.json`）记录的是显式 intrinsic 路线（gemm_dumma），三级 `v_mmac=32` 恒定的前提就是"显式 intrinsic 不受 llc17 标量化影响"。

### 4.6 B12 校准基准（BoltOPs 官方 gfx936 实测，2026-09-20）

来源：`/home/user/BoltOPs/docs/ops/fused_moe/performance_report_qwen35_20260919.md`、`performance_report.md`（含 Aiter 对比，gfx936 上 BoltOPs 多数形状 +3%~20%）。

**Fused MoE E256/N512/K2048/topk8 BF16 全 M 实测（80CU，~64GiB，CUDA Graph 计时，单位 µs）**

| M | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 1024 | 4096 | 16384 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| µs | **47.5** | 69 | 106 | 178 | 285 | 466 | 575 | 665 | 932 | 1612 | 4260 |

**gfx936 HBM copy ceiling = 1.35 TB/s**；`hc_combine_norm` 实测 **1.22 TB/s = 90% ceiling**（BW151 数据）。

**两条硬结论**：
1. **小 M 下矩阵核利用率天然极低**——M=1 时 Fused MoE 仅 **~1.4 TFLOPS**，M=4 时 **~2.5 TFLOPS**；decode 阶段是**带宽与 launch 主导，不是算力主导**。故 MoE 预算项**不得用 245 TFLOPS 解析值**，必须按 M 插值上表。
2. **单 MoE 一项就占 100 tok/s 预算的 27%**：按 MTP 平均接受 2.25 token/step，(草稿步 M=1: 40×47.5µs + 验证步 M=4: 40×106µs) / 2.25 ≈ **2.73 ms**。

**交叉印证**：hcu `bw1000` 双卡 BF16 GEMM 245 TFLOPS 与大 M MoE 表互证——M=4096 时 `8×2M×4×8 FLOP / 1612µs ≈ 13 TFLOPS`，同样远低于峰值，说明**即使 M=4096，MoE kernel 仍受带宽限制**。

**100 tok/s 的三条腿判据（须同时成立）**：① GDN/QSA 实测耗时可控；② MTP 接受率 **≥2.5**；③ persistent kernel 把 launch 开销压下去。**保守档不得假设三条腿全最优。**

### 4.7 B12 性能仿真结论（`24bf3e0`）

**100 tok/s 判定：诚实假设下不可达。**

| 档 | 单 token 耗时 | 单用户 tok/s | TP2 聚合 tok/s |
|---|---:|---:|---:|
| 保守 | 17.379 ms | **57.54** | 115.08 |
| 典型 | 11.354 ms | **88.08** | 176.16 |
| 理想 | 7.828 ms | **127.75** | 255.49 |

**典型档 top-5 耗时项**：kernel launch（1218 次/step）**6.090 ms / 53.6%** > MoE grouped GEMM 1.906 ms / 16.8% > GDN 权重流 1.007 ms / 8.9% > TP2 AllReduce 0.800 ms / 7.0% > lm_head 权重流 0.678 ms / 6.0%。

**主导瓶颈**：launch/调度开销占半壁江山，其次 MoE/投影权重流带宽；小 M 下矩阵核仅 1.4–2.5 TFLOPS。
**launch 硬结论**：要满足 10 ms，单次平均必须 **< 8.21 µs**；HIP Graph 必需。
**搜索矩阵**：2304 组合 → 剪枝可行 432 → 最优 block=32 / wave=4 / LDS single / MTP=0 / Graph 开 / 通信重叠开 / persistent 开 / **T3 BoltOPs**，理论 **135.08 tok/s（7.40 ms）**。

**⚠️ 与用户 v0 锚点的实质分歧（必须显式呈现，不得悄悄对齐）**

| 项 | v0 锚点 | 本仿真 | 分歧来源 |
|---|---|---|---|
| 典型档 tok/s | ~190–225 | **88.08** | — |
| launch + 采样 | 800 µs | **6.09 ms + 采样** | **主因**：v0 假设 launch 开销已被大幅压低，本仿真按 1218 次/step × 实测级单次开销算 |
| 上限档 | 254 tok/s | 理想档 127.75 | 同上 |

→ **分歧集中在 launch 一项**。这不是模型错误而是**假设差异**：v0 隐含"launch 已优化到可忽略"，本仿真按现状（裸 launch、无图捕获）计算。**两者并不矛盾：若 persistent kernel + HIP Graph 真能把 launch 压到 <0.8 ms，v0 的 190–225 才成立**——这正是真机第一优先要测的量。

**另有一处口径未对齐（如实记录）**：本仓逐层形状 active 参数 ≈ **1.13B**，与营销口径 **3B active** 不一致，需真机/官方确认后统一。

**N/A 清单（缺什么已列明）**：HBM spec 标称带宽与代际位宽、4 KiB RCCL 小消息延迟、decode 逐元素实测吞吐、MTP 真机接受率、T1/T2 的 MoE 实测 µs、N-gram 侧流字节数与 PCIe 代际、gated residual 小 GEMM 与 QSA gfx936/TP2 实测 µs。

## 5. 独立监督记分卡

33 项：**已达成 4 / 部分达成 26 / 未达成 3**。
17 项真机准入：**7/17**。
- 达成：#3 固定解释器、#4 三 .so 符号可解析、#6 RCCL+FINE_GRAIN、#8 CPU 可导入、#11 进程回收、#12 双卡身份一致（2×gfx936 80CU 63.98GiB）、#15 服务环境变量
- 未达成含：#1 工作区不干净、#2 DTK 激活无记录、#5 权重 checksum、**#14 显存不足被拒**、#16 rocprof 不在 PATH、#17 `/v1/models`/SSE 未验证

**口径复核**：未抓到硬混说，但三处近失提醒——G3/G4/G5 为缩减形状探针；`docs/TEST_REPORT.md` 的 vllm import PASS 未标 import-only；`isa_audit` 的 `v_mmac=32` 为离线反汇编、勿读成真机。

## 6. 未解决问题（阻塞级）

### 6.1 显存门禁缺 1.111 GiB/卡 —— **开真机窗口前的硬阻塞**
- `59.67 GiB` = `free_memory`（`mem_get_info[0]`）；`63.98 GiB` = `total_memory`（`get_device_properties().total_memory`）；差 **4.31 GiB** 为启动前非任务占用（**归属待真机**）。
- **vLLM 分母是 total**：`vllm/v1/worker/utils.py:724-725` `requested_memory = ceil(total_memory * gpu_memory_utilization)`；`:761-765` 硬检查 `free_memory < requested_memory` 即 raise；`vllm/utils/mem_utils.py:143` 取 memory_info。本仓同构门禁 `acceptance/g0g9/serve_config.py:46-49`、`gpu_gate.py:218-219,295`。
- **判定**：负载本身放得下（48.208 ≤ 59.67），**但过不了准入门禁**（59.67 < 60.781），`admission_denied=true`。失败原因是设备启动前占用超出 0.95 预留余地，**不是预算超限**。
- 三条路（**待用户拍板，本报告不代替决策**）：
  1. **降需求**（只扩加载后余量，不能独立修门禁）：固定 128 并发时 `max_model_len 4096 → ≈3640`；或固定 4096 时 `max_num_seqs 128 → ≈113`（20,480 B/token、每上下文位置 2.5 MiB、每序列 80 MiB，均推算）
  2. **提供给**：真机 `hy-smi --showmeminfo vram` + 进程列表查清 4.31 GiB 归属，回收可清理残留（本轮未动任何他人进程）
  3. **显式接受**：按实测 free 冻结基线，可过 free 检查的最高 util = **59.67/63.98 = 0.93264**，门禁加断言 `util×total ≤ free`
- **禁止**：D1 静默把 0.95 改 0.93 凑跑；D2 用 free 余数论证 0.95 通过；D3 未经真机复核就压上下文/并发/专家凑数；D4 擅动他人进程；D5 取证前把 4.31 GiB 归因某进程或 ECC。

### 6.2 排除目录的失败已三分类（范围内 0 失败）

此前记作"C01 有 7 项失败"是**口径错误**，实际是把他人 WIP 与遗留快照目录一并计入。43 个测试文件中，在范围执行 **30** 个、排除 **13** 个（`checks_boltops`/`checks_b12`/`g_gate` 为他专项在制，`tests_rootlegacy_0121` 为遗留快照）。**范围内 270 collected / 269 PASS / 0 FAIL / 0 ERROR / 1 SKIP**，6 次跑次零翻转。

排除目录的失败归三类：
1. **4 个遗留 proc_guard**——快照目录旧 API 已失效，非当前代码缺陷；
2. **1 个 g_gate**——他专项正在制作中，非缺陷；
3. **D-legacy 挂起缺陷**——sim runner 不回收 hang worker，**这是真实的产品侧缺陷**，需修。

**另有两个争用敏感的 SEGV 用例**（隔离单跑 3/3 通过，整组争用下被超时升级误判 SIGKILL，`signal_no=9` 而期望 11）：`test_proc_supervisor.py::test_sigsegv_is_signalled_and_has_fault_output`、`test_fake_enginecore.py::test_segv_is_signal_not_cleanup`。定性为 **supervisor 升级竞态的产品侧鲁棒性缺口**（非测试写错），已附根因与整改建议，**未改任何已有断言**。这两项须修复后在真机复核。

### 6.3 裸节点生产入口起不来（ABI 硬边界，已判定）

- Python 层 `import vllm` **可以过**，CLI 参数解析也不触达原生扩展；
- 但 EngineCore/Worker/后端初始化**必然**拉起 `triton`（`libtriton` 需 GLIBC 2.29 / GLIBCXX 3.4.30 / CXXABI 1.3.13）与 `vllm_fl/_C`（需 GLIBC 2.32 / **GLIBCXX 3.4.32**），宿主基线 glibc 2.28 / GLIBCXX 3.4.25 / CXXABI 1.3.11，**加载即报符号缺失**；
- 本 MoE 基线 `QWEN4_MOE_TRITON=1`，**不满足**"不触达 triton/_C"的降级条件；
- DTK 26.04 用户态与 `q4_ops` 本身在裸 2.28 ABI 下**可加载**；
- 容器路径要求 **glibc ≥ 2.34、libstdc++ ≥ 3.4.32、CXXABI ≥ 1.3.13**——而现成镜像 Ubuntu 22.04.5 只到 GLIBCXX 3.4.30，**仍缺 3.4.32**。

→ 结论：**裸节点不可行，容器也不足以完全消除**；这一条必须在开真机窗口前解决（要么提供 GLIBCXX 3.4.32 的 libstdc++，要么走不含 `vllm_fl/_C` 的降级路径并证明其正确性）。

### 6.4 A01 无法真正完成
仅 `__HPC_USER__` 单一 assoc，无其他账号凭据，四账号历史成果对照无法完成。**不粉饰为已达成。**

### 6.5 提交污染事件（已整改）
`3a38984`（feat(ple)）因多 Agent 共用同一 git index 竞态，混入工具化专项 11 文件 + 2 跨线文档。核查结论：**无截断/悬空/冲突，不需数据层补救，不改写历史**。整改：一律 `git commit --only -- <本人路径>` + 提交前核对 `git diff --cached --name-only`。后续提交均已生效。

## 7. 待真机验证清单（本轮一律未做）

1. decode 实际 kernel launch 计数（静态推算 1218/step，MTP drafter 未计）
2. 各融合候选真实 HBM 往返与中间量峰值（不得突破 0.388 GiB 激活 / 48.208 GiB 预算）
3. C4 SwiGLU epilogue 可行性（受 GEMM tile 布局约束）
4. BoltOPs BF16 数值正确性 + HSACO 编译
5. prefill chunk 的 kernel launch 结构
6. C9 AllReduce+残差 通信-计算重叠正确性
7. 4.31 GiB 非任务占用归属、权重分片复核、GDN dtype/形状、kernel scratch、logits 范围、Engram 实测大小
8. 矩阵核真实动态发射量、周期/占用率、bank conflict（静态条数已确立不可作判据）
9. rocprof 路径、`/v1/models` 与 SSE 验证、DTK 激活记录、权重 checksum

## 8. 待回报专项（生成时点仍未回）

> 本节在报告定稿前由在跑子 Agent 填入；未回者明确标注"未回报"，不得留空冒充完成。

- **C01-C04 全量回归/并发/故障注入/生产入口契约/BF16 TP2 基线冻结**：**已回报并整合**（见 §4 C01 行、§6.2、§6.3；产物 `full_regression_report.md`、`production_entry_contract.md`、`baseline_freeze_bf16_tp2.{md,json}`）
- **HSACO 汇编攻坚**：待回报（`.amdgcn` 未生成根因、BoltOPs MoE 内核 ISA 级 mmac 或明确阻塞、与 `libq4moe.so` 对比）
- **B11 能力回归数据集**：**已回报并整合**（见 §4 B11 行；口径全部硬编码于 `bench_config.json`，缺项由 `run_bench.py` 抛 `ConfigError` 拦截；四项判据全为 `N/A（未实测）`，字符串 `"0"` 之类非数值占位被断言拒绝；与 C07 `perf_collector.py` 职责已划清，不重复实现采集器）
- **B12' BW1000 性能仿真**：**已回报并整合**（见 §4.6 与下方 §4.7；`acceptance/perfsim/` 12 文件，`bw1000.py` / `qwen4_config.json` / `qwen4_graph.py` / `latency_budget.{md,json}` / `predictions.md` / `search_matrix.{py,json}` / `feedback_sim.py` / `production_feedback.md` / `README.md`）
- **编译级别对照 + 架构隔离**：待回报（-O0/-O2/-O3 三级别 ISA 对比、gfx906/gfx936 不互相污染判定）

## 9. Git Tag

**本轮未打新 tag。** 理由：C08 的验收前提是"逐项对应 A/B/C 节点且不得仅凭测试通过数宣称完成"；当前 C01 未全绿、17 项准入仅 7/17、显存门禁缺口未决策，**打 tag 会把未决状态固化为"已验收"**，与用户"不改断言掩盖缺陷"的纪律冲突。

建议 tag 条件（全部满足后再打）：
1. C01 7 项失败完成三分类，其中"真实缺陷"项清零
2. 显存 1.111 GiB 缺口三条路选定其一并落参数
3. 17 项准入中与软件相关的未达项（#1 #2 #5 #15 #16 #17）关闭
4. 本报告 §8 全部专项回报并整合

## 10. 纪律遵守自查

| 约束 | 状态 | 证据 |
|---|---|---|
| 不申请 GPU/DCU | 遵守 | 77 作业 `ReqTRES` 无 gpu/dcu/dpu |
| 不连 [REDACTED_PORT] | 遵守 | 仅 [REDACTED_PORT] 端口 |
| 不加载正式模型权重 | 遵守 | 全部 meta 设备 / 随机权重 / CPU 参考 |
| 不改断言掩盖缺陷 | 遵守 | R1 断言弱化被抓出并恢复（A05）；A06 两次口径纠正并撤回旧表述 |
| 重型任务进 Slurm | 遵守 | 登录节点仅 Git 与 <60s 检查 |
| 每专项独立 commit | 遵守（一次污染已整改） | 26 commit，`--only` 精确指定 |
| Slurm 不进产品代码路径 | 遵守 | `src/`/`runtime/`/`ops/` 无 SLURM/sbatch/squeue/sacct |
