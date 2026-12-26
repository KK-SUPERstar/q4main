# 统一文档导航（Documentation Index）

> 更新时间：2026-12-26。本页是 `docs/` 的唯一统一入口。项目文档数量较多（顶层 `docs/*.md` 超过百份），为避免继续堆叠状态文档导致口径漂移，请按下方治理规则查找和更新文档。

## 1. 六份核心文档（先读这里）

| 核心文档 | 定位 | 什么时候更新它 |
| --- | --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 模型、vLLM/FlagOS、Mono Runtime、算子与 TP2 通信架构 | 架构分层、生产默认链路或模块边界发生实质变化时 |
| [BENCHMARK.md](BENCHMARK.md) | **统一性能基线与统计协议唯一权威入口** | 正式基线晋级、统计协议或测量环境变化时（同步证据 JSON） |
| [QUICKSTART.md](QUICKSTART.md) | 外部环境/权重准备到 OpenAI API 启动与验证 | 启动脚本、路径、依赖版本或部署方式变化时 |
| [FEATURE_MATRIX.md](FEATURE_MATRIX.md) | 生产默认 / 已验证候选 / 默认关闭 / 已证伪 / 未完成矩阵 | 任何开关默认值或验证状态变化时 |
| [ROADMAP.md](ROADMAP.md) | 127.683 → 150 → 200 TPS 路线图与阶段门禁 | 阶段目标或优先级调整时 |
| [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) | 不支持场景、并发/长上下文边界、失败实验与风险 | 发现新限制或关闭旧限制时 |

其他根级入口：[中文首页](../README.md) · [English README](../README.en.md) · [CHANGELOG](../CHANGELOG.md) · [发布说明](../packaging/RELEASE_NOTES.md) · [AGENTS](../AGENTS.md) · [LICENSE](../LICENSE) · [NOTICE](../NOTICE) · [UPSTREAM_PROVENANCE](UPSTREAM_PROVENANCE.md)。

## 2. 分类目录入口与现有文档索引

为**不破坏现有 115+ 份文档之间相互引用的相对链接**，本次收敛**不搬动、不改名、不删除已有文件**；而是通过以下六个主题索引目录汇总入口，并把旧报告统一纳入历史快照管理：

- **[模型与 Runtime 架构](architecture/README.md)**（本组现有 `docs/*.md` 11 份；另配核心文档 `ARCHITECTURE.md`）
- **[性能基线与算子账本](performance/README.md)**（本组现有 `docs/*.md` 2 份；另配核心文档 `BENCHMARK.md`）
- **[部署、环境、许可与回滚](deployment/README.md)**（本组现有 `docs/*.md` 6 份；另配核心文档 `QUICKSTART.md`）
- **[正确性、一致性与验收门禁](validation/README.md)**（本组现有 `docs/*.md` 13 份；另配核心文档 `FEATURE_MATRIX.md`）
- **[研发计划、路线图与状态台账](roadmap/README.md)**（本组现有 `docs/*.md` 13 份；另配核心文档 `ROADMAP.md`）
- **[专题记录与历史研发资料](archive/README.md)**（本组现有 `docs/*.md` 44 份；另配核心文档 `KNOWN_LIMITATIONS.md`）

### 分类明细（点击文件名查看原文；含日期的报告均为对应日期的历史快照）

#### 模型与 Runtime 架构

- [`docs/DISPATCH_ARCH_RESEARCH.md`](DISPATCH_ARCH_RESEARCH.md) — 原创研究：Dispatch 架构与 FULL Graph 的根本冲突（2026-12-13）
- [`docs/FULL_GRAPH_GDN_LIMIT.md`](FULL_GRAPH_GDN_LIMIT.md) — FULL Graph 最终根因：vLLM GDN 后端限制（2026-12-13 决定性证据）
- [`docs/G1_MOE_HIT_VERIFIED.md`](G1_MOE_HIT_VERIFIED.md) — G1 MoE 内核命中验证（2026-12-13，真机）
- [`docs/GDN_CAPTURE_CORRECTNESS.md`](GDN_CAPTURE_CORRECTNESS.md) — GDN Capture 数值正确性 Bug 修复与验证（2026-12-13）
- [`docs/GPU_SIMULATION_ARCHITECTURE.md`](GPU_SIMULATION_ARCHITECTURE.md) — GPU 仿真架构（GPU_SIMULATION_ARCHITECTURE，组合式三层）
- [`docs/GPUWORKS_RESEARCH.md`](GPUWORKS_RESEARCH.md) — GPUWorks/FlagOS 深度技术研究报告（2026-12-13）
- [`docs/GRAPH_GDN_CAPTURE_BLOCKER.md`](GRAPH_GDN_CAPTURE_BLOCKER.md) — Graph 模式最终根因：GDN HIP Stream Capture 不兼容（2026-12-13）
- [`docs/KERNEL_MAPPING.md`](KERNEL_MAPPING.md) — Kernel 三个口径的映射（源码 / 导出符号 / HSACO 产物）
- [`docs/RESEARCH_FINAL_CONCLUSION.md`](RESEARCH_FINAL_CONCLUSION.md) — GPUWorks/FlagOS 研究最终结论：镜像级依赖不可获取（2026-12-13）
- [`docs/RUNTIME_CONTROLLER.md`](RUNTIME_CONTROLLER.md) — RUNTIME_CONTROLLER
- [`docs/UVA_DEEP_RESEARCH.md`](UVA_DEEP_RESEARCH.md) — UVA/cpu_offload 深度研究最终报告（2026-12-13）

#### 性能基线与算子账本

- [`docs/PERF_FINAL_BOUNDARY.md`](PERF_FINAL_BOUNDARY.md) — gfx936 性能优化最终边界报告（2026-12-13 深夜）
- [`docs/TP2_DECODE_20261213.md`](TP2_DECODE_20261213.md) — Qwen4 TP2 分阶段优化记录 · 2026-12-13

#### 部署、环境、许可与回滚

- [`docs/ABI_FREEZE.md`](ABI_FREEZE.md) — ABI 冻结（2026-12-11）
- [`docs/FREEZE_MANIFEST.md`](FREEZE_MANIFEST.md) — 冻结候选清单（FREEZE_MANIFEST）—— CPU 侧验收准备
- [`docs/HARDWARE_ADMISSION.md`](HARDWARE_ADMISSION.md) — 硬件准入报告（HARDWARE_ADMISSION，2026-12-12）—— 四态分类
- [`docs/HARDWARE_MATRIX.md`](HARDWARE_MATRIX.md) — HARDWARE_MATRIX
- [`docs/REAL_MACHINE_RUNBOOK.md`](REAL_MACHINE_RUNBOOK.md) — 真机验收 Runbook（G0-G9，授权后执行）
- [`docs/UPSTREAM_PROVENANCE.md`](UPSTREAM_PROVENANCE.md) — q4main 上游来源与参考实现审计（UPSTREAM PROVENANCE）

#### 正确性、一致性与验收门禁

- [`docs/ACCEPTANCE.md`](ACCEPTANCE.md) — gfx936 双卡验收系统
- [`docs/agents_gate.md`](agents_gate.md) — 9. 代码质量门禁（2026-12-11 用户补充，强制自动化）
- [`docs/AUDIT_COMPLETE.md`](AUDIT_COMPLETE.md) — FlagOS 架构差异审计最终报告（完整版，2026-12-13）
- [`docs/AUDIT_FINAL_VERDICT.md`](AUDIT_FINAL_VERDICT.md) — FlagOS 差异审计最终结论：原版栈同样慢（2026-12-13 真机对照实验）
- [`docs/BF16_ACCEPTANCE.md`](BF16_ACCEPTANCE.md) — BF16 数值验收统一判据（BF16_ACCEPTANCE，2026-12-11 整改第 13 条定稿）
- [`docs/EVIDENCE_BOUNDARY.md`](EVIDENCE_BOUNDARY.md) — 证据持久性分级审计（EVIDENCE_BOUNDARY，2026-12-12）
- [`docs/FLAGOS_DIFF_AUDIT.md`](FLAGOS_DIFF_AUDIT.md) — FlagOS 原版 vs 当前修改版：架构差异审计报告（2026-12-13）
- [`docs/GATE_RETRO_30.md`](GATE_RETRO_30.md) — 30 层质量门禁复盘：本轮真机缺陷逐项归因（2026-12-12）
- [`docs/GPU_SIMULATION_TEST_PLAN.md`](GPU_SIMULATION_TEST_PLAN.md) — GPU 仿真测试计划（GPU_SIMULATION_TEST_PLAN）+ L1-L3 自动化入口
- [`docs/GQ_HARDWARE_VALIDATION.md`](GQ_HARDWARE_VALIDATION.md) — GQ 硬件验证（GQ_HARDWARE_VALIDATION，四级独立）
- [`docs/PATCH_TOOL_SELFTEST.md`](PATCH_TOOL_SELFTEST.md) — CUTLASS Fix Patch Tool 自测证据（2026-12-12，诚实记录）
- [`docs/R10_HC_GEMV_FAULT_AUDIT.md`](R10_HC_GEMV_FAULT_AUDIT.md) — R10 HC GEMV 故障根因审计（CPU-only，2026-12-13）
- [`docs/TEST_REPORT.md`](TEST_REPORT.md) — TEST_REPORT

#### 研发计划、路线图与状态台账

- [`docs/ARCH_OPT_PLAN.md`](ARCH_OPT_PLAN.md) — Qwen4-35B-A3B / gfx936 BW TP2 架构优化方案（v1，CPU 阶段）
- [`docs/ARCH_OPT_PLAN_v2.md`](ARCH_OPT_PLAN_v2.md) — ARCH_OPT_PLAN v2 —— 架构优化实施方案（2026-12-11 差异整改后）
- [`docs/BRANCH_INDEX.md`](BRANCH_INDEX.md) — Q4main 分支与版本索引（文档审计）
- [`docs/DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) — DEVELOPMENT_STATUS
- [`docs/G0_PLAN_UPDATE.md`](G0_PLAN_UPDATE.md) — G0 结果回填规划状态（2026-12-13，规划 §五阶段更新）
- [`docs/G1_FINAL_STATUS.md`](G1_FINAL_STATUS.md) — G1 阶段最终状态：Graph 模式 5.18 tok/s（2026-12-13 真机验收）
- [`docs/HANDOVER_MASTER.md`](HANDOVER_MASTER.md) — HANDOVER_MASTER.md — Qwen4-35B-A3B gfx936 研发唯一交接入口
- [`docs/LEDGER.md`](LEDGER.md) — 任务台账已迁移
- [`docs/ledger_update.md`](ledger_update.md) — V. 2026-12-11 接管轮（主 Agent 接管，HEAD ed95fd6 → 5bd0811）
- [`docs/MASTER_TASK_LEDGER.md`](MASTER_TASK_LEDGER.md) — 全局研发任务台账（唯一来源）
- [`docs/QWEN4_BW_ENGINE_PLAN.md`](QWEN4_BW_ENGINE_PLAN.md) — Qwen4-BW 高性能推理执行引擎——完整技术规划（2026-12-13）
- [`docs/RECTIFICATION_LEDGER.md`](RECTIFICATION_LEDGER.md) — 30 项差异整改台账（RECTIFICATION_LEDGER，2026-12-11 启用）
- [`docs/REQ_TRACE_MATRIX.md`](REQ_TRACE_MATRIX.md) — 需求追踪矩阵（REQ_TRACE_MATRIX，整改第 26 条，2026-12-11）

#### 专题记录与历史研发资料

- [`docs/ADMISSION_17.md`](ADMISSION_17.md) — 17 项真机准入：CPU / 真机分类（2026-12-11，整改第 9 条配套）
- [`docs/agents_append.md`](agents_append.md) — 8. 超算集群使用及并行研发规范（2026-12-11 用户补充，强制）
- [`docs/CHAIN18_SPLIT.md`](CHAIN18_SPLIT.md) — 执行链环节18修正（用户指示拆分）
- [`docs/CHAIN_COVERAGE_MATRIX.md`](CHAIN_COVERAGE_MATRIX.md) — 生产调用链覆盖矩阵（六级证据）
- [`docs/CUTLASS_FAULT_ANALYSIS.md`](CUTLASS_FAULT_ANALYSIS.md) — CUTLASS Warmup 启动故障：只读取证与修复方案设计（2026-12-12）
- [`docs/CUTLASS_FINAL_REPORT.md`](CUTLASS_FINAL_REPORT.md) — CUTLASS Warmup 故障：完整六项核查报告（2026-12-12，真机关闭后）
- [`docs/CUTLASS_FIX_DESIGN.md`](CUTLASS_FIX_DESIGN.md) — 六、方案 A 数学等价性验证（补充证据）
- [`docs/DYNAMIC_LIB_DEPENDENCY_REPORT.md`](DYNAMIC_LIB_DEPENDENCY_REPORT.md) — 动态库依赖报告（2026-12-12，CPU 侧实测）
- [`docs/E11_MATH_TO_PROD_MATRIX.md`](E11_MATH_TO_PROD_MATRIX.md) — E11 数学成果生产转化矩阵（R01–R11）
- [`docs/EXECUTION_PATH_PROOF.md`](EXECUTION_PATH_PROOF.md) — 整条软件栈完整执行路径证明（EXECUTION_PATH_PROOF）
- [`docs/FINAL_REPORT_NIGHT.md`](FINAL_REPORT_NIGHT.md) — 今夜工作最终报告（2026-12-13，Graph 模式突破与 FULL graph 边界）
- [`docs/FLAGGEMS_ACTIVATION_RESULT.md`](FLAGGEMS_ACTIVATION_RESULT.md) — FlagGems 激活决定性实验：ops已dispatch高性能路径但性能不变（2026-12-13）
- [`docs/FULL_GRAPH_AOT_CHAIN.md`](FULL_GRAPH_AOT_CHAIN.md) — FULL Graph AOT 安全化修复链（2026-12-13，迭代发现）
- [`docs/FULL_GRAPH_AOT_LIMIT.md`](FULL_GRAPH_AOT_LIMIT.md) — FULL Graph 最终根因：torch.compile AOT 追踪限制（2026-12-13）
- [`docs/FULL_GRAPH_EXHAUSTIVE.md`](FULL_GRAPH_EXHAUSTIVE.md) — FULL Graph 穷尽性验证最终记录（2026-12-13）
- [`docs/G0_BASELINE_REPORT.md`](G0_BASELINE_REPORT.md) — G0 真机基线报告（2026-12-13，首个可信真机性能数据）
- [`docs/G1_BOTTLENECK_ANALYSIS.md`](G1_BOTTLENECK_ANALYSIS.md) — G1 性能攻坚：瓶颈量化与优化路径（2026-12-13 真机实测）
- [`docs/G1_GRAPH_ROOTCAUSE.md`](G1_GRAPH_ROOTCAUSE.md) — G1 Graph 模式根因定位（2026-12-13，第三个真机断点）
- [`docs/G1_PROGRESS.md`](G1_PROGRESS.md) — G1 攻坚进展（2026-12-13）：Graph 模式内存冲突 + Dispatch 发现
- [`docs/GOAL_EVIDENCE_SNAPSHOT.md`](GOAL_EVIDENCE_SNAPSHOT.md) — 目标证据快照（GOAL_EVIDENCE_SNAPSHOT，2026-12-12）
- [`docs/GOAL_EVIDENCE_SNAPSHOT_FINAL.md`](GOAL_EVIDENCE_SNAPSHOT_FINAL.md) — 目标证据快照 FINAL（GOAL_EVIDENCE_SNAPSHOT_FINAL，2026-12-12）
- [`docs/GPU_SIMULATOR_COMPATIBILITY_MATRIX.md`](GPU_SIMULATOR_COMPATIBILITY_MATRIX.md) — GPU 仿真器兼容性矩阵（GPU_SIMULATOR_COMPATIBILITY_MATRIX）
- [`docs/GPU_SIMULATOR_SURVEY.md`](GPU_SIMULATOR_SURVEY.md) — GPU 仿真器调研报告（GPU_SIMULATOR_SURVEY，2026-12-12 修订版）
- [`docs/GPUWORKS_GAP_FINAL.md`](GPUWORKS_GAP_FINAL.md) — GPUWorks 60.6 tok/s 差距：本地穷尽验证最终报告（2026-12-13）
- [`docs/GPUWORKS_PORT_RESULT.md`](GPUWORKS_PORT_RESULT.md) — GPUWorks 配方移植尝试结果（2026-12-13 真机实证）
- [`docs/GQ_EXECUTION_CHAIN.md`](GQ_EXECUTION_CHAIN.md) — GQ 完整系统执行链（GQ_EXECUTION_CHAIN，20环节）
- [`docs/GQ_FULL_COVERAGE_MATRIX.md`](GQ_FULL_COVERAGE_MATRIX.md) — GQ 全量覆盖矩阵（GQ_FULL_COVERAGE_MATRIX，2026-12-12）
- [`docs/GQ_GAP_ANALYSIS.md`](GQ_GAP_ANALYSIS.md) — GQ 差距分析（GQ_GAP_ANALYSIS）
- [`docs/GQ_RELEASE_CRITERIA.md`](GQ_RELEASE_CRITERIA.md) — GQ 发布标准（GQ_RELEASE_CRITERIA，最终放行标准核对）
- [`docs/GRAPH_HCU_ANALYSIS.md`](GRAPH_HCU_ANALYSIS.md) — Graph 模式瓶颈分析：HCU bursty 证据（2026-12-13）
- [`docs/GRAPH_HIP_COMPAT.md`](GRAPH_HIP_COMPAT.md) — Graph HIP 兼容缺口解决记录（2026-12-13 真机实证）
- [`docs/GRAPH_MODE_5TOK.md`](GRAPH_MODE_5TOK.md) — Graph 模式突破：5.23 tok/s 真机验收（2026-12-13）
- [`docs/HANDOVER_CHECKLIST_20261211.md`](HANDOVER_CHECKLIST_20261211.md) — HANDOVER_CHECKLIST_20261211.md — 交接验收八项实测记录
- [`docs/HANDOVER_INSTRUCTION_20261211.md`](HANDOVER_INSTRUCTION_20261211.md) — HANDOVER_INSTRUCTION_20261211
- [`docs/HIGH_RISK_CHAINS.md`](HIGH_RISK_CHAINS.md) — 八条高风险执行链验证状态（HIGH_RISK_CHAINS，2026-12-12）
- [`docs/INTEGRATION_RECTIFICATION_REPORT.md`](INTEGRATION_RECTIFICATION_REPORT.md) — Qwen4 gfx936 生产软件栈集成整改报告（CPU 阶段）
- [`docs/MODELRUNNER_CHAIN_MATRIX.md`](MODELRUNNER_CHAIN_MATRIX.md) — ModelRunner 生产执行链接线矩阵（2026-12-12）
- [`docs/REAL_MACHINE_APPLICATION.md`](REAL_MACHINE_APPLICATION.md) — 真机验收申请（REAL_MACHINE_APPLICATION，2026-12-12）
- [`docs/REAL_MACHINE_FAILURE_LOG.md`](REAL_MACHINE_FAILURE_LOG.md) — 真机 Serve 失败与修复证据日志（2026-12-12，诚实归档）
- [`docs/REMOTE_SYNC_20261225.md`](REMOTE_SYNC_20261225.md) — 2026-12-25 全量产物同步记录
- [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — 可复现性手册（REPRODUCIBILITY）—— 全部 CPU 验证复现命令
- [`docs/RESIDUAL_RISK.md`](RESIDUAL_RISK.md) — 残余风险分析（CUTLASS 修复后，2026-12-12）
- [`docs/SOURCE_OPT_REPORT.md`](SOURCE_OPT_REPORT.md) — 源码级执行链优化报告（2026-12-13）
- [`docs/TAKEOVER_REPORT.md`](TAKEOVER_REPORT.md) — 接管研发总结报告（2026-12-11，主 Agent）

## 3. 文档治理与历史归档规则（自 2026-12-26 起生效）

1. **单一事实源（SSOT）**：当前正式性能只写进 `BENCHMARK.md` 并在根 `README.md` 摘要展示；当前开关状态只写进 `FEATURE_MATRIX.md`。其他报告如引用性能，必须注明测试日期与快照性质，不得把旧基线称为“当前生产基线”。
2. **三态标签强制区分**：所有性能数字须归属于 **正式生产基线 / 已验证候选 / 历史快照** 三者之一，不得并列混用。目标数字（如 200 TPS）必须标“未达成”。
3. **历史快照标识**：历史报告（例如 `BRANCH_README.md`、`docs/BRANCH_INDEX.md`、带旧日期的阶段报告）保留原文数据，在文件顶部通过横幅或 README 声明标明其审计/测试时点，不篡改历史数值。
4. **归档机制**：`archive` 分类索引页（`docs/archive/README.md`）集中收录早期状态与专题笔记；正式发布冻结通过 **annotated Git tag + GitHub Pre-release/Release** 完成，不靠复制 `xxx_final_v2.md` 归档。
5. **新增文档准入**：优先更新上述六份核心文档，不再为单次小实验新建顶层“状态 README”。确需新增长期专题文档时，放入对应主题并通过本页 `docs/README.md` 登记索引。
6. **证据与源码分离**：原始证据放入 `evidence/<date>_<topic>/` 并附 `SHA256SUMS`（`.gitignore` 默认忽略 `evidence/`，用原生 git 入库时需显式 `git add -f` 指定证据文件）；二进制 `.so` 与模型权重不入 git，以清单记录哈希。

## 4. 关键证据与发布目录（跨分支路径说明）

- 当前主线文档与基线代码：`main` 分支。
- GEMV `mode=4` 完整证据与复现脚本目录：[`evidence/20261226_gemv_moe_p0/`](https://github.com/KK-SUPERstar/q4main/tree/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0)（位于集成分支 `q4/mono-runtime-v1-production-integration-20261226`；其报告见 https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0/REPORT.md）。
- Mono Runtime v1 完整运行时源码包：位于 tag `v0.1.0-rc.1`（提交 `99dd54bc`）的 `runtime/mono_runtime/` 目录与 [Pre-release 附件](https://github.com/KK-SUPERstar/q4main/releases/tag/v0.1.0-rc.1)。
- 开源边界与发布治理：[OPEN_CORE_POLICY.md](OPEN_CORE_POLICY.md)
