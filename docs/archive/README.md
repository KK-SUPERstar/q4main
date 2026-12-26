# 专题记录与历史研发资料 — 分类索引

本目录是 [统一文档导航](../README.md) 下 **专题记录与历史研发资料** 分类的入口页（为保持既有相对链接不搬动原文件，索引指向 `docs/` 下真实文件）。

**核心文档**：[docs/KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md)

> 本页是**历史/归档资料索引**。列入本组或标注了旧日期的文档反映当时测试环境与时点性能（如 111.472 TPS、20.5 TPS 或早期纯 CPU bring-up 记录），**不能直接当作当前生产指标引用**。当前口径一律以 [BENCHMARK.md](../BENCHMARK.md) 与 [README.md](../../README.md) 为准。

- 2026-12-25 分支审计快照：[BRANCH_INDEX.md](../BRANCH_INDEX.md)、[根 BRANCH_README](../../BRANCH_README.md)。
- 早期纯 CPU bring-up 记录（已加当前说明与历史附录分隔）：[DEVELOPMENT_STATUS.md](../DEVELOPMENT_STATUS.md)、[HARDWARE_MATRIX.md](../HARDWARE_MATRIX.md)。
- 历史版本冻结通过 Git tag / 分支归档完成（如 `archive/20261225-full-production-snapshot`），不删除原始研发记录。

## 本分类收录的现有文档

- [`ADMISSION_17.md`](../ADMISSION_17.md) — 17 项真机准入：CPU / 真机分类（2026-12-11，整改第 9 条配套）
- [`agents_append.md`](../agents_append.md) — 8. 超算集群使用及并行研发规范（2026-12-11 用户补充，强制）
- [`CHAIN18_SPLIT.md`](../CHAIN18_SPLIT.md) — 执行链环节18修正（用户指示拆分）
- [`CHAIN_COVERAGE_MATRIX.md`](../CHAIN_COVERAGE_MATRIX.md) — 生产调用链覆盖矩阵（六级证据）
- [`CUTLASS_FAULT_ANALYSIS.md`](../CUTLASS_FAULT_ANALYSIS.md) — CUTLASS Warmup 启动故障：只读取证与修复方案设计（2026-12-12）
- [`CUTLASS_FINAL_REPORT.md`](../CUTLASS_FINAL_REPORT.md) — CUTLASS Warmup 故障：完整六项核查报告（2026-12-12，真机关闭后）
- [`CUTLASS_FIX_DESIGN.md`](../CUTLASS_FIX_DESIGN.md) — 六、方案 A 数学等价性验证（补充证据）
- [`DYNAMIC_LIB_DEPENDENCY_REPORT.md`](../DYNAMIC_LIB_DEPENDENCY_REPORT.md) — 动态库依赖报告（2026-12-12，CPU 侧实测）
- [`E11_MATH_TO_PROD_MATRIX.md`](../E11_MATH_TO_PROD_MATRIX.md) — E11 数学成果生产转化矩阵（R01–R11）
- [`EXECUTION_PATH_PROOF.md`](../EXECUTION_PATH_PROOF.md) — 整条软件栈完整执行路径证明（EXECUTION_PATH_PROOF）
- [`FINAL_REPORT_NIGHT.md`](../FINAL_REPORT_NIGHT.md) — 今夜工作最终报告（2026-12-13，Graph 模式突破与 FULL graph 边界）
- [`FLAGGEMS_ACTIVATION_RESULT.md`](../FLAGGEMS_ACTIVATION_RESULT.md) — FlagGems 激活决定性实验：ops已dispatch高性能路径但性能不变（2026-12-13）
- [`FULL_GRAPH_AOT_CHAIN.md`](../FULL_GRAPH_AOT_CHAIN.md) — FULL Graph AOT 安全化修复链（2026-12-13，迭代发现）
- [`FULL_GRAPH_AOT_LIMIT.md`](../FULL_GRAPH_AOT_LIMIT.md) — FULL Graph 最终根因：torch.compile AOT 追踪限制（2026-12-13）
- [`FULL_GRAPH_EXHAUSTIVE.md`](../FULL_GRAPH_EXHAUSTIVE.md) — FULL Graph 穷尽性验证最终记录（2026-12-13）
- [`G0_BASELINE_REPORT.md`](../G0_BASELINE_REPORT.md) — G0 真机基线报告（2026-12-13，首个可信真机性能数据）
- [`G1_BOTTLENECK_ANALYSIS.md`](../G1_BOTTLENECK_ANALYSIS.md) — G1 性能攻坚：瓶颈量化与优化路径（2026-12-13 真机实测）
- [`G1_GRAPH_ROOTCAUSE.md`](../G1_GRAPH_ROOTCAUSE.md) — G1 Graph 模式根因定位（2026-12-13，第三个真机断点）
- [`G1_PROGRESS.md`](../G1_PROGRESS.md) — G1 攻坚进展（2026-12-13）：Graph 模式内存冲突 + Dispatch 发现
- [`GOAL_EVIDENCE_SNAPSHOT.md`](../GOAL_EVIDENCE_SNAPSHOT.md) — 目标证据快照（GOAL_EVIDENCE_SNAPSHOT，2026-12-12）
- [`GOAL_EVIDENCE_SNAPSHOT_FINAL.md`](../GOAL_EVIDENCE_SNAPSHOT_FINAL.md) — 目标证据快照 FINAL（GOAL_EVIDENCE_SNAPSHOT_FINAL，2026-12-12）
- [`GPU_SIMULATOR_COMPATIBILITY_MATRIX.md`](../GPU_SIMULATOR_COMPATIBILITY_MATRIX.md) — GPU 仿真器兼容性矩阵（GPU_SIMULATOR_COMPATIBILITY_MATRIX）
- [`GPU_SIMULATOR_SURVEY.md`](../GPU_SIMULATOR_SURVEY.md) — GPU 仿真器调研报告（GPU_SIMULATOR_SURVEY，2026-12-12 修订版）
- [`GPUWORKS_GAP_FINAL.md`](../GPUWORKS_GAP_FINAL.md) — GPUWorks 60.6 tok/s 差距：本地穷尽验证最终报告（2026-12-13）
- [`GPUWORKS_PORT_RESULT.md`](../GPUWORKS_PORT_RESULT.md) — GPUWorks 配方移植尝试结果（2026-12-13 真机实证）
- [`GQ_EXECUTION_CHAIN.md`](../GQ_EXECUTION_CHAIN.md) — GQ 完整系统执行链（GQ_EXECUTION_CHAIN，20环节）
- [`GQ_FULL_COVERAGE_MATRIX.md`](../GQ_FULL_COVERAGE_MATRIX.md) — GQ 全量覆盖矩阵（GQ_FULL_COVERAGE_MATRIX，2026-12-12）
- [`GQ_GAP_ANALYSIS.md`](../GQ_GAP_ANALYSIS.md) — GQ 差距分析（GQ_GAP_ANALYSIS）
- [`GQ_RELEASE_CRITERIA.md`](../GQ_RELEASE_CRITERIA.md) — GQ 发布标准（GQ_RELEASE_CRITERIA，最终放行标准核对）
- [`GRAPH_HCU_ANALYSIS.md`](../GRAPH_HCU_ANALYSIS.md) — Graph 模式瓶颈分析：HCU bursty 证据（2026-12-13）
- [`GRAPH_HIP_COMPAT.md`](../GRAPH_HIP_COMPAT.md) — Graph HIP 兼容缺口解决记录（2026-12-13 真机实证）
- [`GRAPH_MODE_5TOK.md`](../GRAPH_MODE_5TOK.md) — Graph 模式突破：5.23 tok/s 真机验收（2026-12-13）
- [`HANDOVER_CHECKLIST_20261211.md`](../HANDOVER_CHECKLIST_20261211.md) — HANDOVER_CHECKLIST_20261211.md — 交接验收八项实测记录
- [`HANDOVER_INSTRUCTION_20261211.md`](../HANDOVER_INSTRUCTION_20261211.md) — HANDOVER_INSTRUCTION_20261211
- [`HIGH_RISK_CHAINS.md`](../HIGH_RISK_CHAINS.md) — 八条高风险执行链验证状态（HIGH_RISK_CHAINS，2026-12-12）
- [`INTEGRATION_RECTIFICATION_REPORT.md`](../INTEGRATION_RECTIFICATION_REPORT.md) — Qwen4 gfx936 生产软件栈集成整改报告（CPU 阶段）
- [`MODELRUNNER_CHAIN_MATRIX.md`](../MODELRUNNER_CHAIN_MATRIX.md) — ModelRunner 生产执行链接线矩阵（2026-12-12）
- [`REAL_MACHINE_APPLICATION.md`](../REAL_MACHINE_APPLICATION.md) — 真机验收申请（REAL_MACHINE_APPLICATION，2026-12-12）
- [`REAL_MACHINE_FAILURE_LOG.md`](../REAL_MACHINE_FAILURE_LOG.md) — 真机 Serve 失败与修复证据日志（2026-12-12，诚实归档）
- [`REMOTE_SYNC_20261225.md`](../REMOTE_SYNC_20261225.md) — 2026-12-25 全量产物同步记录
- [`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) — 可复现性手册（REPRODUCIBILITY）—— 全部 CPU 验证复现命令
- [`RESIDUAL_RISK.md`](../RESIDUAL_RISK.md) — 残余风险分析（CUTLASS 修复后，2026-12-12）
- [`SOURCE_OPT_REPORT.md`](../SOURCE_OPT_REPORT.md) — 源码级执行链优化报告（2026-12-13）
- [`TAKEOVER_REPORT.md`](../TAKEOVER_REPORT.md) — 接管研发总结报告（2026-12-11，主 Agent）
