# 证据持久性分级审计（EVIDENCE_BOUNDARY，2026-12-12）

> 诚实工程：区分三类证据——磁盘持久（可复核）/ 会话捕获（本 session
> paramiko 捕获，未落盘）/ 真机必需（CPU 永不可得）。防止把会话捕获
> 当作磁盘证据误用。

## 一、磁盘持久证据（repo 文件，git 可复核）

| 证据 | 文件 | 状态 |
|---|---|---|
| GQ 五层门禁结果 | tools/gq_gate_result.json / gate_result_*.json | ✅ 落盘 |
| 聚合器结果 | tools/gq_aggregated_result.json | ✅ 落盘 |
| 30 层门禁矩阵 | docs/GQ_FULL_COVERAGE_MATRIX.md | ✅ 落盘 |
| 执行链 20 环节 | docs/GQ_EXECUTION_CHAIN.md + stage*.json | ✅ 落盘 |
| 高险链 8 条 | docs/HIGH_RISK_CHAINS.md | ✅ 落盘 |
| ModelRunner 链接线矩阵 | docs/MODELRUNNER_CHAIN_MATRIX.md | ✅ 落盘 |
| 回退原子性 | acceptance/math/fallback_atomicity_check.json | ✅ 落盘 |
| 双后端连通 | acceptance/math/callchain_connectivity.json | ✅ 落盘 |
| 完整词表 E2E | acceptance/math/fullvocab_e2e.json | ✅ 落盘 |
| Mini 数值 E2E | acceptance/math/mini_e2e_numerical.json + trace | ✅ 落盘 |
| SSE 协议 | acceptance/math/sse_protocol_check.json | ✅ 落盘 |
| 证据终审 | acceptance/math/evidence_consistency_audit.json | ✅ 落盘 |
| patch 工具自测 | docs/PATCH_TOOL_SELFTEST.md | ✅ 落盘 |
| 真机失败日志 | docs/REAL_MACHINE_FAILURE_LOG.md | ✅ 落盘（真机观察的记录） |

## 二、会话捕获证据（本 session paramiko 捕获真机输出，未落盘）

| 证据 | 捕获方式 | 可复核性 |
|---|---|---|
| KV patch 已应用（Q4-HYGON-FALLBACK=1） | 真机 grep（06:32） | ⚠️ 会话捕获（真机文件已改，可重启复核） |
| MoE dispatch（TritonExpertsFL backend） | 真机 serve 日志 | ⚠️ 会话捕获（日志文件在真机磁盘） |
| Q4_MOE_FUSED_DISPATCH=2 / Q4_GDN=1 | 真机 venv grep | ⚠️ 会话捕获（venv 文件在真机磁盘） |
| hc_decode_fused 存在 | 真机 venv grep | ⚠️ 会话捕获 |
| CUTLASS 崩溃 traceback | 真机 serve_real.log | ⚠️ 会话捕获（日志在真机磁盘） |
| 2×HCU / world_size=2 | hy-smi + serve 日志 | ⚠️ 会话捕获 |

**说明**：会话捕获的证据对应真机磁盘文件（venv patch/日志），
真机重启后可复跑 grep 复核——非"口头证据"，但需真机在线。

## 三、真机必需证据（CPU 永不可得，BLOCKED-HW）

| 证据 | 为何 CPU 不可得 |
|---|---|
| gfx936 ISA 执行（q4 内核 HSACO 实际运行） | 需 gfx936 硬件 |
| triton KV writer JIT 编译+执行 | 需 gfx936 Triton JIT |
| RCCL 双卡真实通信 | 需双 HCU |
| Graph capture 实测 | 需 gfx936 + GLIBCXX 解决 |
| 真实显存峰值 / 带宽 / 吞吐 | 需硬件实测 |
| S1-S5 性能（≥100 tok/s） | 需硬件 benchmark |
| **serve 一次启动成功** | **需真机连续验证** |

## 四、结论（诚实边界）

- **磁盘持久**：14 项 CPU/仿真证据全部落盘可复核 ✅
- **会话捕获**：真机 patch/dispatch 观察（真机重启可复核）⚠️
- **真机必需**：硬件执行+性能+serve 成功——**唯一未完成硬验收**

**serve 一次启动成功 = 真机连续证据（会话捕获+持续），
无法由磁盘/CPU 证据替代——这是目标的最终硬验收。**
