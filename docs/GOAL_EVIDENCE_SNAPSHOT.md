# 目标证据快照（GOAL_EVIDENCE_SNAPSHOT，2026-12-12）

> 目标："先证明整条软件栈具备完整执行路径，再申请真机"
> 本快照：自动化验证体系客观证据汇总（每项绑定 git_sha + SHA256）。

## 一、执行路径证明（自动化体系输出）

| # | 证明项 | 证据 | 绑定 |
|---|---|---|---|
| 1 | GQ 五层门禁 | AGGREGATED: PASS（math/interface/state/fault/e2e rc=0） | git_sha d7f2019 |
| 2 | 30 层门禁 | A8+B8+C8+D6 全闭环（GQ_FULL_COVERAGE_MATRIX） | 同上 |
| 3 | 18 模型组件 | Embedding/PLE/HC/GDN/QSA/MoE/KV/MTP/LM Head/Sampler 全验证 | 同上 |
| 4 | 20 环节执行链 | 20/20 CPU 可闭合全 PASS（含 SSE 协议层） | CHAIN18_SPLIT |
| 5 | 八条高风险链 | CPU 全闭环（链 7 产物绑定） | HIGH_RISK_CHAINS |
| 6 | 生产 patch 适用性 | flash_attn.py 已应用+语法+triton 导入链 | prod_patch_applicability |
| 7 | 环节 06/11/13 | Registry/预热 Graph/Tokenizer-Scheduler | stage06/11/13 |
| 8 | 11 证据终审 | 11/11 完整可解析 | evidence_consistency_audit |
| 9 | 双后端 | CPUReference=SimulatedGPU 指纹一致 | callchain_connectivity |
| 10 | 完整词表 E2E | 248320 分块=全词表逐位 | fullvocab_e2e |
| 11 | Mini 数值 E2E | 真实 tokenizer+8decode diff 0.0 | mini_e2e_numerical |
| 12 | SSE 协议 | chunk/[DONE]/断开/异常/UTF-8 跨 chunk 全过 | sse_protocol_check |
| 13 | 门禁自测 | 假通过/缺失拦截有效 | gq_gate_selftest |

## 二、四级验收状态

| 级 | 验收 | 状态 |
|---|---|---|
| L1 CPU 自动化 | **PASS**（上表 13 项） | ✅ |
| L2 gfx936 离线编译 | **PASS**（4 .so SHA256+符号） | ✅ |
| L3 昆山 DCU 通用栈 | BLOCKED-HW（申请已提交） | ⏳ |
| L4 gfx936 BF16 生产 | BLOCKED-HW（申请已提交） | ⏳ |

## 三、真机就绪

- Runbook 四阶段：docs/REAL_MACHINE_RUNBOOK.md
- 申请：docs/REAL_MACHINE_APPLICATION.md（11 证据核验完整）
- 脚本：75 个（gq_slurm_gate.sh 调度+五层门禁+聚合器+全部证据）
- 回退：5 个 Q4_*_FUSED 开关 + 4 个 .q4bak 备份
- 仿真对照：S1 121.96 / S3 201.43 / S4 202.55 tok/s

## 四、结论

**整条软件栈执行路径：CPU+仿真环境已证（自动化体系 13 项客观证据）。**
唯一剩余：SSE-GPU-E2E + gfx936 硬件级（ISA/triton JIT/RCCL/capture/真实显存/S1-S5 性能）。
→ 真机授权后 runbook 四阶段执行，硬件实测确认 ≥100 tok/s（挑战 200）。
