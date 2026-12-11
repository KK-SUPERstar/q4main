# 真机验收申请（REAL_MACHINE_APPLICATION，2026-12-12）

> 依据目标："先证明整条软件栈具备完整执行路径，再申请真机"。
> L1（CPU）+ L2（离线编译）已闭环——本申请提交真机授权请求。

## 一、申请内容

**申请项**：gfx936（Hygon HCU）真机验收
- 机器：[REDACTED_HOST]:[REDACTED_PORT]（[REDACTED_INSTANCE]，此前实测 2×HCU）
- 用途：L3（通用DCU栈）+ L4（gfx936 BF16生产）验收
- 资源：2 卡 TP2，BF16，gpu_memory_utilization=0.92
- 时长：预计 2-3 小时（runbook 四阶段）

## 二、申请依据（自动化体系客观证据）

| 证据 | 内容 | 绑定 |
|---|---|---|
| GQ五层门禁 | AGGREGATED: PASS（math/interface/state/fault/e2e） | git_sha 9c5590c |
| 30层门禁 | A类8+B类8+C类8+D类6 全闭环 | docs/GQ_FULL_COVERAGE_MATRIX.md |
| 18模型组件 | Embedding/PLE/HC/GDN/QSA/MoE/KV/MTP/LM Head/Sampler 全验证 | 同上 |
| 20环节执行链 | 17 PASS + 2 CPU部分 + SSE（真机） | docs/GQ_EXECUTION_CHAIN.md |
| 八条高风险链 | CPU全部闭环 | docs/HIGH_RISK_CHAINS.md |
| 双后端 | CPUReference=SimulatedGPU 指纹一致 | callchain_connectivity |
| 完整词表E2E | 248320，分块=全词表逐位 | fullvocab_e2e |
| Mini数值E2E | 真实tokenizer+8decode+双后端diff 0.0 | mini_e2e_numerical |
| 门禁自测 | 假通过/缺失拦截有效 | gq_gate_selftest |

## 三、真机验收范围（仅硬件级）

1. gfx936 ISA 执行（q4 内核 HSACO 实际运行）
2. triton_reshape_and_cache_flash JIT（KV写断点闭环）
3. RCCL 双卡真实通信（TP2 AllReduce）
4. Graph capture 实测（GLIBCXX 3.4.32 解决后）
5. 真实显存峰值（0.92 门核验，KV ≥291,294 token）
6. S1-S5 性能（目标 ≥100 tok/s，挑战 200）
7. SSE 流式响应 + OpenAI API 实测
8. Worker 真机生命周期（重启/退出）

## 四、验收判据（runbook 四阶段）

- Phase 0 环境：git_sha 核对 + DTK 绑定 + .so 冒烟
- Phase 1 数值：逐层 ≤2.5e-3 / Logits ≤2⁻⁸ / MTP 回滚
- Phase 2 性能：S1 ≥100 / S3 ≥179 / S4 MTP ≥180 tok/s
- Phase 3 准入：A03/P0.2b/P0.4/P0.5/B01 真机项

## 五、约束遵守

- GPU/DCU=0 至今未申请任何设备资源（本申请为首次）
- 回退预案：5个Q4_*_FUSED开关 + 4个.q4bak备份
- 仿真预测对照：S1 121.96 / S3 201.43 / S4 202.55 tok/s
- 三级独立记录：L1/L2 PASS ≠ L3/L4 PASS（真机为准）
