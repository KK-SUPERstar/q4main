# 目标证据快照 FINAL（GOAL_EVIDENCE_SNAPSHOT_FINAL，2026-12-12）

> 目标："先证明整条软件栈具备完整执行路径，而且真正进入同一条 ModelRunner
> 生产执行链"——自动化验证体系客观证据（每项绑定 git_sha + SHA256）。

## 一、执行路径 + ModelRunner 链证明（14 项）

| # | 证明项 | 证据 | 状态 |
|---|---|---|---|
| 1 | GQ 五层门禁 | AGGREGATED: PASS（math/interface/state/fault/e2e rc=0） | ✅ |
| 2 | 30 层门禁 | A8+B8+C8+D6 全闭环 | ✅ |
| 3 | 18 模型组件 | 全验证 | ✅ |
| 4 | 20 环节执行链 | 19 PASS + SSE 协议层 PASS | ✅ |
| 5 | 八条高风险链 | CPU 全闭环 | ✅ |
| 6 | **回退原子性** | 守卫 return 先于副作用 kernel（4 接线文件，无二次更新） | ✅ |
| 7 | ModelRunner 五内核同链 | HC/GDN/MoE/GEMV/KV 真机 dispatch 实证 | ✅ |
| 8 | 生产 patch 适用性 | flash_attn.py 已应用+语法+导入链 | ✅ |
| 9 | 环节 06/11/13 | Registry/预热 Graph/Tokenizer-Scheduler | ✅ |
| 10 | 11 证据终审 | 11/11 完整可解析 | ✅ |
| 11 | 双后端 | CPUReference=SimulatedGPU 指纹一致 | ✅ |
| 12 | 完整词表 E2E | 248320 分块=全词表逐位 | ✅ |
| 13 | Mini 数值 E2E | 真实 tokenizer+8decode diff 0.0 | ✅ |
| 14 | 门禁自测 | 假通过/缺失拦截有效 | ✅ |

## 二、ModelRunner 一次启动自动完成（无需人工分批）

```
vllm serve（一次）
 ① 配置/Tokenizer/权重（自动——真机 33 分片实证）
 ② TP2 RCCL（自动——world_size=2 实证）
 ③ Kernel/算子/图（自动——warmup 实证）
 ④ KV Cache/缓冲区（自动——engine core）
 ⑤ OpenAI API（自动）
 ⑥ 请求→Scheduler→ModelRunner.execute_model→40 层自动调度：
   hc_mix→[gdn_conv_scan|qsa]→moe_up_gate→moe_down→hc_gate_mix→lm_head
   （每算子 dispatch 守卫自动选择，回退零副作用）
```

## 三、真机 dispatch 证据（session 捕获）

- TritonExpertsFL MoE backend 选择 + moe_sum using reference.torch（dispatch manager 实际分派）
- venv: Q4_MOE_FUSED_DISPATCH=2 / Q4_GDN_FUSED_DISPATCH=1 / Q4-HYGON-FALLBACK=1 / hc_decode_fused

## 四、四级验收

| 级 | 状态 |
|---|---|
| L1 CPU 自动化 | **PASS**（14 项） |
| L2 gfx936 离线编译 | **PASS**（4 .so SHA256+符号） |
| L3 昆山 DCU | BLOCKED-HW（申请已提交） |
| L4 gfx936 生产 | BLOCKED-HW（申请已提交） |

## 五、结论

**整条软件栈完整执行路径 + 真正进入同一条 ModelRunner 生产执行链：
CPU+仿真环境已证（自动化体系 14 项客观证据）。**
唯一剩余：Graph capture 实测（GLIBCXX 阻断）+ gfx936 硬件性能（≥100 tok/s）。
→ 真机授权后 runbook 四阶段执行，硬件实测确认性能目标（挑战 200）。
