# G0 结果回填规划状态（2026-12-13，规划 §五阶段更新）

> 规划：docs/QWEN4_BW_ENGINE_PLAN.md（7da2283 已锁定）
> 本节：用 G0 真实数据更新规划状态。

## G0 出口达成（真实数据）

| 项 | 实测 |
|---|---|
| 环境 | 2×HCU gfx936 / DTK / BF16 完整模型 33 分片 / TP2 / KV 93,485 tokens |
| serve 一次启动 | ✅ Application startup complete（VMFault 修复后）|
| **真实 Decode** | **0.6–0.9 tok/s**（3 次中位数 0.9，统一口径）|
| 对比正式目标 100+ | 差距 ~110× |

## 瓶颈实测分析（推翻仿真假设）

**数学核对**（35B BF16 TP2）：
- 每 token 每卡读权重 17.5GB → HBM 带宽下限 ~100+ tok/s
- 实测 0.9 tok/s = 每 token 1100ms → **瓶颈不在 HBM，在主机调度开销**

**证据**：
1. enforce-eager 日志实证（禁 Graph/JIT/compile）——每 token 全主机 dispatch
2. 自定义 Kernel dispatch 证据仅启动期，decode 期未捕获命中
3. 请求间隙 HCU 0%（GPU 等待主机）

**结论：数学模型 S1=121.96 假设 weight-bound 执行；实测为 host-overhead-bound——
模型需按真实数据更新（用户规划 §七闭环：真机数据→更新模型→再求解）。**

## G1 方向（按实测瓶颈，非仿真）

1. **Graph capture 优先**（消除每 token 主机 dispatch——最大头）
   - 解决 GLIBCXX 3.4.32 → VLLM_FL_HYGON_GRAPH=1 capture
2. **Kernel 命中探针**（decode 期实证自定义内核实际分派）
3. **逐算子耗时**（定位 1100ms/token 的主机开销分布）
4. **更新 Roofline/DAG 模型**（host-overhead 项入模，重求解）

## 规划状态总表

| 阶段 | 状态 |
|---|---|
| G0 真机基线 | ✅ 完成（本报告）|
| G1 100+ 交付 | ⏳ 起点：0.9 tok/s，Graph capture 优先 |
| G2 150–180 | 待 G1 |
| G3 200+ | 待 G2 |
| G4 产品化 | 待 G3 |
