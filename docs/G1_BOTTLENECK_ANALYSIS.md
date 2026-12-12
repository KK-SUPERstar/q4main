# G1 性能攻坚：瓶颈量化与优化路径（2026-12-13 真机实测）

> 目标：真实 Decode 200+ tok/s。实测起点 0.93 tok/s。

## 一、TTFT 分离实测（g12，eager 模式）

| 测试 | 结果 |
|---|---|
| max_tokens=1 | 2.51s（TTFT≈2.5s + 1 token） |
| max_tokens=64 | 69.16s（0.93 tok/s） |
| **稳态 per-token** | **(69.16-2.5)/63 ≈ 1.04s/token** |

**结论：per-token 执行成本 ~1s——非固定开销问题，是每 token 执行链本身。**
40 层 × Python dispatch × reference 路径 → 1s/token 合理。

## 二、瓶颈定位（实测证据）

| 层 | 状态 | 证据 |
|---|---|---|
| HBM 带宽 | 未饱和 | 每 token 每卡读 ~2-4GB（8 专家激活）→ 理论 300+ tok/s；实测 0.93 → GPU 等待主机 |
| 主机 dispatch | **主瓶颈** | 1s/token = Python 全链 dispatch；请求间隙 HCU 0% |
| Graph capture | blocked | weak_ref_tensor HIP 兼容缺口（torch 假设 CUDA）|
| MoE 内核 | **未命中** | TritonExpertsFL backend 选择（绕过我们的 dispatch）+ venv 缺 libq4moe_bf16.so |
| HC 内核 | ✅ 命中 | ctypes 直调（不经 dispatch manager）|

## 三、MoE 未命中根因（两个）

1. **Backend 选择**：日志 "Using TritonExpertsFL MoE backend"——vLLM 选择 TritonExpertsFL
   后端，其 forward 不经过 UnquantizedFusedMoEMethod.forward_native（我们的 dispatch 在那里）
2. **库缺失**：venv amd/lib/ 无 libq4moe_bf16.so（只有 gdn/gemv）——INSTALLED 候选缺失，
   REPO 候选存在但 backend 路径未到达 dispatch

## 四、优化路径（按预期收益排序）

| # | 措施 | 预期 | 依赖 |
|---|---|---|---|
| 1 | **MoE backend 修复**（强制 unquantized 或 patch TritonExpertsFL forward）| 最大（MoE 是最重层）| 中（dispatch 链修改）|
| 2 | **Graph capture Hygon 兼容**（weak_ref_tensor 替代）| 消除每 token 主机 dispatch | 高（torch HIP 兼容专项）|
| 3 | **库同步**：libq4moe_bf16.so → venv INSTALLED | MoE 内核可加载 | 低（cp）|
| 4 | **逐算子耗时 instrument** | 量化 1s 分布 | 低 |
| 5 | Eager Python 开销削减 | 中 | 中 |

## 五、数学核对（为何 100+ 可达）

- 激活参数/token：dense ~0.5B + 8 专家 × ~0.25GB ≈ 2.5GB/card
- gfx936 HBM ~1.5TB/s → 2.5GB/1.5TB/s ≈ 1.7ms/token → **理论 ~600 tok/s（HBM 下限）**
- 实测 1040ms/token = **HBM 利用率 ~0.2%** → 纯主机开销问题
- **修复 dispatch/Graph 后 100+ 数学上可达；200+ 需同时消 Python 开销**

## 六、状态

- G0 ✅ / G1 ⏳（0.93 tok/s，瓶颈量化完成，优化路径明确）
- 三个真机断点已修：VMFault（grid 公式）/ Engram UVA / EngineCore spawn
- Graph：blocked（weak_ref_tensor）| MoE：TritonExpertsFL 绕过（可修）
- 下一步：MoE backend 修复（预期最大收益）
