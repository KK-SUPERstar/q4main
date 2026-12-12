# G1 攻坚进展（2026-12-13）：Graph 模式内存冲突 + Dispatch 发现

> 目标：真实 Decode 200+ tok/s。起点 0.9 tok/s（G0 基线）。

## 一、Graph 模式尝试结果

| 尝试 | 配置 | 结果 |
|---|---|---|
| g5/g6 | VLLM_FL_HYGON_GRAPH=1 + 0.92 | Free memory 5.33GiB（残留进程占 VRAM）|
| g7/g8 | 清理后 + 0.92 | **Graph capture 预留 4.0GiB → KV cache 块无内存** |
| g9 | 清理后 + 0.85 | 同上（No available memory for cache blocks）|

**根因**：Hygon worker 预留 4.0GiB KV budget 给 graph capture
（日志：reserving 4.0 GiB of the KV cache budget, device budget cap 19.2GiB）
→ 剩余不足以分配 cache blocks → EngineCore 初始化失败。

**结论**：Graph capture 需要调整显存预算分配（降低 capture 预留
或提高总 budget）——属 vllm_fl hygon worker 参数，需进一步研究。

## 二、关键发现：MoE Dispatch 走 reference.torch

**证据**（eager g4 + graph g8 日志一致）：
```
Op 'invoke_fused_moe_triton_kernel' using 'reference.torch'
Op 'moe_sum' using 'reference.torch'
Op 'silu_and_mul' using 'reference.torch'
Op 'topk_softmax' using 'reference.torch'
```
- vllm_fl dispatch manager 将 MoE ops 路由到 reference.torch
- 我们的 HIP MoE 内核（libq4moe_bf16.so）**未通过 dispatch manager 命中**
- HC gemv 内核正常（hyperconnection.py 直接 ctypes 调用——不经 dispatch manager）

**影响**：MoE 是模型最重部分（E=256 top-8）——走 reference 路径
可能是 0.9 tok/s 的重要因素（但 host overhead 仍是主瓶颈）。

## 三、瓶颈分析更新

| 层 | 状态 |
|---|---|
| HBM 带宽 | 17.5GB/card/token → 下限 ~100 tok/s（未达）|
| 主机 dispatch | enforce-eager 每 token 全主机调度（主嫌疑）|
| Graph capture | 内存冲突未解决（blocked）|
| MoE 内核 | reference.torch 回退（未优化路径）|
| HC 内核 | ✅ HIP 内核命中（ctypes 直调）|

## 四、下一步（G1 续）

1. **Graph capture 内存调优**：研究 hygon worker capture 预留参数
   （VLLM_FL_HYGON_GRAPH_CAPTURE_GB 或类似），降低预留或调整 budget
2. **MoE dispatch 修复**：让 dispatch manager 命中 HIP 内核
   （查 dispatch 表配置/vendor 路由条件）
3. **逐算子耗时**：decode 期 instrument 定位 1100ms 分布
4. **Eager 模式优化**：即使无 Graph，减少每 token Python 开销

## 状态

- G0 ✅ / G1 ⏳（0.9 tok/s 起点，两个明确修复方向）
- Graph: BLOCKED（内存冲突，可解）
- MoE dispatch: reference.torch（可修）
