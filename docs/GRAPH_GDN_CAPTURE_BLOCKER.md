# Graph 模式最终根因：GDN HIP Stream Capture 不兼容（2026-12-13）

> 目标：真实 Decode 200+ tok/s。Graph 是消除主机 dispatch 的架构路径。

## 修复链（全部真机实证）

| # | 缺口 | 修复 | 状态 |
|---|---|---|---|
| 1 | weak_ref_tensor 无 HIP 注册 | vendor=="hygon" no-op wrapper（torch_utils.py + vllm_fl graph.py） | ✅ capture 越过 |
| 2 | headroom 4.0GiB 挤占 KV | DEFAULT_HEADROOM_GB 4.0→1.0（hygon worker.py） | ✅ KV 分配 |
| 3 | max_num_seqs 256 > Mamba blocks | --max-num-seqs 64 | ✅ |
| 4 | **GDN/mamba 原生路径不支持 HIP stream capture** | q4ctl switch gdn_conv_scan off（我们的 dispatch） | ❌ **无效** |

## 最终断点（g42/g43 真机 traceback）

```
qwen_gdn_linear_attn.py:1779 _forward_core_decode_non_spec
  → torch.AcceleratorError: HIP error: hipErrorStreamCaptureUnsupported
```

**关键证据**：关闭我们的 GDN 融合 dispatch（q4ctl switch off）后错误**不变**——
说明 hipErrorStreamCaptureUnsupported 来自 **vLLM 原生 GDN/mamba 路径**
（qwen_gdn_linear_attn.py 的 triton kernel），非我们的融合内核。

**含义**：vLLM 上游的 GDN linear attention triton kernel 在 gfx936 上
不支持 HIP stream capture——这是 vLLM/torch 上游兼容缺口，非项目权限内可修。

## 状态总表

| 模式 | 状态 | 性能 |
|---|---|---|
| Eager | ✅ 可用（0.93 tok/s）| 主机 dispatch 主导 |
| Graph | ❌ **GDN HIP capture 不兼容（上游）** | — |

## 通往 200+ 的诚实结论

1. weak_ref 修复证明 Graph 基础设施可用（PIECEWISE 19/19 完成）
2. 但 GDN 层（30/40 层的核心路径）在 gfx936 不支持 HIP stream capture
3. **Graph 完整模式被 vLLM 上游阻断**——除非上游修复 GDN triton kernel 的
   HIP capture 支持，或 vLLM 提供 GDN 的非-capture graph 路径

## 已完成的技术资产

- weak_ref HIP no-op（vendor 判断）——可复用于其他 capture 场景
- headroom 调优 + max-num-seqs——graph 模式必要参数
- Hot Switching（q4ctl）——运行时 A/B 已就绪
- MoE/HC 内核 dispatch 实证（4288+162 次）
- Eager 基线 0.93 tok/s + 瓶颈量化（主机 dispatch 主导）
