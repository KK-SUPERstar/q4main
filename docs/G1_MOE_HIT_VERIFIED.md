# G1 MoE 内核命中验证（2026-12-13，真机）

## 本轮成果

**MoE HIP 内核真命中**：Q4-MOE-HYGON-HIT 标记 **4288 次调用**
（40 层 × ~107 decode token——每 token 每层一次，符合预期）

**dispatch 链路完整**：
```
TritonExpertsFL.apply → Q4-MOE-HYGON 分支（vendor_name=="hygon"）
→ moe_bf16_decode（HIP 内核 libq4moe_bf16.so）
→ 4288 次真实调用
```

## 性能影响：未提升（0.94 tok/s，与 reference 路径持平）

**分析**：
1. MoE 内核已 dispatch 但性能无变化——两种可能：
   - gfx936 上 HIP GEMM 内核不比 reference（Triton）快
   - 瓶颈在主机 dispatch 开销主导（MoE 计算非关键路径）
2. 4288 次调用证明**调用链正确**——问题在内核性能或整体开销分布

## 已验证的完整 dispatch 矩阵（真机）

| 内核 | dispatch 路径 | 命中证据 |
|---|---|---|
| HC gemv | hyperconnection 直调 ctypes | ✅ Q4-HC-DIAG 162 次 |
| MoE | TritonExpertsFL.apply → Q4-MOE-HYGON | ✅ **4288 次** |
| GDN | qwen_gdn_linear_attn（共享路径）| 待验证 |
| GEMV head | logits_processor 守卫 | 待验证 |
| KV 写 | flash_attn triton 回退 | ✅ Q4-HYGON-FALLBACK |

## 下一步（per-op timing 必要性确认）

MoE 内核命中但无收益 → **必须 per-op timing 定位真实开销分布**：
1. instrument decode 期各算子耗时（HC/MoE/GDN/QSA/head）
2. 区分"主机 dispatch 开销" vs "GPU 计算时间"
3. 若 GPU 计算占比低 → 主机开销削减（Graph/Python 批处理）
4. 若 GPU 计算占比高 → 内核性能优化（gfx936 GEMM 调优）

## 真机断点修复累计（4 个）

1. VMFault（hc_gemv grid 公式）→ Q4-GRIDFIX
2. Engram UVA → engram-config
3. EngineCore spawn → 共享文件系统 .so 同步
4. **MoE dispatch（TritonExpertsFL 绕过）→ Q4-MOE-HYGON patch**
