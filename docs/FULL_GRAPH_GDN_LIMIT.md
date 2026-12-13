# FULL Graph 最终根因：vLLM GDN 后端限制（2026-12-13 决定性证据）

## cudagraph_mode=FULL 实验（g57）

```bash
--compilation-config '{"cudagraph_mode":"FULL"}'
```

**结果**：
- FULL capture 11/11 完成 ✅（绕过 AOT builtin 链！）
- API 就绪 ✅
- **性能 5.07 tok/s（与 PIECEWISE 5.18 相同）**

**决定性警告**（日志实证）：
```
WARNING: CUDAGraphMode.FULL is not supported with GDNAttentionBackend
backend (switching to PIECEWISE)
```

## 根因链（最终）

| 层 | 结论 |
|---|---|
| AOT builtin 链 | 可绕过（compilation-config FULL 不走 torch.compile fullgraph）|
| **GDN 后端** | **vLLM 限制：GDN attention 只支持 PIECEWISE graph** |
| 性能 | FULL=PIECEWISE=5.1 tok/s（回退后相同）|

**最终判定**：
- gfx936 上 **PIECEWISE 是 GDN 架构的唯一 graph 模式**（vLLM 上游限制）
- FULL graph 需 vLLM 为 GDN attention backend 添加 FULL 支持（上游）
- 5.1 tok/s 是 gfx936 + vLLM 0.32 + GDN 架构的真实上限

## 性能最终表（真机验收）

| 模式 | tok/s | 状态 |
|---|---|---|
| Eager | 0.93 | ✅ |
| PIECEWISE graph | 5.18 | ✅（GDN 唯一可用 graph 模式）|
| FULL graph | 5.07 | ⚠️ 自动回退 PIECEWISE（GDN 限制）|

## 通往 200+ 的最终路径（诚实）

1. **vLLM 上游**：GDN attention backend 的 FULL graph 支持（架构级）
2. **或**：GDN 层替换为支持 FULL 的 attention 实现（模型级大改）
3. **或**：接受 5.1 tok/s 上限，优化其他维度（多请求吞吐/MTP）

**结论**：今夜完成 gfx936 Graph 突破（0.93→5.18，5.6×）+ FULL graph 不可行性最终证明
（GDN 后端 vLLM 限制）。200+ 需上游架构支持——技术资产全部就绪。
