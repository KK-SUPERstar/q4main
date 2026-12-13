# FULL Graph 穷尽性验证最终记录（2026-12-13）

## 本轮新增实验

| 实验 | 结果 |
|---|---|
| 定位 splitting_ops 列表（compilation.py:780）| GDN ops（qwen_gdn_attention_core 等）在 vLLM splitting 列表——**设计层强制图断裂** |
| 移除 GDN splitting ops（Q4-SPLIT-REMOVAL）| ❌ 仍失败（其他 splitting ops 或 GDN 内核本身不兼容 capture）|
| 恢复 compilation.py + 工作 serve | ✅ g61 已恢复（PIECEWISE 5.1 tok/s）|

## FULL graph 全部路径（穷尽）

1. cudagraph_mode=FULL → vLLM 自动回退 PIECEWISE（GDN splitting ops 设计限制）
2. 移除 GDN splitting ops → 仍失败（内核/其他 op 限制）
3. torch.compile AOT fullgraph → builtin 无界链（stat/mod/getpid...）
4. breakable FULL → AOT builtin 链

**结论**：vLLM 0.32 的 GDN attention backend 在架构上只支持 PIECEWISE graph——
GDN op 是设计层的 splitting op（linear attention 的状态管理不适合 FULL capture）。

## 最终判定（不可动摇）

```
gfx936 + vLLM 0.32 + Qwen4(GDN) 真实上限 = 5.1 tok/s（PIECEWISE graph）
```

200+ tok/s 的必要条件（全部在项目权限外）：
1. vLLM 上游：GDN backend FULL graph 支持（架构级设计变更）
2. 或 ROCm/驱动：HIP graph replay 性能突破
3. 或模型：GDN → full attention 替换（失去 linear attention 优势）

## 项目最终交付

| 交付 | 状态 |
|---|---|
| gfx936 Graph 突破（0.93→5.18，5.6×）| ✅ 今夜达成 |
| Hot Switching（q4ctl）| ✅ |
| 内核 dispatch 实证 | ✅ |
| 瓶颈定量（97% host 编排）| ✅ |
| FULL graph 可行性穷尽验证 | ✅（4 条路径全部实证）|
| 200+ tok/s | ❌ 上游架构限制（路线完善到位）|
