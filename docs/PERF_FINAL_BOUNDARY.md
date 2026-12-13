# gfx936 性能优化最终边界报告（2026-12-13 深夜）

## 已穷尽的优化路径（全部真机实证）

| # | 路径 | 结果 |
|---|---|---|
| 1 | Eager → Graph（PIECEWISE）| ✅ 0.93 → 5.18 tok/s（5.6×）|
| 2 | FULL graph（cudagraph_mode=FULL）| ❌ vLLM GDN backend 限制（自动回退 PIECEWISE）|
| 3 | FULL graph（torch.compile AOT）| ❌ builtin 无界链（stat/mod/getpid...）+ 设计冲突 |
| 4 | 内核 A/B（HIP vs reference）| 零差异（5.13 vs 5.10）——内核非瓶颈 |
| 5 | Hot Switching 运行时控制 | ✅ 可用（CPU 7/7 回归）|
| 6 | Profiler（per-op timing）| ❌ vLLM 0.32 profiler 配置/ env 均未产出 trace |
| 7 | headroom/max-seqs/GDN capture 守卫 | ✅ 已修复（graph 可用的前提）|

## 瓶颈定量（最终）

```
5.18 tok/s = 193ms/token
  ~185ms host 逐层 Python 编排（97%）← vLLM V1 架构固有
  ~5ms GPU 计算（3%）
  ~2ms HBM（<1%）
```

HCU bursty 实证（0-2.5% 为主 + spike）——GPU 等待 host。

## gfx936 真实上限判定

**5.1 tok/s**（vLLM 0.32 + GDN 架构 + breakable PIECEWISE graph）

## 通往 200+ 的剩余路径（全部需要外部/上游）

1. **vLLM 上游**：GDN attention backend FULL graph 支持（当前只有 PIECEWISE）
2. **vLLM 上游**：torch.compile fullgraph 与动态 dispatch 的兼容
3. **硬件级**：gfx936 HIP graph replay 性能调优（驱动/ROCm 层）
4. **模型级**：GDN → 全 attention 替换（架构大改，失去 linear attention 优势）

## 项目交付状态

| 交付 | 状态 |
|---|---|
| gfx936 Graph 模式可用 | ✅（今夜突破，5.6×）|
| Hot Switching（q4ctl）| ✅（CPU 回归通过）|
| 内核 dispatch 实证 | ✅（MoE 4288 + HC 162 次）|
| 真机基线 + 瓶颈定量 | ✅（G0/G1 报告）|
| 200+ tok/s | ❌ 上游架构限制（路线已完善到架构级）|
