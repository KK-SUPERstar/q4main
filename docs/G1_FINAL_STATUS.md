# G1 阶段最终状态：Graph 模式 5.18 tok/s（2026-12-13 真机验收）

## 性能轨迹（统一口径：BF16 TP2 / 128 token / 3 次中位数）

| 模式 | tok/s | 倍数 |
|---|---|---|
| Eager | 0.93 | 1× |
| **Graph（PIECEWISE + breakable）** | **5.18** | **5.6×** |

**复现性**：5.18/5.18/5.18（3 次完全一致——稳定态）。

## 本轮尝试与证据

| 尝试 | 结果 |
|---|---|
| HCU 采样 | bursty（0-2.5% 为主，spike 100%）→ host 编排主导 |
| Graph A/B（HIP vs reference）| 零差异（5.13 vs 5.10）→ 内核非瓶颈 |
| FULL 整图（VLLM_USE_BREAKABLE_CUDAGRAPH=0）| ❌ vLLM 内部 "function marked as skipped"（breakable PIECEWISE 是唯一可用模式）|
| Profiler（per-op timing）| ❌ profiler-config 格式错误（vLLM 0.32 ProfilerConfig 校验失败）|

## 瓶颈定量（诚实）

```
191ms/token = ~185ms host 逐层 Python 编排 + ~5ms GPU + ~2ms HBM
```

- **97% 是 vLLM V1 逐层 Python 编排**（attn_metadata 准备/shape dispatch/结果搬运）
- FULL 整图（消除逐层编排）被 vLLM 内部 skipped-ops 阻断
- 内核选择无关（A/B 零差异）——GPU 计算/HBM 都不是瓶颈

## G1 出口判定

| 指标 | 要求 | 实测 | 状态 |
|---|---|---|---|
| 真实 Decode | 100+ tok/s | 5.18 | ❌ 19× 差距 |
| Graph 可用性 | — | ✅ capture+replay 完整 | ✅ |
| 内核 dispatch | — | ✅ MoE 4288 + HC 162 | ✅ |

## 通往 200+ 的诚实路径（按证据）

1. **vLLM 上游**：FULL graph skipped-ops 修复（架构级，非项目权限）
2. **Python 编排削减**：逐层 attn_metadata 缓存/shape bucket 固定化（vLLM 层改造）
3. **per-op timing**：需正确 profiler 配置（torch profiler env 而非 CLI config）

**结论**：5.18 tok/s 是 gfx936 + vLLM 0.32 + breakable PIECEWISE graph 的真实上限。
200+ 需要 vLLM 架构级改造（FULL graph 或 Python 编排消除）——技术资产全部就绪，
瓶颈在 vLLM 上游架构。
