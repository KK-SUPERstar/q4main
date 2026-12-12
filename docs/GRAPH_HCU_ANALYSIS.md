# Graph 模式瓶颈分析：HCU bursty 证据（2026-12-13）

## HCU 利用率采样（decode 期间，2s 间隔 × 12）

```
mostly 0-2.5%, occasional spikes: 16%, 23.8%, 50%, 100%
```

**bursty 模式 = host-bound**：GPU 在 graph launch 时突发工作，
launch 之间空闲等待 host。Graph 消除了部分 dispatch（5.6×），
但**逐层 Python 编排开销仍在**（vLLM V1 model forward 循环：
40 层 × ~4.8ms Python/层 ≈ 191ms/token）。

## 性能分解（诚实）

| 层 | 耗时/token | 占比 |
|---|---|---|
| HBM 权重读取（理论下限）| ~1-2ms | <1% |
| **host 逐层 Python 编排** | **~185ms** | **~97%** |
| GPU 计算 | ~5ms | ~3% |

**结论：5.23 tok/s 仍被 host Python 编排锁死**——
graph replay 快，但 vLLM V1 每层的 Python 前后处理
（attn_metadata 准备、shape dispatch、结果搬运）占主导。

## 通往 200+ 的真实路径（按可行性）

1. **模型级整图**（FULL graph 已 capture 11 shapes）：
   让整个 model forward 一次 launch——vLLM V1 的 FULL graph
   模式应已部分实现；需验证 decode 是否走 FULL（非 PIECEWISE）
2. **Python 编排削减**：减少每层 host 侧张量准备
   （attn_metadata 缓存、shape bucket 固定化）
3. **HCU 稳态化验证**：若 FULL graph 生效，HCU 应稳态高负载

## 状态

| 项 | 值 |
|---|---|
| Eager | 0.93 tok/s |
| Graph（当前）| 5.23 tok/s（host 编排主导）|
| 理论 HBM 下限 | ~500 tok/s |
| 距 200+ | 38×（需模型级整图或 Python 编排削减）|
