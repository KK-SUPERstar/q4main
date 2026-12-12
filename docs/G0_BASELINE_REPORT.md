# G0 真机基线报告（2026-12-13，首个可信真机性能数据）

> 阶段 G0 出口达成：形成第一份可信的真实硬件性能报告。

## 一、真机环境核实

| 项 | 值 |
|---|---|
| 机器 | [REDACTED_HOST]:[REDACTED_PORT]（[REDACTED_INSTANCE]，2×HCU gfx936）|
| DTK | /opt/dtk（hipcc 编译验证通过）|
| 模型 | Qwen4-35B-A3B 完整 BF16（33 分片加载 100%）|
| 并行 | TP2（world_size=2，EngineCore+双 Worker 正常）|
| KV Cache | GPU KV cache 93,485 tokens（0.92 显存预算生效）|
| 精度 | BF16（dtype=torch.bfloat16）|

## 二、VMFault 根因与修复（本轮完成）

**根因**（真机 kernel args dump 解码）：
```
hc_gemv_kernel grid 公式与块覆盖列数不匹配：
  n0 = blockIdx.x * 64        // 块步长 64 列
  col0 = n0 + tid*2           // 128 线程 × 2 列 = 每块覆盖 256 列！
  grid.x = (N+63)/64          // N=256 → 4 块 → 覆盖 1024 列（4× 越界）
  col0≥N 时无条件读 w[0]      // 无守卫 → 越界读 W 末尾 → VMFault
```
**修复**（Q4-GRIDFIX，内核源码）：
```
n0 = blockIdx.x * 256         // 256 列/块（与 128×2 覆盖一致）
grid.x = (N+255)/256          // 步进匹配
if (col0 >= N) return;        // 余数 tile 越界列守卫
```
**关键教训**：修复后 .so 仍无效——真机加载的是 **INSTALLED 副本**
（venv amd/lib/），不是 REPO 副本（release/lib_gfx936/）。
候选顺序 ENV > INSTALLED > REPO > CWD——必须同步所有副本。

## 三、真实性能基线（G0 测量）

**统一口径**：单请求 / BF16 / TP2 / 2K 上下文 / 512 输出 / 3 次取中位数

| 指标 | 值 |
|---|---|
| **Decode 吞吐** | **0.6–0.9 tok/s**（3 次：0.6 / 0.9 / 0.9）|
| 对比正式目标 100+ tok/s | **差距 ~110×** |
| 对比撤回的 1.281 基线 | 低于之（口径不同不可比）|
| 对比仿真预测 S1 121.96 | **差距 ~135×** |

## 四、瓶颈定位（初步）

1. **Enforce eager 模式**（启动日志实证）：
   `Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup`
   → 每 token 全主机调度开销，无 Graph 快路径
2. 自定义 Kernel dispatch 证据未在 decode 日志出现（可能回退 reference 路径）
3. GPU VRAM 89%（KV 分配正常），请求间隙 HCU 0%（调度等待）

## 五、结论与下一步（G1）

- **引擎可用性：✅ 真机一次启动成功**（G0 出口达成）
- **性能：❌ 0.9 tok/s**（G1 攻坚起点）
- G1 方向：① 核实自定义 Kernel 实际命中（dispatch 探针）
  ② Graph capture 路径（解决 GLIBCXX 后）③ 逐算子耗时定位串行瓶颈
  ④ 对照 Roofline 找真实 HBM 利用率
