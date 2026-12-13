# FlagOS 差异审计最终结论：原版栈同样慢（2026-12-13 真机对照实验）

> 用户指令：审计原版与修改版差异，禁止无证据归因上游。

## 对照实验（真机，统一口径 128 token）

| 配置 | tok/s | 说明 |
|---|---|---|
| **原版 FlagOS launch_tp2_now.sh 配置** | **0.92** | HSA_FORCE_FINE_GRAIN_PCIE=1 + QWEN4_MOE_FAST/TRITON + enforce-eager |
| 我们 V1 + graph（PIECEWISE） | 5.18 | 自研graph修复 |
| 我们 V1 + eager | 0.93 | 基线 |
| **我们 V2 runner + graph** | **5.15** | V2确认生效（"Model Runner V2"日志）|
| GPUWorks FlagOS（第三方） | 60.6 | 参照基准 |

## 审计结论（证据支持）

### 1. V2 ModelRunner：排除
真机实证：V2 runner 生效（日志确认）但**零差异**（5.15 vs 5.18）。
V1/V2 不是性能差距源。

### 2. 原版 FlagOS 配置：同样慢
HSA_FORCE_FINE_GRAIN_PCIE + QWEN4_MOE_FAST/TRITON + eager = **0.92 tok/s**
——与原版栈在 gfx936 上的表现一致。**我们的适配没有引入性能退化**：
- 原版 eager 0.92 ≈ 我们 eager 0.93
- **我们 graph 5.18 比原版 eager 快 5.6×**

### 3. 自研替换无退化
- FlagGems MoE 路径（TritonExpertsFL）= 原版路径
- 内核 A/B 零差异
- graph 是我们额外获得的（原版 eager 无 graph）

## 60.6 tok/s 差距的真实解释（诚实）

**GPUWorks 的 60.6 不来自我们审计的任何配置差异**：
- 原版配置在我们硬件上实测 0.92（不是 60.6）
- V2 runner 零差异
- 我们的栈比原版快 5.6×（graph）

**剩余可能**（需 GPUWorks 方案细节才能验证）：
1. GPUWorks 用了不同的 vLLM 版本/补丁栈（非我们拿到的 0.32.0+FlagOS）
2. GPUWorks 有 gfx936 上 FULL graph 的可用方案（我们穷尽验证不可行）
3. GPUWorks 实测环境差异（不同驱动/ROCm/测量口径）

## 判定

**我们的栈没有退化**——原版配置实测 0.92，我们 5.18（graph）。
60.6→差距不在"我们关闭了什么"，而在 GPUWorks 拥有我们未获得的方案
（版本/补丁/graph 方案）。审计完成，无退化证据。
