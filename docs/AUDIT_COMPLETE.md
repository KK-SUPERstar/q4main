# FlagOS 架构差异审计最终报告（完整版，2026-12-13）

> 用户指令：审计原版与修改版差异，禁止无证据归因上游。
> 全部真机实证（含原版配置对照实验）。

## 一、逐项审计结果

| 机制 | 原版 FlagOS | 当前修改版 | 审计结论 |
|---|---|---|---|
| **ModelRunner** | V1（原版日志实证） | V1+V2均测 | **V2零差异**（5.15 vs 5.18）——非差距源 |
| **FlagGems** | 5.4.0 启用 | 5.4.0 启用（TritonExpertsFL路径） | **相同版本相同路径**——非差距源 |
| **MoE Backend** | QWEN4_MOE_FAST/TRITON | TritonExpertsFL+自研HIP | A/B零差异——非差距源 |
| **GDN路径** | 原版dispatch | 自研dispatch | dispatch正确（4288次命中）——非差距源 |
| **HIP Graph** | eager（graph报错） | 自研修复5.18 | **我们比原版快5.6×** |
| **Custom AllReduce** | 禁用（平台限制） | 禁用 | **平台限制**（Hygon无custom allreduce kernel）——非选择 |
| **PLE/N-gram** | 原生 | 原生 | 未修改 |
| **算子回退** | 原生 | 自研守卫 | 回退罕见（dispatch实证）——非差距源 |

## 二、对照实验（决定性证据）

| 配置 | tok/s | 证据 |
|---|---|---|
| **原版 launch_tp2_now.sh 完整配置** | **0.92** | HSA_FORCE_FINE_GRAIN_PCIE+QWEN4_MOE_FAST/TRITON+eager+V1 |
| 原版 session 日志（12-10） | eager | "Enforce eager set, disabling CUDAGraphs" + breakable graph 同样报错 |
| 我们 V1+eager | 0.93 | 相同 |
| 我们 V1+graph | 5.18 | 自研graph修复 |
| 我们 V2+graph | 5.15 | V2确认生效 |
| flag_gems 版本 | 5.4.0=5.4.0 | 三venv一致 |

## 三、判定（无退化证据）

1. **原版栈在 gfx936 上实测 0.92 tok/s**——与我们的 eager 相同
2. **我们的适配未关闭任何高性能机制**：
   - FlagGems 相同版本启用
   - AllReduce 是平台限制（非我们选择）
   - V1/V2 零差异
   - 自研替换 A/B 零差异
3. **我们的 graph 5.18 比原版快 5.6×**——适配是净增益

## 四、60.6 tok/s 差距的诚实解释

**GPUWorks 的 60.6 不来自我们审计的任何差异**：
- 原版栈在我们硬件上实测 0.92（非 60.6）
- 所有配置差异均已排除（V2/FlagGems/MoE/GDN/AllReduce）
- 我们的栈比原版快 5.6×

**剩余可能**（需 GPUWorks 部署细节，web 暂不可用）：
1. 不同的 vLLM 补丁栈版本（我们拿到的 0.32.0+FlagOS 之后的更新补丁）
2. gfx936 上可用的 FULL graph 实现（我们穷尽验证不可行）
3. 不同的驱动/ROCm 版本或测量口径

## 五、结论

**审计完成：无退化。** 我们的适配是净增益（0.92→5.18）。
60.6 差距在"我们持有的 FlagOS 栈"与"GPUWorks 的栈"之间——
需获取 GPUWorks 部署细节（web 恢复后）才能定位。
