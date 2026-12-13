# FlagOS 原版 vs 当前修改版：架构差异审计报告（2026-12-13）

> 用户指令：审计原版FlagOS与当前修改版的差异，定位性能差距原因。
> 证据来源：真机session捕获的serve配置+源码审查（真机已关闭）。

## 一、关键差异矩阵（真机实证）

| 机制 | FlagOS原版/GPUWorks | 我们的当前版 | 差异性质 | 性能影响 |
|---|---|---|---|---|
| **ModelRunner** | **V2**（GPUWorks） | **V1**（真机config实证） | **适配选择** | **重大（V1逐层Python编排=97%瓶颈）** |
| Custom AllReduce | 启用 | **禁用**（disable_custom_all_reduce=True） | 平台限制* | 中（TP2通信路径） |
| FlagGems MoE | 启用（FlagGems算子） | TritonExpertsFL+自研HIP内核 | 替换 | 低（A/B零差异实证） |
| GDN路径 | FlagOS专项适配 | 自研dispatch（q4_gdn_fused） | 替换 | 低（dispatch正确） |
| HIP Graph | 发布方案开启 | 自研修复（4断点） | 替换 | —（已可用） |
| V1/V2调度 | V2批处理 | V1逐层 | 适配选择 | **重大** |

*AllReduce：真机源码审计——parallel.py:1150 `if not current_platform.use_custom_allreduce(): disable=True`——
**Hygon平台不支持custom allreduce kernel→vLLM强制禁用**。GPUWorks的60.6 tok/s
要么用了不同通信路径，要么V2 runner掩盖了AllReduce开销。

## 二、核心发现：V1 vs V2 ModelRunner（最可能差距源）

**真机config实证**：`Initializing a V1 LLM engine`——我们跑V1。
**GPUWorks FlagOS方案**：V2 ModelRunner（用户对比表+env VLLM_USE_V2_MODEL_RUNNER存在）。

**V1 vs V2差异**（vLLM架构知识+HCU bursty实证）：
- V1：逐层Python编排（每层attn_metadata准备/shape dispatch/结果搬运）→ 97% host开销
- V2：**批处理执行模型**（减少Python层数，scheduler与执行更紧耦合）

**HCU bursty证据**（graph模式采样）：mostly 0-2.5%+spike——GPU等host。
V1的逐层编排是5.07 tok/s的主因；V2可能将Python开销压缩数倍。

## 三、排除项（有证据）

| 怀疑 | 证据 | 结论 |
|---|---|---|
| FlagGems关闭导致退化 | vllm_fl use_flaggems默认True；MoE走TritonExpertsFL（FlagGems路径）| ❌ 未关闭 |
| 自研内核拖慢 | A/B零差异（5.13 vs 5.10）| ❌ 内核非瓶颈 |
| Graph修复引入开销 | capture 19/19+replay正常 | ❌ graph正常工作 |
| 算子回退频繁 | dispatch实证（MoE 4288+HC 162次命中）| ❌ 回退罕见 |

## 四、真机重启后验证实验清单（按优先级）

| # | 实验 | 预期 | 命令 |
|---|---|---|---|
| **1** | **V2 ModelRunner** | **最大嫌疑** | export VLLM_USE_V2_MODEL_RUNNER=1 + 标准graph serve |
| 2 | 原版FlagOS launch脚本对照 | 基线 | /root/private_data/qwen4_vllm/launch_tp2_now.sh |
| 3 | FlagGems MoE原生路径 | 排除自研影响 | switch moe_up_gate off |
| 4 | TP1对照（若显存够）| 排除TP2通信 | --tensor-parallel-size 1 |

## 五、判定

**首要嫌疑：V1 ModelRunner**（适配过程中选择，非平台限制）。
GPUWorks用V2达到60.6——V1的逐层Python编排是5.07 vs 60.6差距的最可能解释。
Custom AllReduce是平台限制（非选择），但V2 runner可能改变通信调度模式。
