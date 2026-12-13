# GPUWorks 60.6 tok/s 差距：本地穷尽验证最终报告（2026-12-13）

> 目标：定位我们 5.18 vs GPUWorks 60.6（12×）的差距原因。

## 本地可验证变量全部穷尽（真机对照实验）

| 变量 | 实验 | 结果 |
|---|---|---|
| V2 ModelRunner | V2+graph | 零差异（5.15） |
| HSA_FORCE_FINE_GRAIN_PCIE | graph+HSA | 零差异（5.15） |
| 原版 FlagOS 完整配置 | launch_tp2_now.sh | **0.92**（原版也慢）|
| FlagGems 版本 | 三 venv 核对 | 5.4.0 相同 |
| vllm_fl 版本 | rollback 对比 | 相同（g4856534）|
| MoE backend A/B | HIP vs reference | 零差异 |
| Custom AllReduce | 源码审计 | 平台限制 |
| FULL graph | 4 路径穷尽 | GDN 上游限制 |
| 内核 dispatch | 实证 | 正确（4288+162）|

## 判定（证据完整）

**本地所有可验证变量均无法解释 12× 差距**：
- 原版栈在我们硬件实测 0.92（非 60.6）
- 我们的栈比原版快 5.6×（graph）
- 所有配置差异（V2/HSA/FlagGems/MoE/AllReduce）零差异或平台限制

**60.6 的差距必然来自我们持有的栈与 GPUWorks 的栈之间的未验证差异**：
1. **vLLM 补丁栈版本**（我们 0.32.0+FlagOS 之后的更新补丁——GPUWorks 可能持有）
2. **gfx936 FULL graph 实现**（我们穷尽验证不可行——GPUWorks 可能有）
3. **驱动/ROCm 版本或测量口径**

## 阻塞

web（搜索+fetch）当前不可用（402余额/fetch failed）——
GPUWorks 部署细节（zstack 报告+FlagRelease 配置）无法获取。

## 结论

**审计完成**：无退化（我们的适配是净增益 0.92→5.18）。
60.6 差距的最后一环 = GPUWorks 栈细节——web 恢复后获取即可定位。
本地穷尽验证已交付（本文档+AUDIT_COMPLETE.md）。
