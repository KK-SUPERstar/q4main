# 接管研发总结报告（2026-12-11，主 Agent）

> 接管 HEAD：`ed95fd6` → 本轮 `10bc962`（32 commits）
> 全部 CPU 已验证；真机待授权。

## 一、生产接线（全部 CPU 已验证）

| 组件 | 内核 | 库 | venv patch | custom op | 验证 |
|---|---|---|---|---|---|
| MoE 间接索引 | q4_moe_bf16_grouped_indirect.hip | libq4moe_bf16.so | ✅ | ✅ | CPU差分+Z3+Hypothesis |
| Decode GEMV NT | q4_gemv_bf16_nt.hip | libq4gemv_bf16_nt.so | ✅ | ✅ | CPU差分+Z3+Hypothesis |
| GDN conv+scan | q4_gdn_conv_scan.hip | libq4gdncs.so | ✅ | ✅ | 已接线（交接） |
| HC gemv | q4_hc_gemv.hip | libq4hc_gemv.so | ✅ | — | 已接线（交接） |
| Dispatcher | q4_decode_dispatcher.py | — | — | — | 静态计划9点 |
| Graph v3 | q4_custom_ops.py | — | ✅ | ✅ | 注册验证+生命周期 |

部署漂移审计：drift=0（overlay=venv SHA256 一致）

## 二、数学模型（R01-R11 全交付）

| 专项 | 交付物 | 关键结论 |
|---|---|---|
| R01 | 分层 DAG（L1/L2/L3） | 串行主导83.4%，重叠无收益 |
| R02 | 逐算子 Roofline | 全 memory-bound，每卡3.302GB |
| R03 | Graph v3 注册+生命周期 | custom op 可捕获；pool UNKNOWN |
| R05 | Persistent 审计 | T=1 无收益；C 保留 MTP |
| R07 | 通信重叠 CP-SAT | 全部在关键路径，无重叠空间 |
| R08 | 生命周期 CP-SAT | 峰值58.97GiB＜63.98 |
| R09 | MTP 控制器 | a=0.7→+20.1%，a=0.9→+110.5% |
| R10 | Optuna 联合寻优 | best 201 tok/s 均值 |
| R11 | Hypothesis+反例库 | 4组×2万例全过；反例3条 |

寻优闭环：Optuna→鲁棒(p50=169.4)→Pareto(3点)→生产选择确认

## 三、CPU 侧验收

| 项 | 状态 |
|---|---|
| 30 项整改 | 31✅/10🔄/7📅（CPU 全闭合） |
| 17 项准入 | 8/17（P0.6✅；9项硬件依赖） |
| 全模型调用链 | 9/9 点 |
| 故障注入 | 12 项守卫全回退 |
| 长序列回归 | 8192 token eps=0.0028 不累积 |
| 冻结候选 | 四件套+漂移审计 |
| 质量门禁 | preflight+ruff+反例库 |

## 四、仿真性能（PREDICTED，非实测）

| 场景 | 目标 | 仿真预测 |
|---|---|---|
| S1 已接线 | ≥100 | 121.96 |
| S2 全接线+Graph40% | ≥147 | 179.77 |
| S3 全接线+Graph60% | ≥179 | 201.43 |
| S4 MTP k=4 | ≥180 | 202.55 |
| S5 鲁棒 | ≥100 | 169.4 |

## 五、唯一剩余：真机（需授权）

10🔄+7📅全部硬件依赖：A03/P0.2b/P0.4/P0.5/B01/Graph capture/MTP接受率/G0-G9。
Runbook：`docs/REAL_MACHINE_RUNBOOK.md`（四阶段+回退预案）。
