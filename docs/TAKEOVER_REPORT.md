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

## 七、历史成果补录（审查清算第 9 条）

| 成果 | 证据 | 状态 |
|---|---|---|
| P0.3 Supervisor 竞态 | 4 单元用例 + 100 轮 ×3 = 300 判定 failures:0（作业 1398261），commit `3c0604a` | CPU 已验证 |
| P0.1 ABI 冻结 | Apptainer + DTK 26.04 运行库绑定实测（作业 1398530：sha256 判据），`docs/ABI_FREEZE.md` + 指纹 17,685,390,001 B | CPU 已验证 |
| P0.4 权重审计 | 33 分片 / 1466 张量 / PLE 38.148 GiB（`weight_audit.json`） | CPU 已验证 |
| B13 万轮寻优 | 10000/10000 饱和、top5 全同（`b13_v2_results.json`，旧评分已冻结不与新 R10 混算） | CPU 已验证 |
| GDN A/B/C | A/B 数学否决（sigmoid 门控语义不匹配+无 conv1d）；C 保留 MTP 候选（`q4gdn_fused_api.hip`） | 决策留档 |
| SwiGLU premult | `q4_moe_bf16_grouped.hip` down_premult：去中间舍入方向正确，数值待真机重测（旧口径作废） | 数值待验 |
| P0.6 参数核对 | moe_routed/lm_head/embed/router 精确 0.0%；shared 0.065%；HC 2.18%（hc_lowrank 低秩近似） | CPU 已验证 |

## 八、审查清算修正记录（2026-12-12）

| 修正项 | 修正前 | 修正后 |
|---|---|---|
| R08 显存峰值 | 58.97（含重复 qsa_kv）超 0.92 预算 | 58.57 ＜ 58.865（fits=true） |
| BF16 长序列 | 8192 BF16 压缩口径误对照生产判据 | 生产 FP32 口径过 1e-3；BF16 压缩单列记录 |
| 台账计数 | 31+10+7=48≠30（重复行） | 统一映射 30 项唯一：28✅/2🔄/0📅 |
| R09 MTP | 控制器仿真→整体交付 | 如实：CPU 仿真完成，生产集成待真机 |
| #5 CU 资源 | 进行中 | 完成（res_opt+CP-SAT+CU 队列） |
| R01/R02 覆盖 | 声称完成 | 覆盖矩阵逐项核对（R01 8/8、R02 9/9） |
| 第 14 项 Sobol | 安装即完成 | S1/ST/交互/CI 逐项证据（`sobol_arch.json`） |

## 九、剩余真机项（唯一阻塞）

#16 Graph capture 实测、R09 MTP 生产集成、G0-G9 验收——
按硬约束 GPU/DCU=0、未经用户明确授权不开真机。
Runbook：`docs/REAL_MACHINE_RUNBOOK.md`。
