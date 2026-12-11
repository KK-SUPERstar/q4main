# 需求追踪矩阵（REQ_TRACE_MATRIX，整改第 26 条，2026-12-11）

原始文档《自主技术探索研究.md》逐条 → 当前实现 → 证据。状态四态：
**CPU 已验证 / 仿真预测 / 硬件待验证 / 未做**。

## R01-R11

| 原始要求 | 当前实现 | 源码路径 | Commit | 测试证据 | 未完成 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| R01 完整生产计算图/关键路径/资源调度 | 341 节点 340 边算子级 DAG + CPM；分层重建 P2 | acceptance/math/q4_dag.py、q4_dag.json | e2a1b0c | CPM 7.744ms、CP≤串行和 | 节点内/专家级/tile 级 + 双 Rank 资源（整改#1） | 仿真预测 |
| R02 逐算子 FLOPs/算术强度/上下界 | 全模型权重字节流 + 8 锚点 | weight_audit.py、calibrated_budget.py | — | 字节闭合 3.324e9 | 逐算子 Roofline 表（整改#2） | 仿真预测 |
| R03 专用 Decode Dispatcher/静态快路径/GPU 元数据 | Graph v2/v3（DeviceParamBuffer） | ops/gfx936/include/q4/decode_graph.hpp | a70aabe/3f7ea68 | graph_syntax_check 通过 | 正式 ModelRunner 接线、固定地址缓冲落地（整改#15/16） | 未做（接线） |
| R04 自动融合分组/张量活跃分析/融合 Kernel | hc 三合一、SwiGLU、GDN conv+scan（手工分组） | q4_hc_gemv.hip、q4_moe_bf16_grouped.hip、q4_gdn_conv_scan.hip | bf1dcab/918e197/d269fb4/17361e2 | 差分 ALL_PASS、资源审计、离线编译 rc=0 | 自动融合求解（CP-SAT）、Sampling 融合 | CPU 已验证（真机待验） |
| R05 MoE/GDN/GPU 路由及任务队列持久化 | GDN A/B/B16/C 四级 + conv_scan | q4gdn_fused_api.hip、q4_gdn_conv_scan.hip | 3f7ea68/9637289 | 占用表、T 步位一致 | MoE/GPU 工作队列持久化可行性（整改#17） | CPU 已验证 |
| R06 M=1/小M/大M 独立后端及负载均衡 | moe_grouped_bf16（M1/2/4）+ down_premult + q4_gemv_bf16 | q4_moe_bf16_grouped.hip、q4_gemv_bf16.hip | 8004f51 | 差分 ALL_PASS、乱序不变 0.0 | 生产 Dispatch 接线、真实路由分布（整改#18） | CPU 已验证 |
| R07 通信计算流水线/分块归约/合法重叠求解 | 串行模型下重叠=0；comm_overlap 参数 | joint_sim.py、bw1000.py | a70aabe | — | 通信分块、双 Rank 调度、CP-SAT 重叠求解（整改#5/17） | 未做 |
| R08 区间图着色/内存复用/状态池管理 | KV 容量计算（291,294 token）+ 0.92 预算 | acceptance/g0g9/vram_*.py | 2ec4393 段 | 准入 7/17 | 生命周期分析器+复用求解器（整改#19） | 仿真预测 |
| R09 自适应 MTP/状态回滚/净吞吐优化 | 接受率与收益模型 v1/v2 + 盈亏平衡 | mtp_model.py、mtp_model_v2.py、joint_sim.py | d418936/a70aabe | a*=20.40%（T=4.843ms） | 自适应控制器、KV/GDN/PLE 联合回滚验证（整改#20） | 仿真预测 |
| R10 p50/p99/显存/吞吐/鲁棒多目标 | 敏感度 + b13 万轮（已饱和） | b13_search.py、b13_study_v2.db | a135ef3 等 | 10000/10000，top5 全同 | 新 DAG/DES 接入 Optuna、鲁棒目标（整改#22/23/24） | 仿真预测 |
| R11 数学求解/形式化约束/自动化反例库 | 自研列表调度/64 点穷举 + 本轮补齐成熟工具 | acceptance/math/*、vendor/wheels、counterexamples/ | 19192f8 | Z3/CP-SAT/SALib/SciPy/Hypothesis 冒烟全 PASS | 求解器驱动设计（非仅分析）、反例库持续扩充 | CPU 已验证（工具链） |

## 总体架构组件

| 组件 | 当前实现 | 状态 |
| --- | --- | --- |
| Qwen4 Decode Dispatcher | 无（dispatch 只到算子级：hc_fused/gdn_fused 入口选择） | 未做，P2 |
| 静态 Decode 执行路径 | Graph Runner v2/v3 原型 | 原型，接线未做 |
| 通用回退路径 | Q4_HC_FUSED=0 / Q4_GDN_FUSED=0 | CPU 已验证 |
| GPU 原生调度（Python 循环下沉） | 设计（固定地址参数缓冲） | 未做 |
| PLE/Engram 专项（Lookup/访存/融合/缓存） | 权重分片已有；专项未做 | 未做（淘汰需留据） |
| 自动显存生命周期优化 | 容量计算，无求解器 | 未做，P2 |
| GPU 端 Sampling | 无 | 未做 |
| 全模型静态执行计划 | 无（DAG 为分析模型，非执行计划） | 未做 |

## 强制约束继承

| 约束 | 状态 |
| --- | --- |
| 0.92 初始候选 / 0.95 历史基线 | 有效（本 v2 §6.1） |
| 禁自动降显存利用率 | 有效（§6.2） |
| 禁 external_weight_memory 虚拟登记 | 有效（§6.2） |
| 固定 Apptainer + 完整 ABI（DTK 26.04 直绑） | 有效，指纹 docs/ABI_SANDBOX_FINGERPRINT.txt |
| B-2/B-3/B-4 7ms 缺口分析 | P2 #9 |
| Triton/BoltOPs 区间性能模型（T2/T3） | P2 #9（区分度问题未解，不静默丢弃） |
| 10000 轮搜索 + 饱和检查 | 已完成：10000/10000、top5 一致、搜索饱和 |
| 数学软件离线 wheel + 依赖哈希 | 完成：vendor/wheels/SHA256SUMS（17 个） |
| 自动化反例数据库 | 已建：counterexamples/（0001/0002） |
| 每项优化真机 Benchmark | 定义于 v2 §7（G0-G9），硬件待验证 |
| 全局 LEDGER 任务继承 | 完成：MASTER_TASK_LEDGER + RECTIFICATION_LEDGER |
