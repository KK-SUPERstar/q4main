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
| R07 通信计算流水线/分块归约/合法重叠求解 | 通信项量化（AR 2.4ms+a2a 1.2ms）+ CP-SAT S2 重叠调度 + SimPy 双 Rank | budget_v3.py、cp_sat_schedule.py、simpy_tp2.py | a1744ec | S2 分层求解 OPTIMAL：串行 7.04/5.84→重叠 6.44/5.24ms（F_748/g40）；无重叠损失 11~22 tok/s | 分块归约实现、真机双 Rank 验证 | 仿真预测 |
| R08 区间图着色/内存复用/状态池管理 | CP-SAT 复用求解器（OPTIMAL）+ KV 池核算 | mem_reuse.py/.json、vram_admission.json | a1744ec | 静态 2.06→复用 0.99 MiB；余量 5.92 GiB→单序列 310,117 token | 全张量生命周期分析、真机池核验 | CPU 已验证（求解器） |
| R09 自适应 MTP/状态回滚/净吞吐优化 | E[N]=Σa^i 修正模型 + a* 表 + 控制器初版 | mtp_model_v3.py、cfgdn_semantics.py | a1744ec | a* k=4: 0.384/0.431/0.461；控制器 241.45 vs 固定 231.64 | KV/GDN/PLE 联合回滚真机验证（整改#20） | 仿真预测（控制器 CPU 已验证） |
| R10 p50/p99/显存/吞吐/鲁棒多目标 | B13 v3 三基线 + joint Optuna + Sobol 9 参数 | baselines_v3、arch_model_v3、sobol_arch | a1744ec | CP-SAT OPTIMAL 748 与解析互证；主导项 launch_us 0.452 | 新 DAG/DES 接入 Optuna、鲁棒目标（整改#22/23/24） | 仿真预测 |
| R11 数学求解/形式化约束/自动化反例库 | 生产级实战：Z3 conv_scan 20 证明、CP-SAT OPTIMAL、Sobol、SimPy、Hypothesis 属性 | z3_conv_scan_proof、htest_conv_scan、cp_sat_schedule、sobol_arch、simpy_tp2 | a1744ec | Z3 20/20 PASS；HTest 3 项 PASS；CP-SAT OPTIMAL | 全内核 Shape 验证、求解器驱动设计、反例库扩充 | CPU 已验证（实战） |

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

## 2026-12-12 第二轮（ABI 恢复 + 安装态整改）

| 要求 | 当前实现 | 证据 | 状态 |
| --- | --- | --- | --- |
| 恢复 ABI_FREEZE 冻结运行库（禁伪造 SONAME） | glog v0.6.0 源码构建 `libs/glog1/lib64/libglog.so.1`（SONAME 由上游写入）；msgpack-c 3.3.0 补齐 `libmsgpackc.so.2` | Slurm 1408024 构建；1408176 容器内 7/7 导入 OK；抽掉 glog 对照组精确复现缺失 | CPU 已验证 |
| 安装态自包含 | `install_overlay` 同时安装 15 个 `.py` + 8 个 `.so` 到 `amd/lib/`，MANIFEST 记哈希 | `--check` 23/23 SAME；`abi_preflight` A4 哈希一致 | CPU 已验证 |
| 库解析唯一入口 | `amd/ops/_libresolve.py`（ENV→INSTALLED→REPO→CWD，来源可取证） | `tests/install/test_libresolve.py` 3 例 | CPU 已验证 |
| 启动禁止静默回退 | `start_hygon.sh` 强制 `abi_preflight`（exit 3）+ 严格导入（exit 4）+ `--check` 模式 | Slurm 1408269 自检作业 | CPU 已验证 |
| MoE 双路径接线 | `Q4_MOE_MONO_DISPATCH`（apply_monolithic）+ `Q4_MOE_SHARED_COMPAT`（forward_native） | `test_monolithic.py` 7 例；install_state 死代码 0 | CPU 已验证（真机待验） |
| 全量算子台账 | 13 条：4 ACTIVE 内核 + 4 Python + 1 UNWIRED + 3 SUPERSEDED + 1 ARCH_LEGACY | `docs/CHAIN_COVERAGE_MATRIX.md`、`tools/audit/op_registry.py` | CPU 已验证 |
| 门禁缺陷复盘 | 7 类真机缺陷 → 遗漏门禁 → 永久回归 | `docs/GATE_RETRO_30.md` | 已完成 |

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
| 每项优化真机 Benchmark | 定义于 v2 §7（G0-G9），硬件待验证；664.8 GB/s 仅必要条件，非单独判据 |
| 全局 LEDGER 任务继承 | 完成：MASTER_TASK_LEDGER + RECTIFICATION_LEDGER |
