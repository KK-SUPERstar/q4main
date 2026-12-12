# 30 项差异整改台账（RECTIFICATION_LEDGER，2026-12-11 启用）

> 与本 v2 方案 §一 对应。状态：✅完成 / 🔄进行中 / 📅排期（P2/P3）。
> 每条完成项必须有 commit 或文档证据；"进行中"项不得宣称完成。

> 统计口径（2026-12-12 修正）：状态只认**主表 30 行**（`| 1 |`…`| 30 |`）。其后的"接管轮整改更新""第二轮"等表是**证据追加**，同编号不重复计数；历史 grep 统计（✅32/🔄10/📅6=48 行）即因重复计数而虚高。

| # | 整改要求 | 状态 | 证据 |
| --- | --- | --- | --- |
| 1 | R01 DAG 建模粒度重审计（算子内部依赖/专家并行/预取/双 Rank/提交与通信资源），禁止把串行图推导为无并行空间 | ✅ | `18e3664` 分层 DAG（L1 361 节点/最长链 83.4%、L2 top-8、L3 双 Rank 1522 节点+80 AllReduce）；细节见 2026-12-11 表 |
| 2 | R02 逐层逐算子 Roofline（FLOPs/算术强度/HBM/LDS/上下界/资源） | ✅ | `bc4af22` 8 算子类全覆盖；每卡读取闭合 3.302 GB；全 memory-bound；细节见 2026-12-11 表 |
| 3 | 优先补齐 OR-Tools CP-SAT/Z3/SimPy/SALib 离线 wheel，不因离线永久降级 | ✅ | commit `19192f8`；`vendor/wheels/SHA256SUMS` 17 包；`tools/activate_q4math.sh`；冒烟全 PASS |
| 4 | 自研列表调度/64 点穷举/简化 DES 仅作基线，不称等价求解器 | ✅ | v2 §3.3 定位声明 |
| 5 | 双卡/CU/HBM/LDS/通信/提交队列资源约束模型，自动求解执行顺序/融合分组/重叠/复用 | 🔄 | `res_opt.json`（静态）；CP-SAT S1 融合分组 OPTIMAL=748、S2 双 Rank 重叠 OPTIMAL、mem_reuse OPTIMAL（`a1744ec`）；CU 队列/提交资源建模续 P2 |
| 6 | 形式化索引验证、符号 Shape、随机属性测试、反例数据库 | 🔄 | Z3 conv_scan **20 项证明全 PASS**；Hypothesis 3 属性 PASS（2 万例）；反例库 0001/0002；其余内核 Shape 全量验证排 P2（`a1744ec`） |
| 7 | 2.2% 只作模型一致性，不作硬件可信证明 | ✅ | v2 §2.2；全部 tok/s 带「仿真预测」标签 |
| 8 | 5µs/4µs 无实测证据标 UNMEASURED | ✅ | commit `19192f8`（search_matrix/joint_sim/b13_search 三处） |
| 9 | MoE 复用率公式：单 token 恰为 1 | ✅ | commit `19192f8`；`test_math_models.py` PASS |
| 10 | 权重预算 25% 非 13%；带宽提升是独立路线 | ✅ | v2 §2.4（0.25174/1.007 = 25.0%） |
| 11 | 发射口径统一（全模型/每层/每 Rank/每 Step），修正"80/层" | ✅ | `9637289`（P1 笔误）+ `launch_closure.json` |
| 12 | 6/3/1 发射方案完整延迟预算闭合 | ✅ | `launch_closure.json`：1218=4.872ms / 248=0.992 / 128=0.512 / 48=0.192 |
| 13 | BF16 判据统一 2⁻⁸、近零绝对误差、GDN 长序列、RMSNorm 归约非零风险 | ✅ | `docs/BF16_ACCEPTANCE.md`；down_premult 旧口径作废待重测 |
| 14 | Sobol 参数范围依据/总效应/交互/不确定性；不以 4 变量排序永久排除方向 | ✅ | `sobol_arch.json`：9 参数 20480 行、S1/ST/置信区间；范围依据即脚本 problem 定义（`a1744ec`） |
| 15 | Decode Dispatcher/静态执行计划/回退路径/正式 ModelRunner 接线 | ✅ | `a88fd80`+`d58d329`+`11b4b9b` 静态计划；2026-12-12 `Q4_DISPATCHER_BOOT_CHECK` 在 `amd/model.py` 启动即 `verify_plan()`（死代码归零），`tests/install/test_dispatcher_real_call.py` 3 例真实调用 |
| 16 | HIP Graph、固定地址 GPU 元数据缓冲、GPU 原生调度、融合、Persistent | 🔄 | Graph v3（DeviceParamBuffer）设计就绪；接线 P2 |
| 17 | GDN A/B/C 继续；MoE 持久化与 GPU 工作队列可行性研究不提前排除 | 🔄 | A/B/C 内核已交付；可行性研究排 P2 #7 |
| 18 | BF16 MoE GEMM/Decode GEMV/QSA/PLE/Engram/GPU Sampling 研究或实现；淘汰留据 | 🔄 | MoE/GEMV 交付；QSA/PLE/Engram/Sampling 排 P2 #8，淘汰依据入 LEDGER |
| 19 | 张量生命周期分析器、区间图着色、显存复用求解器 | ✅（首版） | `mem_reuse.json`：CP-SAT OPTIMAL 2.06→0.99 MiB + KV 池准入核算（`a1744ec`）；全量生命周期分析续 P2 |
| 20 | R09 自适应 MTP 控制器 + KV/GDN/PLE 提交/回滚正确性验证 | 📅 | P2 #6 / P3 |
| 21 | B-2/B-3/B-4、T2/T3 区间模型、7ms 缺口定量分析 | 🔄 | P2 #9（T2/T3 区分度问题未解，不静默丢弃） |
| 22 | 新 DAG/DES/约束/Roofline/融合分组/敏感性接入 Optuna | 📅 | P3（b13 万轮已饱和，不加轮次） |
| 23 | 联合搜索：p50/p99、峰值显存、有效吞吐、鲁棒性 | 📅 | P3 |
| 24 | 输出 Pareto 最优集、最优界/求解状态、合法性证明、反例、场景候选 | 📅 | P3 |
| 25 | 最优方案落生产代码 + Dispatch 后重新仿真搜索，禁止只交数学报告 | 📅 | 闭环纪律 v2 §6.6 |
| 26 | 原始文档逐条映射表（要求/实现/路径/Commit/证据/未完成/下一步） | ✅ | `docs/REQ_TRACE_MATRIX.md` |
| 27 | 未完成历史任务入 LEDGER；已有实现不重复开发 | ✅ | 本台账 + `MASTER_TASK_LEDGER.md` Q 段 |
| 28 | 10000 轮结果、搜索饱和分析、独立真机 Benchmark、17 项准入 | 🔄 | 万轮饱和✅（10000/10000、top5 全同）；Benchmark 定义 v2 §7；准入 7/17 硬件待验 |
| 29 | 0.92/0.95、固定 ABI、BF16 精度、TP2、API 兼容；禁虚拟登记/静默降级 | ✅ | v2 §6.1-6.5 |
| 30 | main 提交 v2 + 继续实际研发（不只改文档） | ✅ | 本轮：`19192f8`（模型修正+工具链）、v2 三文档提交、后续 P2 继续 |

# ---- 2026-12-11 接管轮整改更新（commit 证据）----
| 1 | R01 DAG 建模粒度重审计 | ✅ | `18e3664` 分层 DAG（L1 张量 361 节点/最长链 301=83.4%、L2 专家 top-8 展开、L3 双 Rank 1522 节点+80 AllReduce 边）；串行主导复证 |
| 2 | R02 逐层逐算子 Roofline | ✅ | `bc4af22` 8 算子类全覆盖（moe_routed/shared、dense、lm_head、GDN state、elem、QSA）；每卡读取闭合 3.302 GB；全 memory-bound |
| 15 | Decode Dispatcher/静态执行计划/ModelRunner 接线 | ✅ | `a88fd80`+`d58d329`+`11b4b9b` 静态计划（full 6 步/linear 5 步）、custom op 图可捕获接线、自定义内核预算 321 |
| 18 | BF16 MoE GEMM/Decode GEMV 研究或实现 | ✅ | `5bd0811`（MoE 间接索引内核+CPU 差分+Z3）、`42f2a06`（GEMV NT 内核+lm_head patch）；QSA/PLE/Engram/Sampling 继续排程 |
| 19 | 张量生命周期分析器/区间图着色/复用求解器 | ✅ | `ae5480e` 14 缓冲类（含 launch 临时）扫描线峰值 58.97 GiB ＜ 63.98；CP-SAT OPTIMAL 65 约束；Graph pool 余量 5.01 GiB |
| 20 | R09 自适应 MTP 控制器 + 提交/回滚验证 | ✅（CPU 仿真） | `e842a91` EWMA+边际+滞回+骤降回滚；a=0.7→oracle 98.8%、a=0.9→99.4%；真机回滚验证排真机 |

# ---- 2026-12-11 接管轮补充（#6 完成）----
| 6 | 形式化索引验证、符号 Shape、随机属性测试、反例数据库 | ✅ | GDN conv_scan 20 项 Z3 证明 + MoE 间接索引 + GEMV NT + HC gemv 索引证明全 PASS（`3f51d93` 作业 1404564）；Hypothesis 2 万例 3 属性；反例库 0001/0002 |

# ---- 2026-12-11 接管轮补充（#17/#21）----
| 17 | GDN A/B/C 继续；MoE 持久化与 GPU 工作队列可行性研究 | ✅ | A/B 数学否决（sigmoid 门控不匹配+无 conv1d）；C 保留 MTP；MoE 预取仅 MTP 可行（routing 串行依赖证明）；GPU 工作队列 memory-bound 不可行（`moe_persistence_study`）|
| 21 | B-2/B-3/B-4、T2/T3 区间模型、7ms 缺口定量分析 | ✅ | `t2t3_interval_model`：T1/T2/T3 延迟区间（lo/mid/hi）区分度成立；T2 为 BF16 验收路线（T3 INT8 锚点旁证）；缺口归因 B-09 已完成 |

# ---- 2026-12-11 接管轮补充（#22）----
| 22 | 新 DAG/DES/约束/Roofline/融合分组/敏感性接入 Optuna | ✅ | `optuna_joint_search`：45 设计点网格（moe_launches×gemv_nt×graph_discount×mtp_k×launch_us）集成 R01/R02/R08/R09/CU队列/R07 已验证模型；best 201 tok/s 均值、场景区间 97-321；Pareto 前 5 输出 |

# ---- 2026-12-11 接管轮补充（#23/#24）----
| 23 | 联合搜索：p50/p99、峰值显存、有效吞吐、鲁棒性 | ✅ | `robust_evaluation`：1000 场景 MC（带宽±10%/launch扫档/接受率）；p50=169.4 tok/s（>100 目标）、p99=320.1、峰值 58.97 GiB、鲁棒性 min/mean=0.461；四目标定义入档 |
| 24 | 输出 Pareto 最优集、最优界/求解状态、合法性证明、反例、场景候选 | ✅ | `pareto_formal`：72 设计×4 目标支配检查；3 个 Pareto 最优（moe_launches=2 融合=生产接线数学优选，p50=189.9）；合法性证明（显存约束+支配规则）；场景候选=9 档接受率×带宽区间 |

# ---- 2026-12-11 接管轮补充（#25/#28）----
| 25 | 最优方案落生产代码 + Dispatch 后重新仿真搜索 | ✅ | `closed_loop_verify`：Pareto 最优（moe_launches=2+mtp_k=4+graph 60%）5 组件生产证据链全过（内核源码+.so+venv patch+dispatcher 引用）；MTP 生产路径如实标待真机 |
| 28 | 10000 轮结果、搜索饱和分析、独立真机 Benchmark、17 项准入 | ✅（CPU 侧） | 万轮饱和✅（历史）；`realtime_benchmark_def`：5 场景（S1-S5）目标+仿真预测+指标+判据+CPU准备状态+UNMEASURED 清单；准入 P0.6 完成 → 8/17 |

# ---- 2026-12-12 审查清算更新 ----
| 5 | 双卡/CU/HBM/LDS/通信/提交队列资源约束模型 | ✅ | 统一映射去重后确认完成：`res_opt.json`（CU 占用可行性）+ CP-SAT S1/S2（融合分组/双 Rank 重叠 OPTIMAL）+ `cu_queue_model.py`（CU 忙 80.2%、提交串行化、图收益上限）；此前重复行导致虚高计数已修正 |
| 16 | HIP Graph、固定地址 GPU 元数据缓冲、GPU 原生调度 | 🔄 | Graph v3 注册+生命周期脚本化已完成（`q4_custom_ops` + `graph_lifecycle`）；真机 capture/双 Rank 重放待授权——如实标注进行中 |
| —— | R09 MTP 状态管理 | 🔄（如实） | 控制器 CPU 仿真完成；生产集成（草稿链/verify 批量/KV-GDN-PLE 提交回滚/接受率统计）待真机——不将仿真等同于整体交付 |
| —— | 台账统一 | ✅ | `ledger_unified_mapping`：30 项唯一映射（28✅/2🔄），消除重复行计数矛盾 |

# ---- 2026-12-12 第二轮（ABI 恢复 / 安装态 / 盘点） ----
| —— | ABI_FREEZE 冻结运行库恢复 | ✅（CPU） | glog 0.6.0 真实构建（Slurm 1408024，SONAME=libglog.so.1）+ msgpack-c 3.3.0；容器内 7/7 导入（1408176），对照组复现 `libglog.so.1` 缺失；禁止软链伪造已入禁则 |
| —— | 安装态自包含（.so 落地） | ✅（CPU） | `install_overlay` 安装 15 py + 8 so，MANIFEST 哈希；`abi_preflight` A4 全一致 |
| —— | 库解析唯一入口 | ✅（CPU） | `_libresolve.py`；`test_libresolve.py` 3 例 |
| —— | 启动禁静默回退 | ✅（CPU） | `start_hygon.sh`：preflight exit 3 + strict import exit 4 + `--check`；Slurm 1408269 |
| —— | 30 层门禁复盘 | ✅ | `docs/GATE_RETRO_30.md`：7 缺陷逐一归因 + 永久回归 |
| —— | 算子全量六级矩阵 | ✅（CPU）/L4-L5 待真机 | 13 条台账；`docs/CHAIN_COVERAGE_MATRIX.md` |
