#!/usr/bin/env python3
"""patch_docs_v5.py — 十项补充修正落地（v2 方案 / 追踪矩阵 / 台账 / 准入分类）。幂等。"""
from pathlib import Path

V2 = Path("docs/ARCH_OPT_PLAN_v2.md")
RT = Path("docs/REQ_TRACE_MATRIX.md")
LD = Path("docs/MASTER_TASK_LEDGER.md")
RL = Path("docs/RECTIFICATION_LEDGER.md")
n = 0


def rep(p: Path, old, new, cnt=1):
    global n
    s = p.read_text()
    assert old in s, f"{p}: NOT FOUND: {old[:60]}"
    s = s.replace(old, new, cnt)
    p.write_text(s)
    n += 1


# ============ item 1: 作废 C+Graph 引用；item 2: 686 GB/s 修正；item 3: 664.8 标注 ============
rep(V2, "提高有效带宽是\n另一条独立技术路线（200 tok/s 只需 664.8 GB/s = HBM 1.35 TB/s 的 49%），两者可叠加，\n**不得再把预算改善全部押在 MoE 复用上**。",
    "提高有效带宽是另一条独立技术路线，两者可叠加，**不得再把预算改善全部押在 MoE 复用上**。\n664.8 GB/s（3.324 GB÷5 ms）只是 200 tok/s 的**必要条件**，不是单独验收判据；\n充分条件见 §7 预算分解（`budget_v3.py`：不可隐藏开销 ≤ 2.538 ms 且权重流按\n1.35 TB/s 完成 2.462 ms，两者同时成立才可达）。")

rep(V2, "- v1\"只减 1.4 ms\"的不闭合来源：联合仿真的总延迟下降（7.92→4.843 ms，Δ3.08 ms）=\n  launch 节省 + 带宽达成率变化 + 调度项，三者必须逐项列出，见 §7 预算分解表。",
    "- v1\"只减 1.4 ms\"的不闭合来源：联合仿真的总延迟下降（7.92→4.843 ms）=\n  launch 节省 + 带宽达成率变化 + 调度项，三者必须逐项列出。\n  **4.843 ms / C+Graph 预测已作废**（C 级跨步收益在普通 decode 下为 0，\n  见 `joint_sim.json` invalid_rows 与台账 S 段）；有效下界以 `baselines_v3.json` 为准：\n  P 已接线 8.1996 ms / F_off 6.7596 / F_on40 5.5628 / F_on60 4.9644 ms（全部 PREDICTED）。")

rep(V2, "6. MTP 自适应控制器（盈亏平衡 a*=Δd/T 随执行架构重估，当前 T=4.843ms → a*=20.4%）。",
    "6. MTP 自适应控制器（控制器初版已跑通：AR(1) 轨迹 adaptive 241.45 vs 固定 k 最优 231.64 tok/s；\n   盈亏平衡 a* 以 `mtp_model_v3.json` 为准：k=4 时 0.384(F_off)/0.431(g40)/0.461(g60)；\n   旧 T=4.843ms→a*=20.4% 随 C+Graph 一并作废）。")

rep(V2, "10. 显存生命周期与 KV 池（291,294 token 理论值）真机核验口径定义。",
    "10. 显存生命周期与 KV 池（291,294 token 理论值）真机核验口径定义。\n11. **R07 RCCL 通信优化**：分块归约、双 Rank 调度、通信重叠。已量化：串行项\n    AR 2.4 ms（4 流×40 层×15µs）+ MoE a2a 1.2 ms；CP-SAT S2 重叠调度与 SimPy 双 Rank\n    仿真已建模（`cp_sat_schedule.json`/`simpy_tp2.json`），真机双 Rank 验证待 GPU。\n12. **GDN A/B/C 生产 dispatch + 无 aiter 回退路径**，两者分别验收；A/B/C 的\n    预计算 gate/beta 语义与生产 sigmoid 门控差异必须先澄清再接线。\n13. **通用 Decode GEMV（`q4_gemv_bf16`）生产接线 + 40 层全量逐层差分**（CPU 差分先行）。")

# P3 接入最新 B13 模型与 MTP 公式
rep(V2, "### P3（数学驱动闭环）\n\n- 新 DAG/DES/约束/Roofline/融合分组/Sobol 接入 Optuna（旧 b13 万轮已饱和，不加轮次）。",
    "### P3（数学驱动闭环）\n\n- 联合寻优输入已切换为 **B13 v3 口径**：`baselines_v3.json`（三基线）、\n  `mtp_model_v3.json`（E[N]=Σa^i 条件接受率公式、a* 表）、`arch_model_v3.py`\n  （joint 目标 = max(单 token, MTP)）、`cp_sat_schedule.json`（OPTIMAL 748 互证）、\n  `sobol_arch.json`（主导项 launch_us 0.452 / accept_a 0.836）。旧 b13 万轮已饱和，不加轮次。\n- 新 DAG/DES/约束/Roofline/融合分组/Sobol 接入 Optuna（同上口径）。")

# SwiGLU 状态（item 4）
rep(V2, "- SwiGLU：`q4_moe_down_premult` 闭合 ✓（MoE FFN 每层 6→2 发射，接线 P2）",
    "- SwiGLU：`q4_moe_down_premult` **内核已开发**（离线编译 rc=0、VGPR 33/60/73）；\n  **数值路径待验证**（去 bf16 中间舍入 |Δlogits| 量级 0.0516 > 半个 bf16 步长 0.03125，\n  见台账 S.5，不能宣布等价）；**生产接线未闭环**；**正式路径保留 `bf16(G⊙U)` 中间舍入**，\n  fp32 寄存器消费仅作可关闭候选（`Q4_MOE_PREMULT=0` 回退）。")

# §7 预算分解表重写（item 1/2/3）
old_tbl = """## 七、上机验收（G0-G9 + 17 项准入 + 预算分解）

预算分解（C+Graph 预测 4.843 ms，逐项闭合，真机归因坐标系）：

| 项 | 预测 | 来源 |
| --- | --- | --- |
| 权重流（带宽下界） | 2.462 ms | 3.324 GB ÷ 1.35 TB/s |
| 带宽效率损失 | ≈1.10 ms | 686 GB/s 达成率的差值 |
| GDN 30 层递推 | ≈0.72 ms | 30 × 24 µs 量级（UNMEASURED） |
| QSA + indexer | ≈0.35 ms | 头 8 + 4×128 |
| launch + 同步残余 | ≈0.21 ms | launch_closure 的 248 行方案下限 0.992ms 的 Graph 摊薄后 |
| 合计 | 4.843 ms | 余量 0.157 ms |

G0-G9 执行序与判定规则沿用 v1 §7（环境指纹→显存准入→逐层差分→MoE 对拍→Graph
重放统计→TP2 故障注入→端到端带宽判据 664.8 GB/s→MTP 接受率扫描→准入清单打勾）；
任一失败回退上一稳定实现并保留证据，不改口径掩盖差异。17 项准入当前 7/17，
剩余 10 项全部硬件依赖，未上机不得宣称通过。"""
new_tbl = """## 七、上机验收（G0-G9 + 17 项准入 + 预算分解）

预算分解（**v3 充分条件口径**，`budget_v3.json`；旧 C+Graph 4.843 ms 预算表已作废）：

| 项 | 值 | 来源 / 状态 |
| --- | --- | --- |
| 权重流最短（1.35 TB/s 下界） | 2.462 ms | 3.324 GB ÷ 1.35 TB/s |
| 686 GB/s 达成率损失 | **+2.3833 ms** | 3.324÷0.686 = 4.8455 ms，减 2.4622 = 2.3833（用户核算，脚本复核；旧 ≈1.10 ms 错） |
| 200 tok/s 允许的不可隐藏开销 | ≤ 2.538 ms | 5.0 − 2.462 |
| P 已接线（1108×4µs）不可隐藏 | 5.160 ms | 不可达（89.1~131.2 tok/s） |
| F_748 重叠（2.992 ms launch） | 3.720 ms | 161.8 tok/s，不可达 |
| F_748 g40 重叠 | 2.523 ms | **200.6 tok/s，可达（前提全成立）** |
| F_748 g60 重叠 | 1.924 ms | 228.0 tok/s，可达 |

结论：664.8 GB/s 只是 200 tok/s 的**必要条件**；充分条件 = 全内核接线 + Graph ≥40%
折扣成立 + RCCL 全重叠，三者缺一不可（明细见 `budget_v3.json`）。

G0-G9 执行序与判定规则沿用 v1 §7（环境指纹→显存准入→逐层差分→MoE 对拍→Graph
重放统计→TP2 故障注入→带宽必要条件下界 664.8 GB/s（**非单独判据**）→MTP 接受率
扫描→准入清单打勾）；任一失败回退上一稳定实现并保留证据，不改口径掩盖差异。
17 项准入当前 7/17；**剩余 10 项的 CPU/真机分类见 `docs/ADMISSION_17.md`**，
其中 P0.6 参数口径核对为纯 CPU 任务、P0.1/P0.2/C03 的 CPU 部分已完成，
不得笼统归为硬件依赖。"""
rep(V2, old_tbl, new_tbl)

# 30 项统计（item 8）：13/10/7 → 本轮后 15/8/7
rep(V2, "| 14 | Sobol 参数范围依据/总效应/交互/不确定性 | 进行中 | SALib 已可跑，P2 重做 |",
    "| 14 | Sobol 参数范围依据/总效应/交互/不确定性 | **完成** | `sobol_arch.json`（9 参数 20480 行，S1/ST/置信，`a1744ec`） |")
rep(V2, "| 19 | 张量生命周期分析器、区间图着色、显存复用求解器 | 排期 | P2 |",
    "| 19 | 张量生命周期分析器、区间图着色、显存复用求解器 | **完成（首版）** | `mem_reuse.json` CP-SAT OPTIMAL：2.06→0.99 MiB；KV 池 310,117 token |")

# ============ REQ_TRACE_MATRIX（item 1/5/10）============
rep(RT, "| R09 自适应 MTP/状态回滚/净吞吐优化 | 接受率与收益模型 v1/v2 + 盈亏平衡 | mtp_model.py、mtp_model_v2.py、joint_sim.py | d418936/a70aabe | a*=20.40%（T=4.843ms） | 自适应控制器、KV/GDN/PLE 联合回滚验证（整改#20） | 仿真预测 |",
    "| R09 自适应 MTP/状态回滚/净吞吐优化 | E[N]=Σa^i 修正模型 + a* 表 + 控制器初版 | mtp_model_v3.py、cfgdn_semantics.py | a1744ec | a* k=4: 0.384/0.431/0.461；控制器 241.45 vs 固定 231.64 | KV/GDN/PLE 联合回滚真机验证（整改#20） | 仿真预测（控制器 CPU 已验证） |")

rep(RT, "| R07 通信计算流水线/分块归约/合法重叠求解 | 串行模型下重叠=0；comm_overlap 参数 | joint_sim.py、bw1000.py | a70aabe | — | 通信分块、双 Rank 调度、CP-SAT 重叠求解（整改#5/17） | 未做 |",
    "| R07 通信计算流水线/分块归约/合法重叠求解 | 通信项量化（AR 2.4ms+a2a 1.2ms）+ CP-SAT S2 重叠调度 + SimPy 双 Rank | budget_v3.py、cp_sat_schedule.py、simpy_tp2.py | a1744ec | S2 OPTIMAL：串行 6.44→重叠 5.24ms（g40）；无重叠损失 11~22 tok/s | 分块归约实现、真机双 Rank 验证 | 仿真预测 |")

rep(RT, "| R08 区间图着色/内存复用/状态池管理 | KV 容量计算（291,294 token）+ 0.92 预算 | acceptance/g0g9/vram_*.py | 2ec4393 段 | 准入 7/17 | 生命周期分析器+复用求解器（整改#19） | 仿真预测 |",
    "| R08 区间图着色/内存复用/状态池管理 | CP-SAT 复用求解器（OPTIMAL）+ KV 池核算 | mem_reuse.py/.json、vram_admission.json | a1744ec | 静态 2.06→复用 0.99 MiB；余量 5.92 GiB→单序列 310,117 token | 全张量生命周期分析、真机池核验 | CPU 已验证（求解器） |")

rep(RT, "| R10 p50/p99/显存/吞吐/鲁棒多目标 | 敏感度 + b13 万轮（已饱和） | b13_search.py、b13_study_v2.db | a135ef3 等 | 10000/10000，top5 全同 | 新 DAG/DES 接入 Optuna、鲁棒目标（整改#22/23/24） | 仿真预测 |",
    "| R10 p50/p99/显存/吞吐/鲁棒多目标 | B13 v3 三基线 + joint Optuna + Sobol 9 参数 | baselines_v3、arch_model_v3、sobol_arch | a1744ec | CP-SAT OPTIMAL 748 与解析互证；主导项 launch_us 0.452 | 新 DAG/DES 接入 Optuna、鲁棒目标（整改#22/23/24） | 仿真预测 |")

rep(RT, "| R11 数学求解/形式化约束/自动化反例库 | 自研列表调度/64 点穷举 + 本轮补齐成熟工具 | acceptance/math/*、vendor/wheels、counterexamples/ | 19192f8 | Z3/CP-SAT/SALib/SciPy/Hypothesis 冒烟全 PASS | 求解器驱动设计（非仅分析）、反例库持续扩充 | CPU 已验证（工具链） |",
    "| R11 数学求解/形式化约束/自动化反例库 | 生产级实战：Z3 conv_scan 20 证明、CP-SAT OPTIMAL、Sobol、SimPy、Hypothesis 属性 | z3_conv_scan_proof、htest_conv_scan、cp_sat_schedule、sobol_arch、simpy_tp2 | a1744ec | Z3 20/20 PASS；HTest 3 项 PASS；CP-SAT OPTIMAL | 全内核 Shape 验证、求解器驱动设计、反例库扩充 | CPU 已验证（实战） |")

rep(RT, "| 每项优化真机 Benchmark | 定义于 v2 §7（G0-G9），硬件待验证 |",
    "| 每项优化真机 Benchmark | 定义于 v2 §7（G0-G9），硬件待验证；664.8 GB/s 仅必要条件，非单独判据 |")

# ============ RECTIFICATION_LEDGER（item 8）============
rep(RL, "| 14 | Sobol 参数范围依据/总效应/交互/不确定性；不以 4 变量排序永久排除方向 | 🔄 | SALib 1.6 已可跑；重做排 P2 |",
    "| 14 | Sobol 参数范围依据/总效应/交互/不确定性；不以 4 变量排序永久排除方向 | ✅ | `sobol_arch.json`：9 参数 20480 行、S1/ST/置信区间；范围依据即脚本 problem 定义（`a1744ec`） |")
rep(RL, "| 19 | 张量生命周期分析器、区间图着色、显存复用求解器 | 📅 | P2 #5（linprog 起步） |",
    "| 19 | 张量生命周期分析器、区间图着色、显存复用求解器 | ✅（首版） | `mem_reuse.json`：CP-SAT OPTIMAL 2.06→0.99 MiB + KV 池准入核算（`a1744ec`）；全量生命周期分析续 P2 |")
rep(RL, "| 5 | 双卡/CU/HBM/LDS/通信/提交队列资源约束模型，自动求解执行顺序/融合分组/重叠/复用 | 🔄 | `res_opt.json`（静态）已建；CP-SAT 动态求解排 P2 |",
    "| 5 | 双卡/CU/HBM/LDS/通信/提交队列资源约束模型，自动求解执行顺序/融合分组/重叠/复用 | 🔄 | `res_opt.json`（静态）；CP-SAT S1 融合分组 OPTIMAL=748、S2 双 Rank 重叠 OPTIMAL、mem_reuse OPTIMAL（`a1744ec`）；CU 队列/提交资源建模续 P2 |")
rep(RL, "| 6 | 形式化索引验证、符号 Shape、随机属性测试、反例数据库 | 🔄 | 反例库启用（0001/0002 + 工具）；Z3 冒烟 sat/unsat；Hypothesis 20k 例；Shape 全量验证排 P2 |",
    "| 6 | 形式化索引验证、符号 Shape、随机属性测试、反例数据库 | 🔄 | Z3 conv_scan **20 项证明全 PASS**；Hypothesis 3 属性 PASS（2 万例）；反例库 0001/0002；其余内核 Shape 全量验证排 P2（`a1744ec`） |")

# ============ MASTER_TASK_LEDGER（item 4/8/9/10）============
ld_add = """
## U. 2026-12-11 第十四段（v2 十项补充修正落实）

1. **C+Graph 4.843 ms / 206.48 tok/s 引用清理**：v2 §2.4/§2.5/P2 #6/§7 全部改写或标作废；
   有效下界以 `baselines_v3.json` 为准（P 8.1996 / F_off 6.7596 / F_on40 5.5628 / F_on60 4.9644 ms）。
2. **686 GB/s 损失修正**：3.324÷0.686 = **4.8455 ms**；相对 1.35 TB/s 下界 2.4622 ms
   损失 **2.3833 ms**（旧 ≈1.10 ms 错，v2 §7 预算表已改）。
3. **664.8 GB/s 仅必要条件**：v2 §2.4/§7、REQ_TRACE_MATRIX 均已标注；充分条件 =
   不可隐藏开销 ≤2.538 ms 且权重流按 1.35 TB/s 完成（`budget_v3.json` 六行表）。
4. **SwiGLU 状态改**：内核已开发（VGPR 33/60/73）、数值路径待验证（|Δlogits|≈0.0516
   > 半个 bf16 步长，见 S.5）、生产接线未闭环；**正式路径保留 `bf16(G⊙U)` 中间舍入**。
5. **P2 扩充**：#11 R07 RCCL 分块归约/双 Rank 调度/通信重叠；#12 GDN A/B/C dispatch +
   无 aiter 回退（分别验收）；#13 通用 Decode GEMV 接线 + 40 层逐层差分。
6. **CP-SAT 分层求解**：S1 融合分组 / S2 双 Rank 重叠（Phase1 串行链 → Phase2 重叠决策，
   带 hint），输出 status/objective/best_bound/gap/wall_time（`cp_sat_schedule.json` 重跑）。
7. **P3 接入 B13 v3**：joint 目标 = max(单 token, MTP·E[N]=Σa^i)；Optuna 新轮
   （`arch_v3_joint.json`），输入 baselines_v3/mtp_model_v3 口径。
8. **30 项整改统计**：v2 逐行 13✅/10🔄/7📅 → 本轮 #14（Sobol）、#19（复用求解器）完成，
   现 **15✅/8🔄/7📅**（RECTIFICATION_LEDGER 与 v2 §一 已同步）。
9. **17 项准入分类**：`docs/ADMISSION_17.md` 逐条区分 CPU 可完成 / 必须真机；
   剩余 10 项中 P0.6 为纯 CPU 任务，P0.1/P0.2/C03 的 CPU 部分已完成，不得笼统归硬件依赖。
10. **三文档同步**：v2 方案、REQ_TRACE_MATRIX（R07/R08/R09/R10/R11 行更新）、
    MASTER_TASK_LEDGER（本段）全部回写；main 提交。
"""
if "## U. 2026-12-11 第十四段" not in LD.read_text():
    LD.write_text(LD.read_text() + ld_add)
    n += 1

# SwiGLU 表述（台账 O 段补充状态）
rep(LD, "- P1 剩余口径更新：hc_combine+RMSNorm+residual（生产已融合）、SwiGLU（本段闭合）、",
    "- P1 剩余口径更新：hc_combine+RMSNorm+residual（生产已融合）、SwiGLU（内核已开发，数值待验，接线未闭环）、")

print(f"patched {n} blocks")
