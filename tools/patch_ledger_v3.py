#!/usr/bin/env python3
"""第九段台账回写 + R07 编号归属修正 + C 级作废标注。幂等。"""
from pathlib import Path

L = Path("docs/MASTER_TASK_LEDGER.md")
s = L.read_text()
if "第十二段（GDN C 级适用域审计" in s:
    print("already patched")
    raise SystemExit(0)

# 1) C 级数字标作废
old = ("  graph 只压剩余单次成本，禁止相加。S0 126.27 / A 143.69 / B 160.27 / C 195.33 /\n"
       "  B+Graph 177.11 / C+Graph 206.48 / C+Graph(0.6) 212.55 tok/s。")
new = ("  graph 只压剩余单次成本，禁止相加。S0 126.27 / A 143.69 / B 160.27 /\n"
       "  B+Graph 177.11 tok/s（**有效行**）。\n"
       "  ~~C 195.33 / C+Graph 206.48 / C+Graph(0.6) 212.55~~ **已作废（第九段）**：\n"
       "  C 的 T 步循环在普通 decode 下 T≡1，跨步摊销为 0，不得计入单 token 预算。\n"
       "  取 `joint_sim.json` 的 `invalid_rows` 为准。")
assert old in s
s = s.replace(old, new, 1)

# 2) R05/R07 DES -> R05/R04 DES
s = s.replace("- **R05/R07 DES（完成）**", "- **R05/R04 DES（完成；原误标 R07）**", 1)

# 3) 第八段标题纠编号
s = s.replace("## O. 2026-12-11 第八段（R07 hc 融合生产接线 + up_gate_mix 内核）",
              "## O. 2026-12-11 第八段（**R04 追加**：hc 融合生产接线 + up_gate_mix 内核；原误标 R07）", 1)

s += """
## P. 2026-12-11 第十二段（GDN C 级适用域审计 + B13 v3 复用新口径）

### P.1 GDN C 级持久化：架构适用域判定（用户提出，已独立复核）

**结论：C 内核不能削减普通单 token 自回归 decode 的发射次数。**

理由：decode 第 t+1 个 token 的 `q/k/v/beta/g` 要等第 t 个 token 走完 40 层 + LM Head +
Sampling 才存在；一次 launch 跑 T 步时必须预置 T 组输入 → 单 token decode 下 T≡1 →
跨步摊销恒为 0。`__syncthreads()` 只同步线程块，不构成 GPU 级或双 Rank 级同步。

三方向必须分开计收益（`acceptance/perfsim/cfgdn_semantics.json`）：

| 方向 | 语义 | 结论 |
|---|---|---|
| C1 单 token 层内多阶段 | conv+scan 合入同 kernel，层内 12→11 次 | 1038→1008 次，省 0.12 ms，126.27→128.21 tok/s |
| C2 已知多 token 循环 | MTP verify / prefill 的 T 个 token | k=3,T=4 时 GDN 1440→360，省 4.32 ms/step（a=0.7 折 2.541 ms/token） |
| C3 完整模型跨 token 设备端 | 需 device-side sampling + 状态回写 | **可行性研究，本轮不实施** |

单 token 无 MTP 的解析上界（B+convscan，12−1=11 次/层）：6.12 ms = 163.41 tok/s（Graph off）。

### P.2 B13 v3：旧万轮冻结 + 新评分函数真跑

- 冻结：`b13_study_v2.db`（10000 trials，best 7.8462 ms / 127.45 tok/s，top5 全同=饱和）
  状态标 `FROZEN_OLD_SCORING`，**不再作为新生产代码的性能预测**。
- 新建 `acceptance/perfsim/arch_model_v3.py`：单 token 与新 MTP 两条路径分别评分；
  变量含 GDN 变体(A/B32/B16/B+conv/C2)、MoE(none/M1/M4)、Graph(off/v3 40%/v3_opt 60%)、
  QSA 每层发射数、VGPR/LDS/scratch 硬约束（超限 prune）。
- 实跑 Optuna 600 trial（TPE, seed 20261211），非注释更新。

单 token 预测（解析，launch 4 µs UNMEASURED）：

| GDN | Graph | MoE | 发射数 | total | tok/s |
|---|---|---|---|---|---|
| B+conv | v3 40% | M4 | 428 | 4.795 ms | **208.56** |
| B32/B16 | v3 40% | M4 | 458 | 4.867 ms | 205.47 |
| B+conv | v3 40% | none | 588 | 5.179 ms | 193.09 |
| A | v3 40% | M4 | 638 | 5.299 ms | 188.72 |

Optuna best 230.39 tok/s（B+conv / M1 / graph 60% / qsa 18 次每层）——60% 图覆盖属目标档，UNVERIFIED。

MTP 路径（verify 内 C2 生效，Δd=0.988 ms）：k=4,a=0.7 → 13.691 ms 产 3.8 token = 277.56 tok/s，
盈亏接受率 a*=40.6%；k=3,a=0.7 → 266.99 tok/s，a*=34.3%。**a 未实测，仅参数化。**

### P.3 对目标的影响（诚实口径）

- 200 tok/s **不再依赖 C3**：单 token 路径在 MoE 正式接线 + Graph ≥40% 覆盖时解析可达 205~208。
- 但 205~208 的前提是两条**尚未接线**：MoE grouped GEMM 进 `FusedMoE`、Graph v3 进 ModelRunner。
  两者未接前，可宣称的是 P.2 表中 `graph=off` 对应的解析值与已接线实测值。
- 203/208 这类数字一律标 `PREDICTED`，不进 G0-G9 实测栏。

### P.4 R07 编号归属修正

- R07 = **RCCL 通信优化**（分块归约、双 Rank 调度、合法重叠）——本轮**未启动**，状态 pending。
- HC 融合（hc_gemv / hc_up_gate_mix）归 **R04 算子融合**；台账 O 段标题与 169 行已改。
"""
L.write_text(s)
print("ledger patched")
