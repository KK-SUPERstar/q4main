# HANDOVER_MASTER.md — Qwen4-35B-A3B gfx936 研发唯一交接入口

> 交接时间：2026-12-11　交接 HEAD：见 §9（提交后回填）
> 定位：下一位主 Agent 的**首要阅读入口**。本文件只做索引、规范与真实状态汇总，
> 详细内容一律指向既有文档，不与任何台账冲突；数字以 §9 交接清单的实测复算为准。

---

## 1. 阅读顺序（强制）

1. 本文件（规范 + 状态 + 首批任务）。
2. `AGENTS.md` —— 全局研发总纲（三阶段、硬约束、四态口径、台账规则），长期有效。
3. `docs/MASTER_TASK_LEDGER.md` —— **唯一台账**（A/P0/B/C/D 区 + E..U 段历史决策与作废记录）。
4. `docs/ARCH_OPT_PLAN_v2.md` —— 现行方案（v2，§7 为 v3 充分条件预算口径）。
5. `docs/REQ_TRACE_MATRIX.md` —— 原始要求→实现追踪矩阵。
6. `docs/RECTIFICATION_LEDGER.md` —— 30 项差异整改（当前逐行核对 15✅/9🔄/6📅）。
7. `docs/ADMISSION_17.md` —— 17 项准入逐条 CPU/真机分类。
8. `docs/ABI_FREEZE.md` + `docs/ABI_SANDBOX_FINGERPRINT.txt` —— 环境 ABI。
9. `docs/KERNEL_MAPPING.md` —— 27 项 HSACO / C++ 内核映射与占用。
10. `docs/BF16_ACCEPTANCE.md` —— BF16 数值判据。
11. `docs/HANDOVER_INSTRUCTION_20261211.md` —— 本次交接指令原文（用户要求归档）。
12. `docs/HANDOVER_CHECKLIST_20261211.md` —— 交接验收八项检查的实测记录。

## 2. 不可突破约束（继承 AGENTS.md，逐字）

- 目标：单用户 **100+ tok/s**，挑战 **200 tok/s**；单用户与聚合吞吐分列；**TP2 严禁乘二**。
- `GPU/DCU=0`、`--gres=none`、编译放 CPU 节点、同算子多候选合并作业/数组、不空闲占卡、
  **不连接 [REDACTED_PORT]**、未经用户明确授权**不开真机**。
- `main` 单分支开发；**主 Agent 单线**，禁止创建/派发/恢复子 Agent 或 Organizer
  （Slurm Job Array 与多进程并行不受限）。
- 禁止虚增性能：不降精度、不裁计算、不统计草稿 token、不混聚合吞吐、不把仿真当实测。
- BF16 权重 + **FP32 GDN 状态**；0.92 为显存初始候选（0.95 仅历史对照）；
  禁 `external_weight_memory` 虚拟登记、禁静默降 `gpu_memory_utilization`。
- 已完成任务不重复研发；不因 Agent 更替降低标准。

## 3. 研发方法（工作规范，非建议）

### 3.1 数学建模驱动研发 12 步（每轮强制）

1. 分析正式生产源码及实际调用链 → 2. 提取计算图/张量形状/权重字节流/状态与通信依赖
→ 3. 建立数学性能模型与资源约束 → 4. 数学工具求解候选执行架构
→ 5. Optuna 架构与算子联合寻优 → 6. 按求解结果编写/优化生产代码
→ 7. DTK gfx936 离线编译 → 8. 提取 VGPR/SGPR/LDS/Scratch/ISA 资源数据
→ 9. 数学等价性、CPU 数值差分、属性与边界测试
→ 10. 生产 Dispatch、调用链与回退路径 → 11. 真实代码与编译结果反馈至模型，重新仿真寻优
→ 12. 更新台账、保存证据、提交 main、自主进入下一轮。

禁止退化为：只改代码、只修报错、只写报告、只扩 Optuna 次数。

### 3.2 七态口径（严禁前六态冒充第七态）

数学模型完成 → 内核源码完成 → 离线编译完成 → 生产调用链接通 →
CPU 正确性验证完成 → 性能仿真完成 → 真机验证完成。
台账四态：`CPU 已验证` / `仿真预测` / `未开始` / `待硬件验证`。

### 3.3 自主探索权限

主动找瓶颈、研究海光官方与成熟开源实现、提多个候选、做资源约束分析、研发新算子、
用数学证据淘汰低效方案、每轮自主进入下一轮。**禁止**通过改仿真假设、降精度、裁计算虚构提升。

## 4. 数学工具移交（安装位/版本/激活/用途）

- **位置**：`vendor/pylibs/`（gitignored，由 `vendor/wheels/` 17 个 wheel + `SHA256SUMS` 重建）；
  Optuna 5.1.0 已在集群。
- **激活**：`source tools/activate_q4math.sh`（自动前置 `vendor/pylibs` 到 PYTHONPATH；
  会连带 `activate_q4env.sh`）。**不激活则 Z3/ortools/SALib 不可见**。
- 真实求解必须输出 json 证据，冒烟不算交付。

| 工具 | 用途（已实战落 json） |
| --- | --- |
| NetworkX | 分层 DAG、关键路径（`acceptance/math/q4_dag.py`） |
| OR-Tools CP-SAT | 融合分组 OPTIMAL n=748；双 Rank 重叠调度（分层 Phase1→Phase2，报 status/objective/best_bound/gap/wall_s）；显存复用 OPTIMAL（`cp_sat_schedule.json`、`mem_reuse.json`） |
| Z3 | 索引/Shape/边界证明：conv_scan 20 项全 PASS（`z3_conv_scan_proof.json`） |
| SimPy | 双 Rank/提交队列/资源竞争（`simpy_tp2.json`，与解析互验 147.97 vs 147.94） |
| SymPy | 数学等价性与递推验证 |
| SALib | Sobol 9 参数（`sobol_arch.json`；SALib 1.6：`from SALib.sample import sobol as sobol_sample`，saltelli 已弃用） |
| SciPy | 数值求解/盈亏平衡（MTP a* brentq） |
| Hypothesis | 属性测试 20000 例（`htest_conv_scan.json` 3 项 PASS） |
| Optuna | 联合寻优（`arch_v3_joint.json`，设计变量寻优 + 场景栅格鲁棒） |
| perfsim（自研） | `acceptance/perfsim/`：baselines_v3 / budget_v3 / mtp_model_v3 / joint_search_v3 / cp_sat_schedule / sobol_arch / simpy_tp2 / mem_reuse / cfgdn_semantics / b13_search |

已有工具**不得无故重写**。

## 5. R01–R11 真实状态（七态标注，2026-12-11 核对）

| 专项 | 状态（到第几态） | 已交付（Commit/产物） | 未完成 |
| --- | --- | --- | --- |
| R01 计算图 | ②源码+③离线跑通：341 节点 340 边 DAG，CPM 7.744ms=129.14 tok/s（`q4_dag.py`） | 分层 L1 张量/L2 专家/L3 tile+双 Rank DAG |
| R02 Roofline | 权重流量/带宽预算修正完成（3.324 GB/卡；MoE 复用修正 25%）；gfx906 锚点 HBM 1.35TB/s、hc_combine_norm 1.22、lm_head 1059.4、MoE 825、GDN 181.49 | 逐算子 Roofline 完整覆盖 |
| R03 HIP Graph | ②v1/v2/v3 DeviceParamBuffer（`ops/gfx936/include/q4/decode_graph.hpp`）；**未接 ModelRunner（venv 内 decode_graph/DeviceStepParams 引用=0，实测）** | v3 生产接线、capture pool 实测（真机） |
| R04 融合 | ④HC hc_gate_mix（venv `hyperconnection.py` L42/47/166/216，.so 缺失自动回退 Triton）；GDN conv1d+scan（venv `qwen_gdn_linear_attn.py` L1775 起 `Q4_GDN_FUSED_DISPATCH`，`libq4gdncs.so`） | 无 aiter 回退路径 |
| R05 Persistent | ②③A/B/C 内核 + 占用表；C 适用域审计=单 token decode 收益 0（`cfgdn_semantics.json`） | A/B/C 生产 dispatch 及适用域判断 |
| R06 BF16 MoE | ②③Grouped GEMM/GEMV（`libq4moe_bf16.so`/`libq4gemv_bf16.so`+占用表）；**生产接线=0（venv 内 q4moe 引用数 0，实测）** | 接 fused_experts（阻塞点：`routed_experts.py` `forward_monolithic` 的 `quant_method.apply` 内含 routing） |
| R07 RCCL | 仿真预测：串行项量化 AR 2.4ms + MoE a2a 1.2ms；CP-SAT S2 重叠调度、SimPy 双 Rank | 分块归约实现、真机双 Rank；**核对 MoE All-to-All 是否真实存在于当前 TP2 生产路径** |
| R08 显存 | CPU 已验证（静态）：`vram_admission.json`（KV 5.556GiB=291,294 token、余量+0.801GiB）；复用求解器首版 OPTIMAL 2.06→0.99MiB（`mem_reuse.json`） | 全模型张量生命周期分析、Graph pool 计入（真机） |
| R09 MTP | 仿真预测：E[N]=Σa^i=2.7731（k=4,a=0.7）、13.691ms→202.55 tok/s（用户复算通过）；a* 表（k=4: 0.384/0.431/0.461）；控制器初版 241.45 vs 固定最优 231.64（`mtp_model_v3.json`） | 生产控制器、KV/GDN/PLE 状态回滚、接受率实测（真机） |
| R10 寻优 | B13 万轮（Slurm 1398343，theory 7.8462ms=127.45，top5 全同=饱和）；三基线；joint_search_v3（栅格均值 374.4/最差 252.85，**PREDICTED**） | DAG/DES 接入 Optuna、鲁棒目标 |
| R11 数学 | CPU 已验证（实战）：Z3 20 证明 PASS、Hypothesis 20000 例 3 属性 PASS、CP-SAT OPTIMAL×3、Sobol、SimPy、SciPy；`test_math_models.py` 17 asserts exit 0 | 全内核 Shape 验证、反例库扩充 |

## 6. 有效性能模型（全部 PREDICTED，非实测）

四套基线（`baselines_v3.json`，交接复算一致）：

| 配置 | 预测延迟 | 预测 tok/s |
| --- | --- | --- |
| P 已接线（1108 发射，仅 hc+conv_scan 已接线） | 8.1996 ms | 121.96 |
| F 全接线、Graph 关闭（748 发射） | 6.7596 ms | 147.94 |
| F + Graph 40%（2.4µs） | 5.5628 ms | 179.77 |
| F + Graph 60%（1.6µs，目标档） | 4.9644 ms | 201.43 |

联合寻优（`arch_v3_joint.json`）：TPE 400 轮、设计变量寻优 + 9 档场景栅格
（draft 0.3/0.5/0.7 ms × accept 0.5/0.7/0.9）鲁棒均值 **374.4**、最差场景 **252.85** tok/s。
目标 = max(单 token, MTP 最优 k)，E[N]=Σa^i；最优设计 g60+grouped_4+qsa20。
**有限场景最差值不构成硬件性能保证。**

充分条件判定（`budget_v3.json`）：200 tok/s ⇔ 权重流 2.462ms（1.35TB/s）+
不可隐藏开销 ≤2.538ms；可达项仅 F_748 g40（200.6）/g60（227.96）重叠口径。
664.8 GB/s 只是**必要条件**，不得单独作验收判据。

**UNMEASURED 参数**：launch 4µs、Graph 折扣（0.4/0.6 host share）、AR 15µs×160、
MoE a2a 30µs×40、MTP 接受率、capture pool 大小——任何 tok/s 都是给定假设下的值。

**已作废模型（新 Agent 禁止恢复引用）**：C 195.33 / C+Graph 206.48 / C+Graph(0.6) 212.55；
旧 MTP 3.8 Token（正解 2.7731）；"193.09=关 Graph"（实为 40% Graph + MoE 未接线混合行）；
686 GB/s 损失 1.10ms（正解 2.3833ms）；"1440→360 省 4.32ms/step"（高估 15~33 倍）。
交接核对项：Graph 收益是否区分主机提交/GPU 节点分发、通信是否重复计入、
CP-SAT 与 SimPy 约束是否同源、MTP 接受率定义/有效 token/验证成本一致性、
充分条件用的是可信上界还是场景预测。

## 7. 生产代码与技术决策

内核→生产接线状态（以 venv 实际文件为准，勿只看 .so）：

| 内核 | 产物 | 生产接线 |
| --- | --- | --- |
| GDN conv1d+scan | `libq4gdncs.so` | ✅ 已接（dispatch L1775，缺库回退原路径） |
| HC gate_mix/up_gate | `libq4hc_gemv.so` | ✅ 已接（try/except 回退 Triton） |
| GDN A/B/B16/C | `libq4gdn_fused.so` | ❌ 未接（A/B/C 预计算 gate/beta 语义与生产 sigmoid 门控差异须先澄清） |
| BF16 MoE Grouped | `libq4moe_bf16.so` | ❌ 未接（阻塞点见 §5 R06） |
| 通用 Decode GEMV | `libq4gemv_bf16.so` | ❌ 未接 |
| SwiGLU down_premult | （编译 rc=0） | ❌ 未接；**正式路径保留 bf16(G⊙U) 中间舍入**，fp32 消费仅候选（|Δlogits|≈0.0516 超出判据） |
| HIP Graph v1/v2/v3 | `decode_graph.hpp` | ❌ 未接 ModelRunner |

技术决策（不得推翻）：① GDN 状态保持 FP32，BF16 压缩未获批；② SwiGLU 保留 BF16 中间舍入；
③ GDN 跨 token 循环不计入普通单 token decode 收益；④ C 级多 token 按实际适用域评估；
⑤ 旧作废预测不得恢复；⑥ 27 项 HSACO 与 C++ 内核分别统计，已闭环不重复；
⑦ 生产已含 hc_combine+RMSNorm 融合，不重复开发。

反例库：`acceptance/math/counterexamples/`（0001 bf16 NaN RNE、0002 GDN v1 VGPR spill）。

## 8. 环境与工程资产（恢复步骤）

- 主仓 `/public/home/scnlt6gwid/q4main`（main 单分支）；旧仓 `/public/home/scnlt6gwid/qwen4_vllm`（只读，
  生产 venv 在其 `venv310/`）；权重 `qwen4_vllm/model_qwen4_exp`（33 分片）。
- 激活：`source tools/activate_q4env.sh` → `Q4DTK=/public/software/compiler/dtk-26.04`、
  `Q4PY=~/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10`；数学工具再加 `activate_q4math.sh`。
- 编译：`$Q4DTK/hip/bin/hipcc --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared`
  （实测 `dcc version: 25.10.0-0`，aillvm clang-18）；输出放 `$HOME/<build>`；占用审计
  `--save-temps` 后 grep `amdhsa_next_free_vgpr|next_free_sgpr|group_segment_fixed_size|private_segment_fixed_size|uses_dynamic_stack`。
- 库产物 `release/lib_gfx936/`（gitignored，用 `tools/build_ops.sh` 重建）。
- Slurm：分区 `[REDACTED_CLUSTER]`（单作业 16 核上限）；作业内 `module load apps/apptainer/1.3.4`；
  日志头打印 `git_sha=`；**所有作业 `--gres=none`**，`squeue` 可见即验证 GPU/DCU=0。
- 登录节点 `/tmp` 曾 100% 满：远端脚本一律**先 scp 落地再执行**；必要时 `TMPDIR=$HOME/q4tmp`。
- 凭据：SSH 凭据文件随会话就位（`[REDACTED_HOST]:[REDACTED_PORT]`），**仓库内不存任何私钥/密码/Token**；
  新会话凭据由用户安全渠道重新提供；scp 常瞬断用 5~6 次重试。
- **禁止重新初始化环境、删除历史产物、覆盖有效实验数据库。**

## 9. 首批开发任务（直接继续 P2，不重定总纲）

**第一优先 生产调用链**：① BF16 MoE Grouped GEMM 接 fused_experts（先解决
`forward_monolithic` 的 `quant_method.apply` 内含 routing 问题）；② GDN A/B/C 生产 dispatch
+ 适用域判断；③ GDN 无 aiter 回退实现；④ Graph v3 接 ModelRunner；⑤ 通用 Decode GEMV 接线；
⑥ Qwen4 专用 Decode Dispatcher + 静态执行计划；⑦ 逐层差分、Logits 验证、完整回退测试。

**第二优先 数学驱动**：① R01 分层 DAG 正式实现；② R02 逐算子 Roofline 全覆盖；③ R07 RCCL
通信优化与合法重叠求解；④ R08 全模型显存生命周期与复用；⑤ R09 自适应 MTP 控制器 +
KV/GDN/PLE 状态回滚；⑥ QSA/PLE/Engram/GPU Sampling/GPU 原生调度研究；⑦ B-2/B-3/B-4 及
T2/T3 区间模型；⑧ 新生产代码+数学模型+资源约束+Optuna 真正联合运行。

**第三优先 CPU 阶段验收**：① 30 项整改剩余（9🔄+6📅）；② 17 项准入全部 CPU 可完成项
（`ADMISSION_17.md`，当前 P0.6 为纯 CPU 待办）；③ 全模型生产调用链检查；④ 故障注入、
随机属性、长序列回归；⑤ 最终候选配置与硬件验收脚本；⑥ 冻结候选源码/环境/依赖/证据。

**需用户授权/拍板**：开真机（G0-G9 + 17 项准入真机部分）；FP32 状态压缩 BF16 实验范围；
`ops/gfx906/` 目录改名（与 gfx936 不符）；HIP Graph capture pool 计入显存口径。

## 10. 交接验收

八项检查实测记录、命令、返回码与产物路径见 `docs/HANDOVER_CHECKLIST_20261211.md`。
交接提交后，本仓库写入权移交下一位主 Agent，原 Agent 停止写入。
