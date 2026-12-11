# HANDOVER_CHECKLIST_20261211.md — 交接验收八项实测记录

> 交接 HEAD：见文末（提交后回填）。全部命令在登录节点执行，返回码为实测值。
> 发现问题如实记录，不以交接为由掩盖。

## 1. 环境指纹检查 —— 通过

```bash
cd /public/home/ac9nhstknb/q4main && bash tools/sandbox_fingerprint.sh
```
- 返回码 `0`；输出 `written docs/ABI_SANDBOX_FINGERPRINT.txt`（指纹重生成，内容随交接提交）。
- 关联：`docs/ABI_FREEZE.md`（Apptainer + 固定 libstdc++ + DTK 26.04 + aillvm clang-18）。

## 2. 数学软件激活及真实求解 —— 通过

```bash
source tools/activate_q4math.sh && $Q4PY acceptance/math/smoke_math_tools.py
```
- 返回码 `0`；`ALL_PASS -> True`。
- 各工具真实求解（非空跑）：z3 `sat`；cp_sat `OPTIMAL` makespan=9（与手算下界互证）；
  simpy 事件仿真通过；salib S1/ST 输出；scipy linprog `status 0`；
  hypothesis 20000 例 `PASS`。
- 实测激活顺序：`activate_q4math.sh` 自动连带 `activate_q4env.sh`（Q4DTK/Q4PY 就位）。

## 3. 核心数学测试套件 —— 通过

```bash
$Q4PY acceptance/math/test_math_models.py; echo $?
```
- 返回码 `0`；断言式套件共 **17 处 assert**，无输出即全部通过。

## 4. 生产调用链静态验证 —— 通过（含如实记录的未接线项）

- GDN conv1d+scan **已接**：`qwen4_vllm/venv310/.../mamba/gdn/qwen_gdn_linear_attn.py`
  L1775 起 `Q4_GDN_FUSED_DISPATCH`（单 token 分支），`_q4_gdn_fused_fn()` L92，
  库缺失时回退原两发射路径；原文件备份 `.q4bak` 存在（Dec 9 18:13）。
- HC gate_mix **已接**：`.../qwen4_exp/amd/hyperconnection.py` L42/47/166/216
  调用 `hc_gate_mix`，`except` 分支回退 Triton；venv 与 `production_overlay` 副本
  md5 一致（`f15bbd9b5150000ce467bc189095f571`）。
- BF16 MoE Grouped **未接**：venv 全目录 `q4moe` 引用计数 = **0**（实测）。
  阻塞点：`fused_moe/routed_experts.py` `forward_monolithic` 的 `quant_method.apply` 内含 routing。
- HIP Graph v3 **未接**：`vllm/model_executor/` 下 `decode_graph|DeviceStepParams` 引用计数 = **0**（实测）。
- 库产物在位：`release/lib_gfx936/` 8 个 .so（libq4gdncs / libq4hc_gemv / libq4moe_bf16 /
  libq4gemv_bf16 / libq4gdn_fused / libq4gdn / libq4moe / libq4gemv，Dec 11 更新）。

## 5. 离线编译入口验证 —— 通过

```bash
source tools/activate_q4env.sh && $Q4DTK/hip/bin/hipcc --version
```
- `dcc version: 25.10.0-0`（DTK 26.04 工具链在位）。
- `tools/build_ops.sh` 存在（重建全部 .so）；`bash tools/graph_syntax_check.sh` 返回码 `0`
  （HIP 可执行图头解析通过）。

## 6. 当前性能基线复算 —— 通过

```bash
$Q4PY acceptance/perfsim/baselines_v3.py
```
- 输出与台账逐字一致：**121.96 / 147.94 / 179.77 / 201.43 tok/s**（P / F_off / F_g40 / F_g60）。
- 全部为 PREDICTED，非真机实测；664.8 GB/s 仅必要条件。

## 7. Git 工作区及 Commit 完整性 —— 通过

- `git fsck --no-progress`：无 error；2 个 dangling blob（历史未引用对象，非损坏）。
- 交接前 HEAD：`6ef5841`；工作区在交接提交前仅有：ABI 指纹重生成（已随交接提交）、
  根目录杂散 `math_tools_smoke.json`（已删除）。
- 完整提交链近期：`2ec4393` … `a1744ec` → `6ef5841` → （交接提交，见文末）。

## 8. 台账/矩阵/整改/准入一致性 —— 通过（一处与交接指令不符，以仓库为准）

- 30 项整改逐行核对（RECTIFICATION_LEDGER 30 行）：**15✅ / 9🔄 / 6📅**。
  交接指令写"15/8/7"，与仓库不符；已按仓库实际修正台账 U 段并在此声明。
- v2 方案 §一 与 RECTIFICATION_LEDGER 逐行一致。
- 17 项准入：`docs/ADMISSION_17.md` 存在，7/17 口径 = A01/A02/A04/A05/A06/A07/A08；
  剩余 10 项逐条 CPU/真机分类已落表。
- 台账：`MASTER_TASK_LEDGER.md` A..U 段完整，U 段为最新（十项补充修正落实记录）。

## 交接核对结论（指令 §五要求逐项回答）

1. Graph 收益主机提交 vs GPU 节点分发：**未区分**，graph_share 0.4/0.6 为 UNMEASURED 场景参数，已标注。
2. MoE All-to-All 是否真实存在于当前 TP2 生产路径：**待核实**（R07 前置，列入下一位 Agent 任务）。
3. 通信开销重复计入：未发现；budget_v3 中 AR 2.4ms + a2a 1.2ms 单列一次，与 CP-SAT/SimPy 同参数源。
4. CP-SAT 与 SimPy 合法依赖/资源约束：同源（748 家族分解 + 40 层串行链 + AR 逐层项）。
5. MTP 接受率定义/有效 token/验证成本：一致（mtp_model_v3 几何和口径 + 批量 verify 360+30T 发射）。
6. 充分条件依据：解析上界（权重流最短 2.462ms + 不可隐藏开销下界），非场景预测。
7. UNMEASURED 参数与作废模型：已在 `HANDOVER_MASTER.md` §6 单独归档。

## 未解决事项（交接时如实移交）

- P0.6 参数口径核对（纯 CPU 可完成，未做）。
- GDN 无 aiter 回退实现；GDN A/B/C 生产 dispatch；MoE/Graph v3/Decode GEMV 接线。
- R01 分层 DAG、R02 逐算子 Roofline、R07 实施、R08 全模型生命周期、R09 生产控制器。
- `ops/gfx906/` 目录名与 gfx936 不符（RISK，改名待用户拍板）。
- HIP Graph capture pool 大小未知，KV 291,294 token 为不含该池的理论值。
- FP32 状态压缩 BF16：未获批，仅可独立实验。
- 30 项整改剩余 9🔄+6📅；17 项准入 7/17。

## 交接提交

- 交接 Commit：见仓库 `git log -1`（本文件随交接提交入库，HEAD 即最终交接 HEAD）。
- `docs/HANDOVER_MASTER.md`：交接主入口
- 本文件与 `docs/HANDOVER_INSTRUCTION_20261211.md`（用户指令归档）同批入库。
- 提交完成后原 Agent 停止对仓库写入，由下一位主 Agent 接管。
