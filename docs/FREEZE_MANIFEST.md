# 冻结候选清单（FREEZE_MANIFEST）—— CPU 侧验收准备

> 冻结时点：2026-12-11 21:55（HEAD 30510c8 + 本轮提交）
> 用途：真机验收前冻结源码、环境、依赖、证据四件套，保证可复现。

## 1. 源码冻结

| 项 | Commit | 说明 |
|---|---|---|
| 主仓 q4main | `30510c8`（本轮后） | main 单分支，ed95fd6 后 18+ commits |
| 生产 venv | 只读旧仓 qwen4_vllm/venv310 | 2 处 patch（.q4bak 备份可回退）|
| venv patch 1 | unquantized_fused_moe_method.py | MoE 间接索引 + custom op 回退链 |
| venv patch 2 | logits_processor.py | lm_head NT GEMV + custom op 回退链 |

## 2. 环境冻结

| 项 | 冻结值 |
|---|---|
| Python | Q4PY=`~/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10` |
| 编译链 | DTK 26.04（`/public/software/compiler/dtk-26.04`）+ aillvm clang-18（`dcc 25.10.0-0`）|
| 容器 | Apptainer 1.3.4（`module load apps/apptainer/1.3.4`）|
| ABI | docs/ABI_FREEZE.md + ABI_SANDBOX_FINGERPRINT.txt（指纹 17,685,390,001 B）|
| 数学工具 | vendor/pylibs（17 wheel + SHA256SUMS），`source tools/activate_q4math.sh` |
| 质量门禁 | tools/preflight.py + ruff 0.17.7 |
| Slurm | 分区 [REDACTED_CLUSTER]，`--gres=none`，TMPDIR=`$HOME/q4tmp/$SLURM_JOB_ID` |

## 3. 依赖冻结

| 库 | 路径 | 用途 |
|---|---|---|
| libq4moe_bf16.so | release/lib_gfx936/ | MoE 间接索引（q4_moe_grouped_bf16_indirect + q4_moe_down_swiglu_h）|
| libq4gemv_bf16_nt.so | release/lib_gfx936/ | lm_head NT GEMV（q4_gemv_bf16_nt）|
| libq4gdncs.so | release/lib_gfx936/ | GDN conv+scan（q4_gdn_conv_scan_decode）|
| libq4hc_gemv.so | release/lib_gfx936/ | HC gemv（q4_hc_up_gate_mix）|
| libq4gemv.so / libq4moe.so / libq4gdn*.so | release/lib_gfx936/ | 基础/融合内核 |

重建：`tools/build_ops.sh gfx936`（hipcc --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared）

## 4. 证据索引

| 证据 | 路径 | 作业 |
|---|---|---|
| MoE CPU 差分 | acceptance/math/moe_bf16_indirect_diff.json | 1403532 ALL_PASS |
| MoE Z3 证明 | acceptance/math/z3_moe_indirect_proof.json | 1403598 ALL_PROVEN |
| GEMV CPU 差分 | acceptance/math/gemv_bf16_nt_diff.json | 1403839 ALL_PASS |
| R01 分层 DAG | acceptance/math/q4_dag_layered.json | 本地 |
| R02 Roofline | acceptance/math/roofline_per_operator.json | 本地 |
| R08 生命周期 | acceptance/math/mem_lifecycle_full.json | 本地 CP-SAT OPTIMAL |
| R09 MTP 控制器 | acceptance/math/mtp_adaptive_controller.json | 本地仿真 |
| P0.6 参数核对 | acceptance/math/param_reconciliation.json | 本地 |
| 执行开销核算 | acceptance/math/exec_overhead_accounting.json | 本地 |
| Dispatcher 静态计划 | production_overlay/.../q4_decode_dispatcher.py | 自检 plan_ok |
| Custom Op 注册 | production_overlay/.../q4_custom_ops.py | torch.ops.q4 验证 |

## 5. UNMEASURED 项（真机验收清单）

| 项 | 状态 | 验收方式 |
|---|---|---|
| launch 4µs / Graph 折扣 | UNMEASURED | 真机 profiler |
| capture pool 字节 | UNKNOWN | 真机 capture 实测（不参与准入）|
| MTP 接受率 | 假设输入 | 真机统计 |
| 双 Rank 重放一致性 | 待验证 | 真机 TP2 |
| 硬件 tok/s | 仿真预测 | 真机 benchmark（100+ 目标）|
