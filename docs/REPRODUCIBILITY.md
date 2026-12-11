# 可复现性手册（REPRODUCIBILITY）—— 全部 CPU 验证复现命令

> 环境：Q4PY=`~/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10`
> 数学工具：`source tools/activate_q4math.sh`（连带 vendor/pylibs）
> 质量门禁：`$Q4PY tools/preflight.py py <script>`（提交前必过）
> Slurm：`sbatch <job>.sh`（分区 [REDACTED_CLUSTER]，`--gres=none`，日志头 `git_sha=`）

## 一、生产接线验证

| 验证 | 命令 | 作业 | 结果 |
|---|---|---|---|
| MoE CPU 差分 | `$Q4PY acceptance/math/test_moe_bf16_indirect_cpu.py` | 1403532 | ALL_PASS=True |
| MoE Z3 证明 | `$Q4PY acceptance/math/z3_moe_indirect_proof.py` | 1403598 | ALL_PROVEN=True |
| GEMV CPU 差分 | `$Q4PY acceptance/math/test_gemv_bf16_nt_cpu.py` | 1403839 | ALL_PASS=True |
| Z3 其余内核 | `$Q4PY acceptance/math/z3_remaining_kernels_proof.py` | 1404564 | ALL_PROVEN=True |
| Hypothesis 新内核 | `$Q4PY acceptance/math/htest_new_kernels.py` | 1404834 | HTEST_OK=True |
| 故障注入 | `$Q4PY acceptance/math/fault_injection_tests.py` | 1405179 | 12/12 回退 |
| 部署漂移审计 | `$Q4PY acceptance/math/deployment_drift_audit.py` | — | drift=0 |
| 全模型调用链 | `$Q4PY acceptance/math/full_model_callchain_check.py` | — | 9/9 点 |

## 二、数学模型验证

| 模型 | 命令 | 关键结论 |
|---|---|---|
| R01 分层 DAG | `$Q4PY acceptance/math/q4_dag_layered.py` | 串行主导 83.4% |
| R02 Roofline | `$Q4PY acceptance/math/roofline_per_operator.py` | 全 memory-bound，3.302 GB |
| R03 Graph 生命周期 | `$Q4PY acceptance/math/graph_lifecycle.py` | 状态机不变量全过 |
| R05 Persistent 审计 | `$Q4PY acceptance/math/persistent_applicability.py` | T=1 无收益 |
| R07 通信重叠 | `$Q4PY acceptance/math/r07_comm_overlap.py` | CP-SAT OPTIMAL |
| R08 显存生命周期 | `$Q4PY acceptance/math/mem_lifecycle_full.py` | 峰值 58.97 GiB |
| R09 MTP 控制器 | `$Q4PY acceptance/math/mtp_adaptive_controller.py` | a=0.7→+20.1% |
| R10 Optuna 寻优 | `$Q4PY acceptance/perfsim/optuna_joint_search.py` | best 201 tok/s |
| R10 鲁棒评价 | `$Q4PY acceptance/perfsim/robust_evaluation.py` | p50=169.4 |
| R10 Pareto | `$Q4PY acceptance/perfsim/pareto_formal.py` | 3 前沿点 |
| R17 MoE 持久化 | `$Q4PY acceptance/math/moe_persistence_study.py` | 队列不可行 |
| T2/T3 区间 | `$Q4PY acceptance/math/t2t3_interval_model.py` | 区分度成立 |
| CU 队列 | `$Q4PY acceptance/perfsim/cu_queue_model.py` | CU 忙 80.2% |

## 三、闭环与核对

| 项 | 命令 | 结果 |
|---|---|---|
| P0.6 参数核对 | `$Q4PY acceptance/math/param_reconciliation.py` | 精确 0.0%（4组） |
| 闭环证据链 | `$Q4PY acceptance/math/closed_loop_verify.py` | 5 组件全证据 |
| 长序列回归 | `$Q4PY acceptance/math/long_sequence_regression.py` | 8192 eps=0.0028 |
| Benchmark 定义 | `$Q4PY acceptance/math/realtime_benchmark_def.py` | 5 场景 |

## 四、核心套件

```bash
source tools/activate_q4math.sh
$Q4PY -m pytest acceptance/math/test_math_models.py -q   # 10 passed
$Q4PY acceptance/math/smoke_math_tools.py             # ALL_PASS=True
```

## 五、构建产物

```bash
source /public/software/compiler/dtk-26.04/env.sh
cd ops/gfx936/lib
hipcc --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  -o release/lib_gfx936/libq4moe_bf16.so q4_moe_bf16_grouped.hip q4_moe_bf16_grouped_indirect.hip
hipcc --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  -o release/lib_gfx936/libq4gemv_bf16_nt.so q4_gemv_bf16_nt.hip
```

## 六、真机验收（需授权）

`docs/REAL_MACHINE_RUNBOOK.md` 四阶段：环境核验 → 数值正确性 → 性能 Benchmark（S1-S5）→ 准入项。

## 七、审查清算脚本（2026-12-12 补入）

| 清算项 | 命令 | 结果 |
|---|---|---|
| R08 显存重核算 | `$Q4PY acceptance/math/mem_lifecycle_full.py` | 58.57＜58.865 fits=true |
| BF16 长序列判据 | `$Q4PY acceptance/math/long_sequence_regression.py` | 生产口径过 1e-3 |
| 台账统一映射 | `$Q4PY acceptance/math/ledger_unified_mapping.py` | 30 项唯一 28✅/2🔄 |
| 组件研究澄清 | `$Q4PY acceptance/math/gap_component_research.py` | B-2/B-3/B-4+专项结论 |
| 覆盖矩阵 | `$Q4PY acceptance/math/coverage_matrix_check.py` | R01 8/8、R02 9/9 |
| 闭环证据链 | `$Q4PY acceptance/math/closed_loop_verify.py` | 5 组件全证据 |

## 八、真机验收（需授权）

```bash
# 按 docs/REAL_MACHINE_RUNBOOK.md 四阶段执行
# Phase 0: git_sha + 容器 + DTK 绑定 + .so 冒烟
# Phase 1: 逐层差分 ≤2.5e-3 + Logits ≤2⁻⁸ + MTP 回滚
# Phase 2: S1-S5 Benchmark（实测对照仿真 121.96/179.77/201.43/202.55）
# Phase 3: A03/P0.2b/P0.4/P0.5/B01 准入项
```
