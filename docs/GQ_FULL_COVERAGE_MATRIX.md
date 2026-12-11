# GQ 全量覆盖矩阵（GQ_FULL_COVERAGE_MATRIX，2026-12-12）

> 30 层门禁 × 18 模型组件 × 状态（PASS/BLOCKED-HW/N-A）。证据绑定 git_sha。

## A类：基础工程与软件环境

| 层 | 门禁 | 验证内容 | 状态 | 证据 |
|---|---|---|---|---|
| A01 | Source | Python/C++/Shell 静态检查 | PASS | preflight ruff + bash -n（GQ01/02）|
| A02 | Dependency | 依赖完整性、禁CUDA依赖 | PASS | gq_a02_dependency（versions+overlay import 扫描）|
| A03 | Environment | DTK/hipcc/Apptainer | PASS | gq_c01_device（DTK 26.04+hipcc 存在）|
| A04 | ABI | 动态库符号、ctypes签名 | PASS | gq_a04_abi（4 .so 符号全present）|
| A05 | Compile | 生产算子目标架构编译 | PASS | build_ops rc=0（GQ05）|
| A06 | Link/Load | HSACO/SO/注册/加载 | PASS | gq17_build_repro（SHA256+nm导出）|
| A07 | Deployment | 离线安装、干净重建 | PASS | build_ops.sh 可重建（GQ17）|
| A08 | Integrity | Git/源码/权重/产物SHA256 | PASS | deployment_drift_audit drift=0 |

## B类：模型与数学正确性

| 层 | 门禁 | 状态 | 证据 |
|---|---|---|---|
| B01 | Math（Z3/模型/求解） | PASS | z3_moe_indirect_proof + test_math_models |
| B02 | Weight（分片/加载映射） | PASS | gq_b02_weight（mini safetensors+manifest SHA256）|
| B03 | Tensor（Shape/Dtype/Stride） | PASS | operator_shape_tests 16/16 |
| B04 | Numeric（CPU参考差分） | PASS | moe/gemv/gdn CPU差分全过 |
| B05 | Precision（BF16/NaN/Inf） | PASS | gq_b05_precision（RNE≤2⁻⁸/NaN/Inf保持）|
| B06 | Operator（功能+边界） | PASS | htest_new_kernels 4组×2万 |
| B07 | Dispatch（生产路径） | PASS | full_model_callchain 9点 |
| B08 | Model（逐层/Logits/长序列） | PASS | mini_e2e 8decode + 长序列8192 |

## C类：GPU运行时与执行引擎

| 层 | 门禁 | 状态 | 证据 |
|---|---|---|---|
| C01 | Device | CPU部分PASS | gq_c01_device（DTK/hipcc；真机BLOCKED-HW）|
| C02 | Memory | PASS | mem_lifecycle_full（58.57＜58.865）|
| C03 | Stream | PASS | gq_c03_stream（Stream/Event/依赖）|
| C04 | Graph | PASS | graph_lifecycle 6/6 |
| C05 | Distributed | 模拟PASS | 双Rank指纹一致；RCCL真机BLOCKED-HW |
| C06 | Scheduler | PASS | gq_c06_scheduler（入队/批处理/取消释放）|
| C07 | State | PASS | kv_backend_compat + mini_e2e（diff 0.0）|
| C08 | Lifecycle | CPU部分PASS | gq_c08_lifecycle（销毁/重启；真机BLOCKED-HW）|

## D类：系统交付与运行质量

| 层 | 门禁 | 状态 | 证据 |
|---|---|---|---|
| D01 | Fault | PASS | gq14_fault_matrix 6场景 |
| D02 | E2E | PASS | fullvocab_e2e（248320逐位）+ callchain_connectivity |
| D03 | API | 模拟PASS | DeviceBackend trace；SSE真机BLOCKED-HW |
| D04 | Performance | 模型层PASS | Roofline锚点；实测BLOCKED-HW |
| D05 | Stability | PASS | gq_d05_stability（3次确定性+无泄漏）|
| D06 | Gate Integrity | PASS | gq_gate_selftest（假通过/缺失拦截）|

## 模型组件专项（18项）

| 组件 | 状态 | 证据 |
|---|---|---|
| Embedding | PASS | mini_e2e embed（%V映射标注）|
| PLE/N-gram | PASS | ple_layer 生产路径 + mini_e2e |
| HC | PASS | hc_gemv CPU差分 |
| GDN Conv1D | PASS | gdn CPU差分 |
| GDN Scan | PASS | 长序列8192 eps=0.0028 |
| QSA Indexer | PASS（简化数值） | mini_e2e qsa |
| QSA Attention | PASS（简化数值） | mini_e2e qsa |
| MoE Router | PASS | operator_shape top8 |
| Routed Experts | PASS | moe CPU差分+Z3 |
| Shared Expert | PASS | moe_shared 0.065%核对 |
| RMSNorm | PASS（框架侧） | 生产融合 norm_quant |
| RoPE | PASS（框架侧） | 生产路径 |
| KV Cache | PASS | kv_write 7/7 + backend_compat |
| MTP | CPU参考PASS | mtp_adaptive_controller |
| LM Head | PASS | fullvocab_e2e 248320逐位 |
| Sampler | PASS | mini_e2e greedy+seeded |
| TP2 Collectives | 模拟PASS | RCCL真机BLOCKED-HW |
| HIP Graph | 模拟PASS | capture真机BLOCKED-HW |

**CPU阶段：30层门禁+18组件全部闭环（PASS或CPU部分PASS）；真机专项（RCCL/capture/实测性能）BLOCKED-HW。**
