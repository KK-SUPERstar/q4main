# E11 数学成果生产转化矩阵（R01–R11）

> 由 tools/audit/e11_math_to_prod.py 生成。WIRED = 有真实代码+真实调用；BLOCKED-HW = 完整验收脚本就绪、缺 gfx936 实测；PREDICTED = 未经真机校准。

| # | 数学模型 | 约束 | 求解结果 | 优化决策 | 生产代码 | 调用入口 | 启用条件 | 自动化测试 | 真机证据 |
|---|---|---|---|---|---|---|---|---|---|
| R01 计算图 DAG / 发射预算 | 341 节点 340 边分层 DAG（q4_dag.py），CPM 7.744ms | 分层 L1 张量 / L2 专家 / L3 tile + 双 Rank | raw 1218 → post_fusion 1038 → full_wired 748 发射预算 | 分层调度 + 融合削减发射数 | production_overlay/vllm/models/qwen4_exp/amd/ops/q4_decode_dispatcher.py（LAUNCH_CENSUS） | static_plan/verify_plan + **runtime_allowed/switch_enabled 运行时出口**（四模块开关对齐 Dispatcher） | num_tokens==1 decode 路径；Graph 门控 VLLM_FL_HYGON_GRAPH=1 | tests/install/test_dispatcher_real_call.py（运行时接口真实调用断言） | 发射数实测校准 BLOCKED-HW（真机 profiler） |
| R02 Roofline 带宽预算 | 权重流 3.324GB/卡；gfx906 锚点 HBM 1.35TB/s（686GB/s 损失修正已并入） | 单 token decode 权重流 ≤ 2.462ms @1.35TB/s | budget_v3.json：200 tok/s ⇔ 2.462ms（充分条件） | 内核选择以带宽饱和为判据；正式目标 100+ tok/s | release/prod_config/qwen4_bw_bf16_tp2.json（perf_budget 段） | prod_config.load_prod_config() → 启动脚本消费 | 全程生效（PREDICTED 标记，未校准前禁止作实测口径） | tests/install/test_prod_config_consumed.py | 真机逐算子带宽实测（gfx936 校准）BLOCKED-HW |
| R03 HIP Graph capture/replay | v1/v2/v3 DeviceParamBuffer（ops/gfx936/include/q4/decode_graph.hpp） | GLIBCXX_3.4.32 + vllm_fl._C 可加载 + 真机 capture 验收 | v3 头文件 + 生命周期 CPU 验证 | 静态图默认 OFF，逐机 VLLM_FL_HYGON_GRAPH=1 打开 | vllm_fl/platform.py:924（gate）——上游包，仓库外 | **prod_config.graph 段 → start_hygon.sh 派生 VLLM_FL_HYGON_GRAPH（默认 0）** | VLLM_FL_HYGON_GRAPH=1 且 _C dlopen 成功 | acceptance/math/graph_lifecycle.py（CPU 生命周期） | capture pool 实测 BLOCKED-HW；未验收前禁止默认开 |
| R04 内核融合（HC/GDN） | hc_mix 4 发射→1；gdn conv1d+scan 2 发射→1 | 单 token / bf16 / K=V=128 / fp32 GDN 状态 | libq4gdncs.so 真机 maps 已见；**libq4hc_gemv.so 未进 maps** | 融合内核优先，回退 Triton | amd/hyperconnection.py:141、qwen_gdn_linear_attn.py:1774 | hc_decode_fused() / Q4_GDN_FUSED_DISPATCH | 守卫命中；.so 缺失自动回退；last_reason 记入 _libresolve | acceptance/math 数值差分 + install_state 标记/接线检查 | **HC 断点待真机 trace 定案**：静态候选①守卫 `xn.is_cuda` 在 DTK HCU 张量返回值未实测（HCU 非 CUDA-alike）；②维度守卫 K==w_down.shape[1]（K=hidden 2048；down 输入维 hyper_hidden_size=hc_count×hidden=8192）。CPU 阶段不盲改内核，下一轮按 hc_trace last_reason 定位 |
| R05 Persistent GDN A/B/C | persistent kernel + 占用表 | 单 token decode 收益 | cfgdn_semantics.json：C 适用域审计 = 单 token 收益 0 | decode 单 token 场景不启用（技术依据：收益为 0） | —（无生产接线，依据已入账） | — | 仅当适用域条件变化（多 token/长序列）时重新评估 | cfgdn_semantics.py 审计复跑 | N/A（已论证不适用，非遗漏） |
| R06 BF16 MoE Grouped GEMM | up_gate + down_swiglu_h；bf16 中间舍入口径 | 单 token / bf16 / N2==N1 / K2%8==0；routed+shared 语义不变 | libq4moe_bf16.so 编译成功、符号齐全、ctypes 可加载（真机实测） | 共享专家存在时也必须走自研 routed 路径；Qwen4 实际走 monolithic 路径，接线点在 apply_monolithic（forward_native 旧守卫为死接线） | amd/ops/moe_shared.py（新）+ unquantized_fused_moe_method.py:329 | moe_monolithic_attempt()（apply_monolithic 快路径）+ moe_bf16_decode_with_shared()（forward_native） | 单 token + bf16 + lib 可加载；否则显式回退并记录 last_reason | tests/install/test_moe_shared_math.py + test_monolithic.py（守卫判定+routing 子集差分+共享恒参与） | libq4moe_bf16.so 运行时加载 + 数值验收 BLOCKED-HW |
| R07 RCCL 通信优化 | 串行项 AR 2.4ms + MoE a2a 1.2ms；CP-SAT 重叠调度 | TP2 双 Rank；合法计算通信重叠 | 分块归约语义等价（CPU 验证）；重叠调度解（PREDICTED） | TP2 down 投影行切分 + 分块 all-reduce 求和 | 生产归约走 vLLM TP2 框架路径；语义口径在 moe_shared 测试固化 | combine_shared_routed()（同 dtype 相加口径） | tensor_parallel_size=2（prod_config） | tests/install/test_moe_shared_math.py::test_tp2_row_parallel_reduce_semantics | 重叠调度实测 + a2a 是否存在于 TP2 路径 BLOCKED-HW |
| R08 显存准入与生命周期 | KV 5.556GiB=291,294 token；复用 OPTIMAL 2.06→0.99MiB | 0.92 gpu-memory-utilization；BF16 TP2 双卡 | vram_admission.json；serve6 实测 KV 97,822 token（8k 并发 11.94x） | 启动参数 0.92 + max_model_len 8192（prod_config 固化） | release/prod_config/qwen4_bw_bf16_tp2.json（engine 段） | start_hygon.sh 消费 → vLLM 引擎分配 | 启动生效；运行时缓冲区分配由引擎完成 | test_prod_config_consumed.py（参数派生一致） | 全模型张量生命周期 + Graph pool 计入 BLOCKED-HW |
| R09 自适应 MTP 推测解码 | E[N]=Σa^i=2.7731（k=4,a=0.7）；a* 表 0.384/0.431/0.461 | 接受率实测窗口；KV/GDN/PLE 状态回滚 | mtp_model_v3.json（PREDICTED） | 按窗口接受率查表选档；低于 0.384 关闭推测 | release/prod_config/mtp_accept_v3.json + prod_config.mtp_pick_threshold() | 推测解码决策机制（生产控制器接入待真机校准） | speculative engine 启用时消费；当前 serve 未启用推测 | test_prod_config_consumed.py::test_mtp_decision_table_real_lookup | 接受率实测 + 状态回滚 BLOCKED-HW |
| R10 B13 寻优 / 三基线 / 联合寻优 | 万轮 Optuna（theory 7.8462ms=127.45 tok/s）；joint 栅格 374.4/最差 252.85（PREDICTED） | BF16 TP2；单用户目标 100+ tok/s | b13_v2_pareto.json、arch_v3_joint.json | engine 参数集（TP2/BF16/8192/0.92/eager）固化为生产配置 | release/prod_config/qwen4_bw_bf16_tp2.json | prod_config.load_prod_config() → start_hygon.sh --dry-run | 每次启动消费（参数唯一事实来源） | tests/install/test_prod_config_consumed.py（bash 真实消费断言） | 性能数字校准 BLOCKED-HW（PREDICTED 不得冒充实测） |
| R11 Z3/CP-SAT/Hypothesis 质量门禁 | Z3 20 证明、Hypothesis 20000 例 3 属性、CP-SAT OPTIMAL×3 | 生产不变量：形状/守卫/回退原子性 | operator_shape_tests.py、fault_injection_tests.py（均入 GQ 门禁） | 安装态回归进同一门禁（本轮新增 GQ19） | tools/gq_gate.py + tests/install/* | gq_gate --layer install | 每次提交/验收前执行 | tests/install 全套（真实调用 + 反向拦截） | N/A（CPU 阶段强制验收） |

## 转化状态汇总

- **R01 计算图 DAG / 发射预算**：分层调度 + 融合削减发射数
- **R02 Roofline 带宽预算**：内核选择以带宽饱和为判据；正式目标 100+ tok/s
- **R03 HIP Graph capture/replay**：静态图默认 OFF，逐机 VLLM_FL_HYGON_GRAPH=1 打开
- **R04 内核融合（HC/GDN）**：融合内核优先，回退 Triton
- **R05 Persistent GDN A/B/C**：decode 单 token 场景不启用（技术依据：收益为 0）
- **R06 BF16 MoE Grouped GEMM**：共享专家存在时也必须走自研 routed 路径（旧守卫 shared_experts is None 恒假→整改）
- **R07 RCCL 通信优化**：TP2 down 投影行切分 + 分块 all-reduce 求和
- **R08 显存准入与生命周期**：启动参数 0.92 + max_model_len 8192（prod_config 固化）
- **R09 自适应 MTP 推测解码**：按窗口接受率查表选档；低于 0.384 关闭推测
- **R10 B13 寻优 / 三基线 / 联合寻优**：engine 参数集（TP2/BF16/8192/0.92/eager）固化为生产配置
- **R11 Z3/CP-SAT/Hypothesis 质量门禁**：安装态回归进同一门禁（本轮新增 GQ19）