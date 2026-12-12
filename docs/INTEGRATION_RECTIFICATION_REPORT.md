# Qwen4 gfx936 生产软件栈集成整改报告（CPU 阶段）

> 提交：`a8eb71b`（main，183 commits）｜证据基线：`EVIDENCE_20261212`（2026-12-12 serve6 真机 8-token 实测）
> 约束全程遵守：GPU/DCU=0、未连接真机、未复制环境/迁移权重、未重启服务、未用 CPU 结果冒充真机验收。

## 一、安装态验收报告

| 检查 | 整改前 | 整改后 |
|---|---|---|
| overlay 覆盖 | 7 文件（仅算子实现） | **14 文件**（+6 个接线文件：model.py / __init__.py / qwen_gdn_linear_attn / unquantized_fused_moe_method / routed_experts / logits_processor） |
| 只在安装态的文件（可复现性断点） | **6 个** | **0 个** |
| 安装幂等性 | 手工 patch 就地改 | `tools/install_overlay.py --check`（14/14 SAME）+ MANIFEST（绑定仓库 commit） |
| 伪造 SONAME 别名 | `libs/alias/libglog.so.1 → torch hashed soname` | **已删除**，abi_audit 增加 `FAIL_FORBIDDEN_SHIM` 拦截 |
| 原生模块失败可见性 | DEBUG 级吞掉（日志无痕） | `native_probe.py` 显式四级诊断（NOT_PRESENT / MISSING_DEP / ABI_MISMATCH / SILENT_SWALLOW） |

关键修复：MoE 自研核从未加载的最终真相是——Qwen4 走 **monolithic 路径**（`apply_monolithic`），`forward_native` 里的 `Q4_MOE_FUSED_DISPATCH` 是死接线。本轮完成三处真实接线，`install_state.py` 实测**死代码 0 / 接线 7 OK / 标记 8 OK / overlay 14 SAME**：

1. `forward_native`：删除 `shared_experts is None` 排除条件，改为 `Q4_MOE_SHARED_COMPAT` 兼容分支——routed 走自研核、shared 走 `compute_shared_sync` 框架原生前向，同步不可用时显式回退（记录 last_reason），**不丢 shared、不静默**。
2. `apply_monolithic`：`Q4_MOE_MONO_DISPATCH` 快路径——`moe_monolithic_guard` 严格子集守卫（[1,H]×bf16×权重存在×routing 属性白名单×融合行=1）→ `moe_monolithic_attempt`（topk+softmax bf16 → routed 自研核 → 共享末行同步）→ 失败显式回退 `moe_kernel` 原路径。**原守卫完整保留，未删除任何判断**。
3. `model.py`：`Q4_DISPATCHER_BOOT_CHECK` 启动校验，Dispatcher `verify_plan()` 进入真实启动链（R01 转化消费点，消除 dead）。

融合共享专家"末行"的行索引约定与 `num_experts_per_tok` 取值为 CPU 侧实现口径，真机验收时数值差分确认（BLOCKED-HW）。

## 二、生产调用链覆盖矩阵（六级证据）

| 算子 | L1 源码 | L2 编译 | L3 接线 | L4 加载 | L5 执行 | L6 数值 |
|---|---|---|---|---|---|---|
| hc_mix | OK | OK | OK | NOT_LOADED | UNKNOWN | TESTS_PRESENT |
| gdn_conv_scan | OK | OK | OK | **OK（真机 maps）** | UNKNOWN | TESTS_PRESENT |
| moe_monolithic | OK | OK | **WIRED（双路径接线）** | BLOCKED-HW | BLOCKED-HW | TESTS_PRESENT（23/23） |
| head_gemv | OK | OK | OK | **OK（真机 maps）** | **FALLBACK（reference.torch）** | TESTS_PRESENT |
| decode_dispatcher | OK | N/A | **WIRED（启动校验真实调用）** | BLOCKED-HW | BLOCKED-HW | TESTS_PRESENT |

真机实测（serve6）：`libq4gdncs.so`、`libq4gemv_bf16_nt.so` 进入 TP0/TP1；`libq4moe_bf16.so`、`libq4hc_gemv.so` 未加载；6 个热点算子（topk_softmax / silu_and_mul / rotary_embedding / moe_sum / moe_align_block_size / invoke_fused_moe_triton_kernel）全部命中 `reference.torch`。

## 三、动态库依赖报告

自研库（release/lib_gfx936，4 个）：静态审计缺 `libgalaxyhip.so.5`，由真机 `/opt/dtk/env.sh` 的 LD_LIBRARY_PATH 提供——真机实测 gdn/gemv 已成功 dlopen，证明运行路径可解析；hc/moe 未加载属**接线/守卫问题**，非依赖问题。

`vllm_fl._C`（FlagOS 原生扩展）：**三重阻塞，真机实测无法加载**
- `libglog.so.1` 缺失（镜像只有 so.0/0.4.0 + torch 自带 hashed soname）
- `GLIBCXX_3.4.32` 需求 vs 系统 libstdc++ 最高 3.4.30
- `libtorch*.so / libc10.so` 缺 RUNPATH（不随 venv 解析）

`vllm._C / _C_stable_libtorch / _rocm_C / amdsmi`：venv 内不存在对应 .so（NOT_PRESENT），vLLM 官方 ABI 未提供；FlagOS 侧 `vllm_fl._C` 受上列三重阻塞。**修复路径**：恢复 ABI_FREEZE 冻结运行库（真实 glog.so.1 + libstdc++.so.6.0.32 前置 + torch/lib RUNPATH），**禁止伪造 SONAME 软链**——该运行库属于下一轮真机验收的安装前置，CPU 阶段不产生新库。

## 四、缺陷回归测试结果（GQ19 安装态层）

`tools/gq_gate.py --layer install` → `all_pass: true`；`tests/install` **23/23 全绿**（本轮新增 monolithic 路径 7 例）：

- `test_monolithic.py`（7 例）：monolithic 守卫接受/多 token 拒绝/无核拒绝/权重缺失拒绝、routing 子集 topk+softmax 等价、快路径 vs fp32 参考 ≤5e-3、共享专家恒参与（末行语义）

- `test_moe_shared_math.py`（6 例）：内核等价 vs fp32 参考 ≤2.5e-3、h 舍入是唯一差异来源、routed+shared 组合等价、TP2 行并行归约等价、守卫显式拒绝、回退必须记录 last_reason
- `test_dispatcher_real_call.py`（3 例）：**真实调用** `static_plan()/verify_plan()`（非 Mock），census 算术自洽、DISPATCH_TABLE 完整
- `test_abi_gate.py`（3 例）：仓库无伪造 SONAME、审计工具能抓 shim、真实 release 库可审计
- `test_prod_config_consumed.py`（4 例）：引擎参数由求解结果派生且与出处一致、**bash 真实消费**（dry-run 输出 = 派生参数）、MTP 阈值表真实查表决策、来源资产全部可解析

## 五、E11：R01–R11 数学成果生产转化矩阵

详见 `docs/E11_MATH_TO_PROD_MATRIX.md`。汇总：

| # | 转化状态 | 说明 |
|---|---|---|
| R01 DAG | **WIRED（启动链）** | LAUNCH_CENSUS 固化为 Dispatcher 常量；`model.py` 启动即调 `verify_plan()`（Q4_DISPATCHER_BOOT_CHECK），install_state 死代码 0 |
| R02 Roofline | WIRED（配置） | perf_budget 进入 prod_config，PREDICTED 标记 |
| R03 Graph | BLOCKED-HW | 门控就绪；capture 验收脚本就绪，缺真机 |
| R04 融合 | WIRED（GDN 实测加载） | HC 待真机复核 |
| R05 Persistent | 废弃（有依据） | cfgdn_semantics：单 token 收益=0 |
| R06 MoE | **WIRED（双路径生产接线）** + BLOCKED-HW（真机加载） | monolithic 快路径 + shared 兼容分支已接入 `apply_monolithic`/`forward_native`，install_state 接线 7 OK、死代码 0 |
| R07 RCCL | 部分 WIRED | TP2 归约语义 CPU 验证；重叠调度 BLOCKED-HW |
| R08 显存 | WIRED（配置） | 0.92/8192 由 admission 求解固化 |
| R09 MTP | WIRED（决策表） | 阈值查表入 prod_config；控制器接入 BLOCKED-HW |
| R10 寻优 | WIRED（配置） | 引擎参数唯一事实来源，启动脚本真实消费 |
| R11 门禁 | WIRED | GQ19 安装态层上线 |

## 六、剩余真机校准清单（下一轮验收申请范围）

1. **ABI 运行库前置**：真实 glog.so.1 + libstdc++ 3.4.32 + torch/lib RUNPATH（安装前置，不涉及改代码）
2. **MoE/HC 运行时验证**：libq4moe_bf16.so / libq4hc_gemv.so 进入 TP0/TP1 maps + dispatch 命中统计 + 数值差分
3. **Graph capture**：VLLM_FL_HYGON_GRAPH=1 + _C 加载成功后 capture/replay 实测
4. **性能校准**：单用户端到端生成速率（基线 1.19 tok/s），逐算子带宽实测，100+/200 tok/s 目标核验
5. **MTP 控制器**：接受率实测 → 阈值表校准 → 状态回滚验证
6. **纯文本初始化隔离**：config 声明 text-only 后验证 MultiModalBudget 不再构建
7. GPU1 712W/0% 空转异常核查（硬件/驱动层面）

## 七、本轮结论

软件栈集成整改（CPU 可完成部分）**已全部完成**：14 文件 overlay 与安装态逐字节一致、MoE 共享专家路径接入、ABI 伪造别名清除、原生模块失败显式化、数学求解结果经 prod_config 进入真实启动决策链、16 项安装态回归全绿并挂入门禁。此前全部必要组件已装配到同一可复现、可部署的软件版本（main `a8eb71b`），**满足 E11 结束条件**；下一轮真机验收申请待授权。
