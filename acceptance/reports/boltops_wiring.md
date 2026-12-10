# B01 生产接线：BoltOPs dispatch backend 注册进 opt_registry 统一体系

> **口径声明**：本专项只做 dispatch 接线（Python 装配 + CPU pytest 验证），**不产生任何性能数字**。
> 文中凡引用 BoltOPs 性能，均来自上游 `third_party/boltops/docs/` 的实测文档，标注为
> **「上游实测，非本仓真机」**。接线正确性仅由 CPU 上的 pytest 验证；未申请 GPU/DCU，未加载权重。

## 1. 现状（接线前）

- `ops/common/opt_registry.py`：统一优化注册表，`build_default_registry()` 登记 18 个自研 feature；**无任何 boltops 条目**。
- `ops/common/opt_boot.py`：boot glue，`Boot.run()` 检测 arch → `registry.resolve()` → 应用 `Q4_OPT_FORCE_OFF/ON` 覆盖；`BOOT` 单例。
- `ops/common/dispatch.py`：自研 `libq4{gemv,moe,gdn}.so` 入口，`_enabled()` 读 `opt_boot.BOOT.res[fid].enabled`，默认关。
- `runtime/q4runtime/boltops_dispatch.py`：BoltOPs selector 已写好但游离——`_REGISTRY`（fused_moe + 4 个 GDN 算子）、`resolve()` 只看 env 开关、`Q4_MOE_BACKEND=boltops` 显式开、未知值 fail closed、`is_boltops_active()`。**未读 opt_registry 的 enabled/status**。
- `acceptance/checks_boltops/test_boltops_dispatch.py`：既有 selector 单测（默认关 / 不导入 boltops / 显式开 / fail closed）。

## 2. 接线后架构

BoltOPs 现在是一个由 registry 管理的 backend，与自研 `libq4*.so` 并列：

```
                         ┌──────────────────────────────┐
生产调用点 (vllm_fl 侧)  │  Q4_MOE_BACKEND env 开关     │
                         └──────────────┬───────────────┘
                                        │
                         ┌──────────────▼───────────────┐
                         │ boltops_dispatch.resolve()   │
                         │  1. env 归一化（fail closed）│
                         │  2. registry 门控裁决         │
                         └───────┬───────────────┬──────┘
                  registry OFF   │               │ registry ON
                                ▼               ▼
                    原 vllm_fl 路径      BoltOPs 实现
                  (Triton/FlagGems)    (boltops.fused_experts /
                                        boltops.fla.gdn.*)
```

- registry 侧新增两个 gate feature（见第 6 节），`impl` 指向 boltops 目标，`fallback` 指向原 vllm_fl Triton/FlagGems 路径。
- `boltops_dispatch.resolve(op, env, registry_res)`：env 归一化后，若选中 boltops，则查 registry 对该 fid 的裁决；registry 明确 OFF → 降级到原路径并记录 `gate_warnings`；registry ON 且 env 显式 boltops → 走 boltops；registry 未启动（Boot 未跑 / 无决议）→ 保留 legacy env-only 语义（仅 standalone 单测场景，生产 Boot 先于 dispatch）。

## 3. dispatch 决策表（env × registry → 最终 backend）

| `Q4_MOE_BACKEND` | registry fid 裁决 | 最终 backend | 说明 |
|---|---|---|---|
| 未设置 / 空 / `default` | OFF | 原 vllm_fl 路径（Triton/FlagGems） | 默认路径；不导入 boltops |
| `boltops` | OFF | 原 vllm_fl 路径（**降级**）+ 记录 gate warning | registry 否决 env 的显式选择，不静默启用 |
| `boltops` | ON | BoltOPs 实现 | 双条件同时满足才走 boltops |
| 其它任意值（如 `nvidia`） | 任意 | **fail closed：抛 `ValueError`** | 不静默回退到原路径 |
| 未设置 / 空 / `default` | ON | 原 vllm_fl 路径 | registry ON 不改变默认路径；env 未显式选 boltops |
| `boltops` | 未启动（`None`） | BoltOPs（legacy env-only） | 仅 Boot 未跑的单测场景；生产链路 Boot 先于 dispatch |

## 4. 签名对齐验证

### 4.1 比对口径

- q4main 内**不存在** vllm_fl 生产调用点的 `fused_experts` 权威签名（已全仓搜索，仅命中本仓 selector 与 vendor 自身）。按任务口径，采用 **boltops 自洽验证**：公开 wrapper ↔ 内部 impl ↔ dispatch 声明目标。
- 公开 wrapper 用 `inspect.signature` 读取（torch 在 CPU 节点可导入）；内部 impl 依赖 triton，CPU 节点 glibc 不满足无法 import，故用 `ast` 静态解析源码签名。**未实际计算 MoE，未启动 GPU/DCU。**

### 4.2 差异结论

| 比对项 | 结果 |
|---|---|
| 参数个数（公开 wrapper / 内部 impl） | 37 / 37 |
| 参数名集合 | 一致（无仅公开、无仅 impl） |
| 参数顺序 | 一致 |
| 默认值 | 一致（无差异） |
| dispatch 声明目标 `boltops.fused_experts` | 解析到公开 callable，`module.qualname` 匹配 |
| 机读差异表 | `acceptance/checks_boltops/signature_diff.json`（`conclusion: match`） |

**不一致点：无。** 公开 wrapper 37 个参数与内部 `fused_experts` 逐参数对齐；wrapper 委托体把每个公开 kwargs 透传给内部 impl。

> 说明：内部 `fused_experts` 再往下调 `fused_experts_impl` 时按 kwargs 重排参数，属实现内部细节，不影响对外签名对齐。

## 5. 三不原则逐条验证

| 原则 | 验证结果 | 证据 |
|---|---|---|
| 默认不启用 | **满足**。两个新 feature 均 `status=EXPERIMENTAL`、`default_policy=OFF`；在 gfx936 / gfx906 / UNKNOWN 三种 arch 下 `resolve()` 均为 `enabled=False`。 | 注册表解析实测；`test_registry_off_blocks_env_boltops_moe/gdn` |
| 不导入 boltops | **满足**。默认路径 `resolve(env={})` 不触发 boltops 模块导入，返回 target 不含 `boltops`。 | 既有 `test_default_does_not_import_boltops` PASS |
| 不静默回退 | **满足**。未知 env 值仍 fail closed 抛 `ValueError`；registry OFF 否决 env boltops 时降级到原路径并写入 `gate_warnings`（有明确原因，非静默跳过）。 | `test_unknown_backend_fails_closed`、`test_unknown_env_fails_closed_even_if_registry_on`、`test_registry_off_blocks_*` |

## 6. 新增 BoltOPs fid 清单

| fid | board | name | status | default_policy | hw | fallback |
|---|---|---|---|---|---|---|
| `b01.boltops_moe` | B01 | BoltOPs fused MoE experts（third-party backend） | `EXPERIMENTAL` | `OFF` | `gfx936` | 原 vllm_fl fused_experts Triton / FlagGems 路径 |
| `b01.boltops_gdn` | B01 | BoltOPs GDN recurrent kernels，4 算子（third-party backend） | `EXPERIMENTAL` | `OFF` | `gfx936` | 原 vllm_fl GDN Triton / FlagGems 路径 |

- GDN 四个算子 `fused_recurrent_gated_delta_rule_packed_decode` / `chunk_fwd_o` / `recompute_w_u_fwd` / `gdn_qkvzba_split` 合并登记到 `b01.boltops_gdn` 一个 gate；`boltops_dispatch.OP_FID` 维护 op → fid 映射。
- 未标 `HW_VERIFIED`（本仓接线尚未真机验证），未标 `REJECTED`（无拒绝证据）；`correctness` / `speedup` 均记 `N/A`，BoltOPs 侧性能数字仅引用上游文档。

## 7. 待真机 / 待环境项

1. **真机数值正确性**：boltops backend 在 gfx936 上的端到端数值正确性（本仓未跑，签名与接线由 CPU pytest 保证）。
2. **对比选优**：boltops 与自研 `libq4*.so` 在 M=1/2/4/8 各形状下的实测对比与选优。
3. **triton 依赖环境**：内部 impl 导入 triton 需匹配 glibc/工具链；CPU 登录节点当前无法 import triton，故签名比对走 AST 静态解析。
4. **Qwen4 生产调用点对齐**：待 vllm_fl 侧 `fused_experts` 权威签名可得后，再做一次生产调用点逐参数比对。

## 8. 测试计数（CPU pytest）

- 既有 `test_boltops_dispatch.py`：7 PASS / 0 FAIL
- 既有 `test_boltops_vendor.py`：4 PASS / 0 FAIL
- 新增 `test_boltops_registry_wiring.py`：7 PASS / 0 FAIL
- 新增 `test_fused_experts_signature.py`：6 PASS / 0 FAIL
- **合计：24 PASS / 0 FAIL**（`acceptance/checks_boltops/` 全量）；`ops/common/test_opt_registry.py` 自测 ALL PASS，未发现回归。
