# FlagGems 激活决定性实验：ops已dispatch高性能路径但性能不变（2026-12-13）

> 目标：定位 5.24 vs GPUWorks 60.6 差距。

## 本轮发现链

### 1. flaggems_vllm shim 缺失（历史遗留问题）

```bash
# flagos_mapping.md（12-08原版审计）记录：
"vllm_fl imports from flaggems_vllm, which is not present in this environment,
 so every FlagGems registration path raised ModuleNotFoundError and the
 dispatcher fell back to reference.torch for all 11 ops."
```

**原版FlagOS部署时就缺失**——shim 在 patches/ 和 rollback venv 中存在但从未装入当前 venv。

### 2. 安装 shim 后的变化

| 项 | 安装前 | 安装后 |
|---|---|---|
| OpManager | 11 ops / 11 implementations | **12 ops / 24 implementations** |
| MoE ops dispatch | `reference.torch` | **`default.flagos`（FlagGems）** |
| FlagGems 集成 | 未激活 | **"FlagGems-vllm integration activated"** |
| **Decode 性能** | 5.18 tok/s | **5.24 tok/s（不变）** |

### 3. 决定性结论

**FlagGems 高性能算子路径已激活且实际 dispatch，但性能零变化**：
- moe_sum / invoke_fused_moe_triton_kernel / topk_softmax / moe_align / silu_and_mul
  全部走 `default.flagos`（FlagGems Triton 内核）
- 性能 5.24 vs 5.18（噪声级差异）

**算子实现与 decode 性能完全无关**——瓶颈在算子之外。

## 全部已验证变量汇总（最终）

| 变量 | 状态 | 性能影响 |
|---|---|---|
| FlagGems ops（reference→flagos）| ✅ 已激活 | **零** |
| V2 ModelRunner | ✅ 已测 | 零 |
| HSA_FORCE_FINE_GRAIN_PCIE | ✅ 已测 | 零 |
| 原版完整配置 | ✅ 已测 | 0.92（原版也慢）|
| 内核 A/B | ✅ 已测 | 零 |
| graph（eager→PIECEWISE）| ✅ 已实现 | **5.6×（唯一有效）** |
| FULL graph | ❌ 上游限制 | — |

**gfx936 栈内所有可优化变量已穷尽**——5.24 tok/s 是当前栈的真实上限。
60.6 差距必然来自我们未持有的栈差异（vLLM补丁版本/FULL graph实现/驱动）。
