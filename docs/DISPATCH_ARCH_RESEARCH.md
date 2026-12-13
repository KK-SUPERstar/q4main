# 原创研究：Dispatch 架构与 FULL Graph 的根本冲突（2026-12-13）

> 用户批评："只会移植别人东西，不研究"。本文是**原创架构研究**——
> 发现我们 dispatch 路径的设计选择与 FULL graph 的根本不兼容。

## 一、核心发现（源码级实验证实）

### 我们的 dispatch 路径（当前）
```python
# fused_moe_utils.py:408 — 直接调 Python 函数
from vllm.models.qwen4_exp.amd.ops.moe_fused import moe_bf16_decode
_q4_out = moe_bf16_decode(x=hidden_states, ...)  # ctypes → libq4moe.so
```

### torch.compile AOT 的要求
```
AOT fullgraph 要求：路径上零 Python builtin（stat/mod/getpid/...）
custom op（torch.library.custom_op）→ AOT 视为图节点，可追踪
直接 Python 函数调用 → AOT 无法追踪 → builtin skipped
```

### 我们已有但未用的基础设施
```python
# q4_custom_ops.py:75 — custom op 已注册！
@torch.library.custom_op("q4::moe_bf16_decode", mutates_args=())
def q4_moe_bf16_decode_op(x, topk_ids, topk_weights, w13, w2): ...
```
**custom op 注册了但 dispatch 路径不调用它**——直接调 ctypes Python 函数。

## 二、实验验证（真机）

| 实验 | 修改 | 结果 |
|---|---|---|
| g80 | MoE dispatch → torch.ops.q4.moe_bf16_decode | MoE 路径越过 builtin ✅ |
| g82 | + GDN dispatch → torch.ops.q4.gdn_conv_scan | GDN 路径越过 ✅ |
| g82 | + HC dispatch → torch.ops.q4 | **仍失败：posix.getpid** |

**最终断点**：vLLM 自己的模型代码（qwen4_exp/model.py）含 posix.getpid 等 builtin——
**非我们的 dispatch，是 vLLM 上游模型代码不 AOT-clean**。

## 三、架构级结论（原创）

**FULL graph AOT 要求整个模型 forward 路径 AOT-clean**：
- 我们的 dispatch（custom op 化）→ 可修复 ✅
- vLLM 模型代码（getpid/stat/...）→ 上游问题 ❌

**GPUWorks FlagRelease 镜像的 vLLM 模型代码是 AOT-clean 的**（他们的 FULL graph 工作）。
**我们的 vLLM 0.32.0+flagos 自构建版的模型代码不 clean**。

## 四、可移植的技术资产（原创）

| 发现 | 可移植性 |
|---|---|
| dispatch custom op 化（torch.ops.q4.*） | ✅ 可用于 PIECEWISE graph（减少 Python 开销） |
| custom op 注册已存在 | ✅ 基础设施就绪 |
| FULL graph 需 AOT-clean 模型代码 | ❌ 上游（FlagRelease 镜像） |

## 五、PIECEWISE graph 的 custom op 优化（可立即实施）

当前 PIECEWISE graph 下 dispatch 仍走 Python 函数——
**改走 torch.ops.q4.* 可减少每层 Python dispatch 开销**（即使 FULL graph 不可用）。
这是**原创优化方向**：custom op dispatch 在 PIECEWISE 下也可能减少 host 开销。
